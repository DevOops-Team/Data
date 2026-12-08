"""YOLO26n / VisDrone: full DDP, fixed validation examples, checkpoint comparison artifacts."""
from __future__ import annotations
import io
import json
import os
from pathlib import Path
import zipfile

CLASSES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']
INPUT_SIZE = 640


def to_input(image, size=INPUT_SIZE):
    # 비율을 무시한 정사각 resize. 학습과 비교 추론이 같은 입력을 쓰도록 이 함수 하나로 만든다 (GPU-377).
    return image.resize((size, size))


def to_original(boxes, width, height, size=INPUT_SIZE):
    sx, sy = width / size, height / size
    return [[x1 * sx, y1 * sy, x2 * sx, y2 * sy] for x1, y1, x2, y2 in boxes]


def parse_annotations(text):
    boxes, ignored = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        x, y, w, h, score, cls, *_ = map(float, line.rstrip(',').split(','))
        if w <= 0 or h <= 0:
            continue
        box = [x, y, x + w, y + h]
        if score == 0 or not 1 <= cls <= 10:
            ignored.append(box)
        else:
            boxes.append([int(cls) - 1, *box])
    return boxes, ignored


def select_examples(records):
    ordered = sorted(records, key=lambda r: (len(r['boxes']), r['image']))
    if len(ordered) < 5:
        raise ValueError('at least five validation images are required')
    return [ordered[(len(ordered) - 1) * i // 4] for i in range(5)]


def overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return intersection / max(area_a + area_b - intersection, 1e-9), intersection / max(area_a, 1e-9)


def match_counts(predictions, truth, ignored):
    matched, fp = set(), 0
    for cls, confidence, *box in sorted(predictions, key=lambda p: -p[1]):
        if any(overlap(box, region)[1] > .5 for region in ignored):
            continue
        candidates = [(overlap(box, target[1:])[0], i) for i, target in enumerate(truth)
                      if target[0] == cls and i not in matched]
        best = max(candidates, default=(0, -1))
        if best[0] >= .5:
            matched.add(best[1])
        else:
            fp += 1
    return {'tp': len(matched), 'fp': fp, 'fn': len(truth) - len(matched)}


def records(root, split):
    return [json.loads(line) for line in (root / 'data' / f'{split}.jsonl').read_text().splitlines() if line]


def image_bytes(root, record):
    with zipfile.ZipFile(root / 'data' / record['archive']) as archive:
        return archive.read(record['image'])


class DetectionDataset:
    def __init__(self, root, size=INPUT_SIZE):
        self.root, self.size = root, size
        self.rows = records(root, 'train')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import numpy as np
        import torch
        from PIL import Image
        row = self.rows[index]
        image = Image.open(io.BytesIO(image_bytes(self.root, row))).convert('RGB')
        w, h = image.size
        # Square resize is applied equally to inputs and labels; no downloaded augmentations.
        pixels = np.array(to_input(image, self.size)).copy()
        targets = [[c, (x1+x2)/2/w, (y1+y2)/2/h, (x2-x1)/w, (y2-y1)/h]
                   for c, x1, y1, x2, y2 in row['boxes']]
        return torch.from_numpy(pixels).permute(2, 0, 1).float()/255, torch.tensor(targets, dtype=torch.float32).reshape(-1, 5)


def collate(samples):
    import torch
    return {'img': torch.stack([s[0] for s in samples]),
            'cls': torch.cat([s[1][:, :1] for s in samples]),
            'bboxes': torch.cat([s[1][:, 1:] for s in samples]),
            'batch_idx': torch.cat([torch.full((len(s[1]),), i) for i, s in enumerate(samples)])}


def build_model(root):
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel
    from safetensors.torch import load_file
    source = YOLO(str(root / 'model' / 'source.pt')).model
    model = DetectionModel(source.yaml, nc=10, verbose=False)
    model.load(source, verbose=False)  # restores pretrained classification branch widths before strict loading
    model.load_state_dict(load_file(str(root / 'model' / 'initial.safetensors')))
    model.args = get_cfg()
    model.names = dict(enumerate(CLASSES))
    return model


def evaluate(model, root, destination, prefix=""):
    import copy
    import numpy as np
    import torch
    from PIL import Image
    from ultralytics import YOLO
    from ultralytics.engine.results import Results
    destination.mkdir(parents=True, exist_ok=True)
    predictor = YOLO(str(root / 'model' / 'source.pt'))
    predictor.model = copy.deepcopy(model).float().eval()
    rows = json.loads((root / 'model' / 'examples.json').read_text())
    output = []
    for i, row in enumerate(rows, 1):
        image = Image.open(io.BytesIO(image_bytes(root, row))).convert('RGB')
        width, height = image.size
        # letterbox가 아니라 학습과 같은 정사각 입력. 640×640이면 ultralytics 전처리는 크기를 바꾸지 않는다.
        result = predictor.predict(to_input(image), imgsz=INPUT_SIZE, conf=.25, iou=.7, max_det=1000, verbose=False, device=str(next(model.parameters()).device))[0]
        boxes = to_original(result.boxes.xyxy.cpu().tolist(), width, height)
        classes, scores = result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()
        predictions = [[int(c), float(s), *box] for box, c, s in zip(boxes, classes, scores)]
        counts = match_counts(predictions, row['boxes'], row['ignored'])
        # 채점과 같은 원본 좌표로 원본 비율 이미지에 그린다 (Results는 BGR 배열을 받는다).
        drawn = Results(np.asarray(image)[:, :, ::-1].copy(), path=row['image'], names=result.names,
                        boxes=torch.tensor([[*box, s, c] for box, c, s in zip(boxes, classes, scores)]).reshape(-1, 6))
        drawn.save(filename=str(destination / f'{prefix}{i:02d}.jpg'))
        output.append({'image': row['image'], **counts})
    totals = {k: sum(row[k] for row in output) for k in ('tp', 'fp', 'fn')}
    totals['false_discovery_rate'] = totals['fp'] / max(totals['tp'] + totals['fp'], 1)
    totals['recall'] = totals['tp'] / max(totals['tp'] + totals['fn'], 1)
    report = {'examples': output, 'totals': totals, 'confidence': .25, 'match_iou': .5,
              'input': f'{INPUT_SIZE}x{INPUT_SIZE} stretch (same as training)',
              'scope': 'five preselected validation images; not full validation mAP',
              'ignore_rule': 'predictions with >50% area in ignored/other regions are excluded'}
    (destination / f'{prefix}metrics.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    import shutil
    import torch
    import devoops_ckpt as ckpt
    root = Path(os.environ.get('DATA_DIR', '/data'))
    cfg, digest = ckpt.load_config()
    if cfg.training_mode != 'ddp' or cfg.finetune.method != 'full':
        raise ValueError('YOLO preset requires full DDP')
    torch.manual_seed(cfg.seed)
    # /data is the verified, read-only dataset mount. Evaluation outputs are ephemeral.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='yolo-baseline-') as scratch:
        baseline = Path(scratch)

        def initialize_model():
            # fit() opens Session first, so setup/inference errors also produce FAILED progress.
            model = build_model(root)
            if torch.cuda.is_available():
                model = model.to(torch.device('cuda', int(os.environ.get('LOCAL_RANK', '0'))))
            if int(os.environ.get('RANK', '0')) == 0:
                evaluate(model, root, baseline)
            return model

        def artifacts(wrapped, path, step, total):
            if step != total:
                return
            original = wrapped.module
            after = evaluate(original, root, Path(path), prefix='yolo-after-')
            for file in baseline.iterdir():
                shutil.copyfile(file, Path(path) / f'yolo-before-{file.name}')
            before = json.loads((baseline / 'metrics.json').read_text())
            (Path(path) / 'yolo-comparison.json').write_text(json.dumps({'before': before, 'after': after}, indent=2))

        def loss_fn(wrapped, batch):
            loss, _ = wrapped(batch)
            return loss.sum()

        ckpt.fit(model=initialize_model, dataset=lambda: DetectionDataset(root), loss_fn=loss_fn, collate_fn=collate,
                 optimizer=lambda params: torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=.0005),
                 config=(cfg, digest), checkpoint_artifacts=artifacts)


if __name__ == '__main__':
    main()
