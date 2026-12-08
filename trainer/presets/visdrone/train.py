"""YOLO26n / VisDrone: COCO 사전학습 모델 full fine-tuning (ultralytics 표준 학습 방식), 고정 val 5장 전후 비교."""
from __future__ import annotations
import io
import json
import math
import os
from pathlib import Path
import zipfile

CLASSES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']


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


IMAGE_SIZE = 1280        # 학습 · 전후 비교 모두 이 크기의 letterbox (공개 VisDrone YOLO26n과 같은 해상도)
NOMINAL_BATCH = 64       # ultralytics nbs: 이 배치 크기에 맞춰 손실 크기와 weight decay를 조정한다
# ultralytics 기본값에서 공개 VisDrone YOLO26n(dronefreak/visdrone-yolo26n)이 바꾼 것만 적는다: 1280px · SGD · cosine · scale 0.3
HYPERPARAMETERS = {'imgsz': IMAGE_SIZE, 'optimizer': 'SGD', 'cos_lr': True, 'scale': .3}


def hyperparameters(epochs):
    from ultralytics.cfg import get_cfg
    # mosaic 1.0 · close_mosaic 10 · fliplr 0.5 · translate 0.1 · HSV · momentum 0.937 · weight decay 5e-4 ·
    # warmup bias lr 0.1 · warmup momentum 0.8 · lrf 0.01 · box 7.5 · cls 0.5 · dfl 1.5는 ultralytics 기본값
    return get_cfg(overrides={**HYPERPARAMETERS, 'epochs': epochs})


def yolo_label(box, width, height):
    """[cls, x1, y1, x2, y2] 픽셀 박스를 이미지 안으로 자른 YOLO 라벨 한 줄로. 넓이가 0이면 None."""
    cls, x1, y1, x2, y2 = box
    x1, x2 = max(0., min(x1, width)), max(0., min(x2, width))
    y1, y2 = max(0., min(y1, height)), max(0., min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return f'{cls} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}'


def extract(root, split, destination):
    """읽기 전용 /data의 ZIP을 ultralytics가 읽는 images/ · labels/ 폴더로 푼다. 무시 영역은 라벨에 넣지 않는다."""
    from PIL import Image
    images, labels = destination / 'images', destination / 'labels'
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    rows = records(root, split)
    archives = {}
    try:
        for row in rows:
            if row['archive'] not in archives:
                archives[row['archive']] = zipfile.ZipFile(root / 'data' / row['archive'])
            data = archives[row['archive']].read(row['image'])
            name = Path(row['image']).name
            (images / name).write_bytes(data)
            width, height = Image.open(io.BytesIO(data)).size
            lines = [line for line in (yolo_label(box, width, height) for box in row['boxes']) if line]
            (labels / name).with_suffix('.txt').write_text(''.join(line + '\n' for line in lines))
    finally:
        for archive in archives.values():
            archive.close()
    return images


def build_dataset(root, scratch, hyp, batch):
    from ultralytics.data.build import build_yolo_dataset
    images = extract(root, 'train', scratch / 'train')
    return build_yolo_dataset(hyp, str(images), batch, {'names': dict(enumerate(CLASSES)), 'nc': len(CLASSES), 'channels': 3},
                              mode='train', stride=32)


def accumulation(global_batch):
    return max(round(NOMINAL_BATCH / global_batch), 1)


def parameter_groups(model, weight_decay):
    """ultralytics build_optimizer와 같은 3그룹: weight(decay) · 정규화 층 weight · bias (뒤 둘은 decay 없음)."""
    import torch.nn as nn
    norms = tuple(v for k, v in nn.__dict__.items() if 'Norm' in k)
    decay, no_decay, bias = [], [], []
    for module_name, module in model.named_modules():
        for name, param in module.named_parameters(recurse=False):
            if 'bias' in name:
                bias.append(param)
            elif isinstance(module, norms):
                no_decay.append(param)
            else:
                decay.append(param)
    return [{'params': decay, 'weight_decay': weight_decay, 'param_group': 'weight'},
            {'params': no_decay, 'weight_decay': 0., 'param_group': 'norm'},
            {'params': bias, 'weight_decay': 0., 'param_group': 'bias'}]


class Schedule:
    """ultralytics 학습 루프의 epoch 단위 규칙을 fit의 step 번호로 계산한다. step만 보므로 재개해도 같은 값이다.

    - 학습률: warmup 동안 bias는 warmup_bias_lr → 목표값, 나머지는 0 → 목표값. 이후 cosine으로 lr0 → lr0 x lrf
    - momentum: warmup 동안 warmup_momentum → momentum
    - one2many/one2one 손실 비중: epoch마다 0.8/0.2 → 0.1/0.9 (E2ELoss.update와 같은 식)
    - mosaic: 마지막 close_mosaic epoch에는 끈다
    """

    def __init__(self, hyp, lr0, warmup, steps_per_epoch, total):
        self.hyp, self.lr0, self.warmup, self.per_epoch, self.total = hyp, lr0, warmup, steps_per_epoch, total
        self.epochs = -(-total // steps_per_epoch)  # max_steps로 끊기면 실제로 도는 epoch 수
        self.step = 0

    def epoch(self, step):
        return min((step - 1) // self.per_epoch, self.epochs - 1)

    def factor(self, step):
        x = (step - 1) / self.per_epoch
        return ((1 - math.cos(min(x, self.epochs) * math.pi / self.epochs)) / 2) * (self.hyp.lrf - 1) + 1

    def apply(self, optimizer, step):
        self.step = step
        target = self.lr0 * self.factor(step)
        for group in optimizer.param_groups:
            if self.warmup and step <= self.warmup:
                t = step / self.warmup
                start = self.hyp.warmup_bias_lr if group.get('param_group') == 'bias' else 0.
                group['lr'] = start + (target - start) * t
                group['momentum'] = self.hyp.warmup_momentum + (self.hyp.momentum - self.hyp.warmup_momentum) * t
            else:
                group['lr'] = target
                group['momentum'] = self.hyp.momentum

    def mosaic_off(self, step):
        """다음에 읽을 배치가 close_mosaic 구간이면 True. epoch 마지막 step이면 다음 epoch를 본다."""
        upcoming = self.epoch(step + 1) if step % self.per_epoch == 0 else self.epoch(step)
        return bool(self.hyp.close_mosaic) and upcoming >= self.epochs - self.hyp.close_mosaic

    def one2many(self, criterion, step):
        return criterion.decay(self.epoch(step))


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
    from PIL import Image
    from ultralytics import YOLO
    destination.mkdir(parents=True, exist_ok=True)
    predictor = YOLO(str(root / 'model' / 'source.pt'))
    predictor.model = copy.deepcopy(model).float().eval()
    rows = json.loads((root / 'model' / 'examples.json').read_text())
    output = []
    for i, row in enumerate(rows, 1):
        image = Image.open(io.BytesIO(image_bytes(root, row))).convert('RGB')
        result = predictor.predict(image, imgsz=IMAGE_SIZE, conf=.25, iou=.7, max_det=1000, verbose=False, device=str(next(model.parameters()).device))[0]
        predictions = [[int(c), float(s), *box] for box, c, s in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist())]
        counts = match_counts(predictions, row['boxes'], row['ignored'])
        result.save(filename=str(destination / f'{prefix}{i:02d}.jpg'))
        output.append({'image': row['image'], **counts})
    totals = {k: sum(row[k] for row in output) for k in ('tp', 'fp', 'fn')}
    totals['false_discovery_rate'] = totals['fp'] / max(totals['tp'] + totals['fp'], 1)
    totals['recall'] = totals['tp'] / max(totals['tp'] + totals['fn'], 1)
    report = {'examples': output, 'totals': totals, 'confidence': .25, 'match_iou': .5, 'input': f'{IMAGE_SIZE}px letterbox',
              'scope': 'five preselected validation images; not full validation mAP',
              'ignore_rule': 'predictions with >50% area in ignored/other regions are excluded'}
    (destination / f'{prefix}metrics.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    import inspect
    import shutil
    import tempfile
    import torch
    import devoops_ckpt as ckpt
    root = Path(os.environ.get('DATA_DIR', '/data'))
    cfg, digest = ckpt.load_config()
    if cfg.training_mode != 'ddp' or cfg.finetune.method != 'full':
        raise ValueError('YOLO preset requires full DDP')
    torch.manual_seed(cfg.seed)
    world, rank = cfg.world_size, int(os.environ.get('RANK', '0'))
    accumulate = accumulation(cfg.batch_size_per_gpu * world)
    # /data는 검증된 읽기 전용 마운트다. 압축을 푼 학습 이미지와 학습 전 비교 결과는 임시 폴더에 둔다.
    with tempfile.TemporaryDirectory(prefix='yolo-') as scratch:
        scratch = Path(scratch)
        baseline = scratch / 'baseline'
        state = {}

        def initialize_dataset():
            dataset = build_dataset(root, scratch, state['hyp'], cfg.batch_size_per_gpu)
            per_epoch = len(dataset) // world // cfg.batch_size_per_gpu
            total = ckpt.total_steps(per_epoch, cfg.epochs, cfg.max_steps)
            state['schedule'] = Schedule(state['hyp'], cfg.learning_rate, cfg.warmup_steps, per_epoch, total)
            state['hyp'].epochs = state['schedule'].epochs  # E2ELoss 비중 감쇠도 실제 epoch 수 기준
            state['dataset'] = dataset
            return dataset

        def initialize_model():
            # fit() opens Session first, so setup/inference errors also produce FAILED progress.
            model = build_model(root)
            model.args = state['hyp']
            if torch.cuda.is_available():
                model = model.to(torch.device('cuda', int(os.environ.get('LOCAL_RANK', '0'))))
            model.criterion = model.init_criterion()
            if rank == 0:
                evaluate(model, root, baseline)
            state['model'] = model
            return model

        def optimizer(params):
            # ultralytics: weight decay는 nominal batch 64 기준으로 조정한다
            decay = state['hyp'].weight_decay * cfg.batch_size_per_gpu * world * accumulate / NOMINAL_BATCH
            groups = parameter_groups(state['model'], decay)
            if sum(len(g['params']) for g in groups) != len(list(params)):
                raise ValueError('optimizer groups do not cover every parameter')
            state['optimizer'] = torch.optim.SGD(groups, lr=cfg.learning_rate, momentum=state['hyp'].momentum, nesterov=True)
            return state['optimizer']

        def lr_schedule(step, total):
            state['schedule'].apply(state['optimizer'], step)
            return None  # 그룹마다 다른 학습률을 위에서 넣었다

        def loss_fn(wrapped, batch):
            schedule, step = state['schedule'], state['schedule'].step
            criterion = wrapped.module.criterion
            criterion.o2m = schedule.one2many(criterion, step)
            criterion.o2o = max(criterion.total - criterion.o2m, 0)
            if schedule.mosaic_off(step) and state['hyp'].mosaic:
                state['dataset'].close_mosaic(hyp=state['hyp'])  # 워커는 다음 epoch부터 새 값을 쓴다
            batch['img'] = batch['img'].float() / 255
            loss, _ = wrapped(batch)
            # ultralytics는 배치 64가 될 때까지 gradient를 모은다. fit은 매 step 갱신하므로 손실 크기를 그만큼 키운다.
            return loss.sum() * accumulate

        def artifacts(wrapped, path, step, total):
            if step != total:
                return
            original = wrapped.module
            after = evaluate(original, root, Path(path), prefix='yolo-after-')
            for file in baseline.iterdir():
                shutil.copyfile(file, Path(path) / f'yolo-before-{file.name}')
            before = json.loads((baseline / 'metrics.json').read_text())
            (Path(path) / 'yolo-comparison.json').write_text(json.dumps({'before': before, 'after': after}, indent=2))

        state['hyp'] = hyperparameters(cfg.epochs)
        options = {}
        if 'num_workers' in inspect.signature(ckpt.fit).parameters:  # 워커를 못 받는 옛 trainer 이미지에서도 돈다
            options['num_workers'] = max(min((os.cpu_count() or 1) - 1, 8), 0)
        from ultralytics.data.dataset import YOLODataset
        ckpt.fit(model=initialize_model, dataset=initialize_dataset, loss_fn=loss_fn, collate_fn=YOLODataset.collate_fn,
                 optimizer=optimizer, lr_schedule=lr_schedule, max_grad_norm=10., config=(cfg, digest),
                 checkpoint_artifacts=artifacts, **options)


if __name__ == '__main__':
    main()
