"""Build private S3 preset locally. Upload payload first and manifest.json last.

--layout v3 (기본): train · val 두 분할과 train.py. 일반 학습용 프리셋(학습 이름 yolo)
--layout demo: train · valid · test 세 분할과 demo_train.py(전후 비교 없음 · Pod 장애 장치). 시연용 v4(학습 이름 yolo-demo)
  S3에는 train만 올린다. valid · test는 <output>-local/data에 두고 manifest에 넣지 않는다(학습 Pod가 받지 않음)
"""
from __future__ import annotations
import argparse
from itertools import combinations
from typing import NamedTuple
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from datetime import datetime, timezone
from train import CLASSES, IMAGE_SIZE, parse_annotations, select_examples


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class Layout(NamedTuple):
    splits: tuple    # (jsonl 이름, VisDrone ZIP 분할 이름, 원본 장수)
    code: str        # code/train.py로 넣을 파일
    examples: str    # model/examples.json을 고를 분할. 모델 묶음을 v3와 같은 바이트로 둔다
    local: tuple = ()  # 로컬에만 두는 분할. 학습 Pod는 manifest의 파일을 전부 받으므로 쓰지 않는 분할은 올리지 않는다


LAYOUTS = {
    'v3': Layout((('train', 'train', 6471), ('val', 'val', 548)), 'train.py', 'val'),
    'demo': Layout((('train', 'train', 6471), ('valid', 'val', 548), ('test', 'test-dev', 1610)), 'demo_train.py', 'valid',
                   local=('valid', 'test')),
}


def split_dir(layout, split, output):
    """분할의 ZIP · jsonl을 쓸 폴더. 로컬 분할은 output 옆 <이름>-local/data(publish.py가 보지 않는 곳)로."""
    root = output.with_name(output.name + '-local') if split in layout.local else output
    return root / 'data'


def split_rows(source):
    """VisDrone 분할 ZIP 하나 → 이미지 · 박스 · 무시 영역 인덱스(이미지 경로순)."""
    rows = []
    with zipfile.ZipFile(source) as archive:
        for name in sorted(archive.namelist()):
            if '/images/' not in name or not name.lower().endswith('.jpg'):
                continue
            label = name.replace('/images/', '/annotations/').rsplit('.', 1)[0] + '.txt'
            boxes, ignored = parse_annotations(archive.read(label).decode())
            rows.append({'archive': source.name, 'image': name, 'boxes': boxes, 'ignored': ignored})
    return rows


def overlapping(splits):
    """어느 두 분할에든 같이 있는 이미지 파일명. 하나라도 있으면 패키징 실패."""
    names = {split: {Path(r['image']).name for r in rows} for split, rows in splits.items()}
    return set().union(*(names[a] & names[b] for a, b in combinations(names, 2)))


def prepare(downloads, output, layout=LAYOUTS['v3']):
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    from safetensors.torch import save_file
    if (output / 'manifest.json').exists():
        raise ValueError('output already has a published manifest; use a new version')
    for directory in ('model', 'data', 'code'):
        (output / directory).mkdir(parents=True, exist_ok=True)
    splits = {}
    for split, archive_split, expected in layout.splits:
        source = downloads / f'VisDrone2019-DET-{archive_split}.zip'
        destination = split_dir(layout, split, output)
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination / source.name)
        rows = split_rows(source)
        if len(rows) != expected:
            raise ValueError(f'{split}: expected {expected}, got {len(rows)}')
        splits[split] = rows
        (destination / f'{split}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    if overlapping(splits):
        raise ValueError('image names overlap between splits')
    torch.manual_seed(42)
    source = YOLO(str(downloads / 'yolo26n.pt')).model
    model = DetectionModel(source.yaml, nc=10, verbose=False)
    model.load(source)
    save_file({k: v.contiguous().clone() for k, v in model.state_dict().items()}, str(output / 'model' / 'initial.safetensors'))
    shutil.copyfile(downloads / 'yolo26n.pt', output / 'model' / 'source.pt')
    (output / 'model' / 'config.json').write_text(json.dumps({'model_type': 'yolo26n', 'classes': CLASSES,
        'initialization': 'COCO pretrained backbone/neck and compatible layers; ten-class head initialized with seed 42',
        'image_size': IMAGE_SIZE, 'parameters': sum(p.numel() for p in model.parameters())}, indent=2))
    (output / 'model' / 'examples.json').write_text(json.dumps(select_examples(splits[layout.examples]), indent=2))
    shutil.copyfile(Path(__file__).with_name(layout.code), output / 'code' / 'train.py')
    files = [{'name': str(p.relative_to(output)), 'sha256': digest(p), 'size_bytes': p.stat().st_size}
             for p in sorted(output.rglob('*')) if p.is_file()]
    manifest = {'schema_version': 1, 'model': 'YOLO26n-VisDrone', 'format': 'text-jsonl',
        'created_at': datetime.now(timezone.utc).isoformat(), 'files': files,
        'model_bytes': sum(f['size_bytes'] for f in files if f['name'].startswith('model/')),
        'data_bytes': sum(f['size_bytes'] for f in files if f['name'].startswith('data/'))}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({'files': len(files), 'model_bytes': manifest['model_bytes'], 'data_bytes': manifest['data_bytes']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--downloads', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layout', choices=sorted(LAYOUTS), default='v3')
    args = parser.parse_args()
    prepare(args.downloads, args.output, LAYOUTS[args.layout])
