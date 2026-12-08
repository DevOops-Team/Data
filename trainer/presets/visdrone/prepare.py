"""Build private S3 preset locally. Upload payload first and manifest.json last."""
from __future__ import annotations
import argparse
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


def prepare(downloads, output):
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    from safetensors.torch import save_file
    if (output / 'manifest.json').exists():
        raise ValueError('output already has a published manifest; use a new version')
    for directory in ('model', 'data', 'code'):
        (output / directory).mkdir(parents=True, exist_ok=True)
    splits = {}
    for split, expected in [('train', 6471), ('val', 548)]:
        source = downloads / f'VisDrone2019-DET-{split}.zip'
        shutil.copyfile(source, output / 'data' / source.name)
        rows = []
        with zipfile.ZipFile(source) as archive:
            for name in sorted(archive.namelist()):
                if '/images/' not in name or not name.lower().endswith('.jpg'):
                    continue
                label = name.replace('/images/', '/annotations/').rsplit('.', 1)[0] + '.txt'
                boxes, ignored = parse_annotations(archive.read(label).decode())
                rows.append({'archive': source.name, 'image': name, 'boxes': boxes, 'ignored': ignored})
        if len(rows) != expected:
            raise ValueError(f'{split}: expected {expected}, got {len(rows)}')
        splits[split] = rows
        (output / 'data' / f'{split}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    if {Path(r['image']).name for r in splits['train']} & {Path(r['image']).name for r in splits['val']}:
        raise ValueError('train/validation image names overlap')
    torch.manual_seed(42)
    source = YOLO(str(downloads / 'yolo26n.pt')).model
    model = DetectionModel(source.yaml, nc=10, verbose=False)
    model.load(source)
    save_file({k: v.contiguous().clone() for k, v in model.state_dict().items()}, str(output / 'model' / 'initial.safetensors'))
    shutil.copyfile(downloads / 'yolo26n.pt', output / 'model' / 'source.pt')
    (output / 'model' / 'config.json').write_text(json.dumps({'model_type': 'yolo26n', 'classes': CLASSES,
        'initialization': 'COCO pretrained backbone/neck and compatible layers; ten-class head initialized with seed 42',
        'image_size': IMAGE_SIZE, 'parameters': sum(p.numel() for p in model.parameters())}, indent=2))
    (output / 'model' / 'examples.json').write_text(json.dumps(select_examples(splits['val']), indent=2))
    shutil.copyfile(Path(__file__).with_name('train.py'), output / 'code' / 'train.py')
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
    args = parser.parse_args()
    prepare(args.downloads, args.output)
