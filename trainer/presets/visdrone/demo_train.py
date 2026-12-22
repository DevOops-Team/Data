"""시연용 YOLO26n / VisDrone (데이터셋 v4). train.py(v3)와 같은 학습에서 두 가지만 다르다.

- 학습 전후 비교(시작 전 기준 추론 · 완료 때 val 5장 평가)를 하지 않는다. 시연은 학습 시작부터 완료와 중간 장애 복구만 보여 준다
- Pod 장애 장치: 세대 1 · 랭크 1이 첫 step부터 XID_AFTER_SECONDS가 지난 step에서 GPU 범위 밖 인덱스를 한 번 읽는다
  → 드라이버가 실제 Xid 43을 낸다(Monitoring docs/measurements/2026-12-15 2절과 같은 장치). 세대 2부터는 꺼진다

일반 학습용 프리셋(yolo → v3)에는 쓰지 않는다. 학습 이름 yolo-demo → v4로만 제출된다.
"""
from __future__ import annotations
import io
import json
import math
import os
from pathlib import Path
import time
import zipfile

CLASSES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']


def records(root, split):
    return [json.loads(line) for line in (root / 'data' / f'{split}.jsonl').read_text().splitlines() if line]


IMAGE_SIZE = 1280        # 학습 입력 letterbox 크기 (공개 VisDrone YOLO26n과 같은 해상도)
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


XID_AFTER_SECONDS = 15 * 60  # 첫 step부터 이만큼 지난 step에서 넣는다. 데이터 압축 풀기 · 모델 준비 시간은 세지 않는다


def fault_rank(env):
    """장치가 볼 랭크. JobSet 인덱스를 먼저 본다(GPU가 노드당 1장이라 RANK와 같다)."""
    return int(env.get('JOB_COMPLETION_INDEX', env.get('RANK', '0')))


class Fault:
    """시연용 Pod 장애 장치가 지금 켜질지 정한다. 세대 1 · 랭크 1에서 한 번만 True."""

    def __init__(self, generation, rank, after=XID_AFTER_SECONDS, clock=time.monotonic):
        self.armed = generation == '1' and rank == 1
        self.after, self.clock, self.started = after, clock, None

    def due(self):
        if not self.armed:
            return False
        now = self.clock()
        if self.started is None:
            self.started = now
            return False
        if now - self.started < self.after:
            return False
        self.armed = False
        return True


def inject_xid43(device, step):
    """GPU 범위 밖 인덱스를 한 번 읽는다. 커널이 비동기로 실패하므로 동기화에서 오류가 올라오고 trainer가 끝난다."""
    import torch
    print(f'xid43 inject at step {step}', flush=True)
    torch.zeros(4, device=device)[torch.tensor([10], device=device)]
    torch.cuda.synchronize()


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


def main():
    import inspect
    import tempfile
    import torch
    import devoops_ckpt as ckpt
    root = Path(os.environ.get('DATA_DIR', '/data'))
    cfg, digest = ckpt.load_config()
    if cfg.training_mode != 'ddp' or cfg.finetune.method != 'full':
        raise ValueError('YOLO preset requires full DDP')
    torch.manual_seed(cfg.seed)
    world = cfg.world_size
    accumulate = accumulation(cfg.batch_size_per_gpu * world)
    fault = Fault(os.environ.get('GENERATION'), fault_rank(os.environ))
    # /data는 검증된 읽기 전용 마운트다. 압축을 푼 학습 이미지는 임시 폴더에 둔다.
    with tempfile.TemporaryDirectory(prefix='yolo-') as scratch:
        scratch = Path(scratch)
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
            # fit() opens Session first, so setup errors also produce FAILED progress.
            model = build_model(root)
            model.args = state['hyp']
            if torch.cuda.is_available():
                model = model.to(torch.device('cuda', int(os.environ.get('LOCAL_RANK', '0'))))
            model.criterion = model.init_criterion()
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
            if fault.due():
                inject_xid43(batch['img'].device, step)
            batch['img'] = batch['img'].float() / 255
            loss, _ = wrapped(batch)
            # ultralytics는 배치 64가 될 때까지 gradient를 모은다. fit은 매 step 갱신하므로 손실 크기를 그만큼 키운다.
            return loss.sum() * accumulate

        state['hyp'] = hyperparameters(cfg.epochs)
        options = {}
        if 'num_workers' in inspect.signature(ckpt.fit).parameters:  # 워커를 못 받는 옛 trainer 이미지에서도 돈다
            options['num_workers'] = max(min((os.cpu_count() or 1) - 1, 8), 0)
        from ultralytics.data.dataset import YOLODataset
        ckpt.fit(model=initialize_model, dataset=initialize_dataset, loss_fn=loss_fn, collate_fn=YOLODataset.collate_fn,
                 optimizer=optimizer, lr_schedule=lr_schedule, max_grad_norm=10., config=(cfg, digest), **options)


if __name__ == '__main__':
    main()
