"""devoops_ckpt — 학습 코드가 시스템과 맞물리는 부분을 대신 해 주는 라이브러리 (GPU-209).

사용자 train.py는 학습만 하고, 재개 · 저장 규약 · 진행률 · 지표 · 펜싱 STOP · 마지막 승인 대기 · 실패 기록은 여기서 한다.
trainer 이미지에 들어 있다 (/opt/train, PYTHONPATH). 안 써도 되지만, 그러면 아래 규약을 직접 지켜야 저장 · 재개가 된다.

1) 기본: fit() — 학습 루프까지 시스템이 돈다. 사용자는 모델 · 데이터셋 · loss만

    import devoops_ckpt as ckpt

    def loss_fn(model, batch):                              # batch는 이미 GPU에
        return model(input_ids=batch, labels=batch).loss

    ckpt.fit(model=lambda: AutoModelForCausalLM.from_pretrained(...),   # 모듈 또는 만드는 함수
             dataset=TensorDataset(...),                                # Dataset 또는 만드는 함수
             loss_fn=loss_fn,
             optimizer=lambda params: torch.optim.AdamW(params, lr=1e-5))  # 선택, 기본 AdamW(config lr)

2) 루프를 직접 짜야 할 때 (gradient accumulation · 여러 옵티마이저 등): Session

    cfg, cfg_hash = ckpt.load_config()                    # /code/config.json (Backend가 만든 학습 설정)
    dist.init_process_group("nccl")
    ... 모델 · 옵티마이저 · DataLoader (사용자 코드) ...
    with ckpt.Session(mode=cfg.training_mode, total_steps=total, cfg_hash=cfg_hash,
                      policy=cfg.checkpoint_policy, warmup_steps=cfg.warmup_steps) as s:
        start = s.load(model, optimizer, device)            # 승인본이 있으면 불러오고 그 step, 없으면 0
        epoch, skip = s.data_position(start, len(loader))   # 재개할 데이터 위치 (같은 seed · set_epoch 전제)
        step = start
        while step < total:
            sampler.set_epoch(epoch)
            for batch in loader:
                if skip: skip -= 1; continue
                step += 1
                loss = ... 학습 한 step ...
                s.report(step, loss)                        # 진행률 · 지표 · 저장 간격 측정 · 펜싱 STOP 확인
                if s.should_save(step):
                    s.save(model, optimizer, step)          # CKPT_DIR/step-N/ (DCP) + .done → 사이드카가 업로드 · 승인
                if step % 500 == 0:
                    with s.busy("eval"):                    # step이 안 오르는 일은 감싼다 → 학습 멈춤 알림이 안 뜸 (GPU-418)
                        evaluate(model)                     # fit() 안(loss_fn 등)에서는 ckpt.busy("eval")
                if step >= total: break
            epoch += 1
        s.finish()                                          # 마지막 저장이 승인될 때까지 대기

규약 (라이브러리 없이 직접 할 때 — 체크포인트 규약 3 · 6 · 7절, JobSet 템플릿 7절)
  - 재개: CKPT_DIR/resume.json {"resume", "approved_step", "step_dir"}의 step 폴더를 불러와 다음 step부터
  - 저장: CKPT_DIR/step-XXXXXXXX/에 모든 rank가 쓴 뒤 step-XXXXXXXX.done을 마지막에. 빈 파일이어도 되고,
    이 라이브러리는 저장 시간 JSON {"save_ms", "save_blocking_ms", "async"}을 넣는다 (GPU-376, write_done)
  - 비동기 저장(env CKPT_ASYNC_SAVE=1 또는 Session(async_save=True), 기본 끔): 쓰기는 뒤 스레드, .done은 모든 rank의
    쓰기가 끝난 뒤에만. 다음 저장 · finish()는 이전 저장을 기다린다. STOP · 예외로 끝나면 진행 중 저장은
    env CKPT_ABANDON_WAIT_S(기본 5초)만 기다리고 .done 없이 버린다 (안 끝났으면 진행률을 쓰고 바로 종료, GPU-387)
  - 끝: 마지막 저장의 step-XXXXXXXX.approved가 생길 때까지 기다린 뒤 종료
  - 진행률(선택): rank 0이 PROGRESS_FILE에 JSON (step · total_steps · loss · status · error)
  - 중단: 어느 rank든 CKPT_DIR/STOP이 생기면 모든 rank가 같은 step에서 저장 없이 끝낸다 (진행률 STOPPED, 종료 코드 1).
    종료 코드에는 뜻이 없다 (ADR-43 — 펜싱은 감시기 job.fenced로 알림). 0이 아닌 건 JobSet이 Completed로 보지 않게.
    펜싱은 relocator가 옛 JobSet을 지워서도 멈춘다

환경 변수 (Backend jobspec이 넣음): TRAIN_CONFIG · CONFIG_SHA256 · CKPT_DIR · PROGRESS_FILE · GENERATION · JOB_ID ·
  METRICS_PORT(8000) · PROFILE_EVERY(25)
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, fields

SCHEMA_VERSION = 3          # Backend가 쓰는 최신. 3: finetune(학습 방식 full · qlora) 추가 (GPU-262)
SCHEMA_VERSIONS = (2, 3, 4)  # 2는 finetune 칸이 없다 = full · 4는 checkpoint_policy.every_steps (GPU-298). 배포 순서: 하네스 먼저, Backend 나중
FINETUNE_METHODS = ("full", "qlora")


CHECKPOINT_FORMATS = {"fsdp": "fsdp-dcp", "ddp": "ddp-pt"}


class Stopped(SystemExit):
    """ckpt-sidecar가 STOP을 써서(펜싱) 끝남. 실패로 남기지 않고 진행률 STOPPED. 종료 코드 1 (뜻 없음, ADR-43)."""

    def __init__(self, step: int):
        super().__init__(1)
        self.step = step


APPROVAL_WAIT_SECONDS = 120


@dataclass(frozen=True)
class DatasetRef:
    uri: str
    format: str
    manifest_sha256: str


@dataclass(frozen=True)
class CheckpointPolicy:
    interval_seconds: float
    estimated_save_seconds: float
    mtbf_seconds: float
    warmup_measure_steps: int
    # 고정 저장 간격(step, GPU-298). 0보다 크면 이 간격으로 저장하고 Young/Daly 측정 · 변환은 하지 않는다.
    # 0(schema 2 · 3은 칸 없음 = 0)이면 원래대로 interval_seconds를 측정한 step 시간으로 바꾼다.
    every_steps: int = 0


@dataclass(frozen=True)
class LoraConfig:
    r: int
    alpha: int
    dropout: float
    target_modules: tuple[str, ...]


@dataclass(frozen=True)
class Finetune:
    """학습 방식 (GPU-262). full = 모든 파라미터 학습, qlora = 4bit 기본 가중치 + LoRA 어댑터만 학습."""
    method: str
    lora: LoraConfig | None


FULL = Finetune(method="full", lora=None)


@dataclass(frozen=True)
class TrainConfig:  # 기본값 없음: 백엔드가 모든 키를 채운다
    model: str
    training_mode: str
    checkpoint_format: str
    dataset: DatasetRef
    epochs: int
    max_steps: int | None
    batch_size_per_gpu: int
    learning_rate: float
    warmup_steps: int
    seed: int
    world_size: int
    checkpoint_policy: CheckpointPolicy
    finetune: Finetune


def parse_finetune(raw) -> Finetune:
    if not isinstance(raw, dict) or set(raw) != {"method", "lora"}:
        raise SystemExit("config finetune must be {method, lora}")
    method = raw["method"]
    if method not in FINETUNE_METHODS:
        raise SystemExit(f"config finetune.method must be one of {FINETUNE_METHODS}, got {method}")
    if method == "full":
        if raw["lora"] is not None:
            raise SystemExit("config finetune.lora must be null for full")
        return FULL
    lora = raw["lora"]
    keys = {f.name for f in fields(LoraConfig)}
    if not isinstance(lora, dict) or set(lora) != keys:
        raise SystemExit(f"config finetune.lora must have {sorted(keys)}")
    if not lora["target_modules"] or int(lora["r"]) < 1:
        raise SystemExit("config finetune.lora needs r >= 1 and target_modules")
    return Finetune(method=method, lora=LoraConfig(r=int(lora["r"]), alpha=int(lora["alpha"]),
                                                   dropout=float(lora["dropout"]),
                                                   target_modules=tuple(lora["target_modules"])))


def parse_config(raw: bytes, expected_sha: str | None) -> tuple[TrainConfig, str]:
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha and expected_sha != digest:
        raise SystemExit(f"config hash mismatch: {digest} != {expected_sha}")

    data = json.loads(raw)
    version = data.pop("schema_version", None)
    if version not in SCHEMA_VERSIONS:
        raise SystemExit(f"config schema_version must be one of {SCHEMA_VERSIONS}, got {version}")
    if version == 2:
        if "finetune" in data:
            raise SystemExit("config schema_version 2 has no finetune")
        data["finetune"] = {"method": "full", "lora": None}
    names = {f.name for f in fields(TrainConfig)}
    if set(data) != names:  # 오타 · 누락을 조용히 넘기지 않는다
        raise SystemExit(f"config keys: missing {names - set(data)}, unknown {set(data) - names}")
    data["dataset"] = DatasetRef(**data["dataset"])
    policy = data["checkpoint_policy"]
    if not isinstance(policy, dict) or (version == 4) != ("every_steps" in policy):  # schema 4에만, 반드시 있다
        raise SystemExit(f"config schema_version {version}: checkpoint_policy.every_steps must be "
                         f"{'present' if version == 4 else 'absent'}")
    data["checkpoint_policy"] = CheckpointPolicy(**policy)
    if data["checkpoint_policy"].every_steps < 0:
        raise SystemExit(f"checkpoint_policy.every_steps must be >= 0, got {data['checkpoint_policy'].every_steps}")
    data["finetune"] = parse_finetune(data["finetune"])
    cfg = TrainConfig(**data)
    want = CHECKPOINT_FORMATS.get(cfg.training_mode)
    if want is None:  # 다른 방식으로 돌면서 요청한 방식으로 보이는 일을 막는다
        raise SystemExit(f"this train.py does not implement {cfg.training_mode}")
    if cfg.checkpoint_format != want:
        raise SystemExit(f"{cfg.training_mode} needs checkpoint_format {want}, got {cfg.checkpoint_format}")
    if cfg.dataset.format != "text-jsonl":
        raise SystemExit(f"unsupported dataset format {cfg.dataset.format}")
    return cfg, digest


def load_config() -> tuple[TrainConfig, str]:
    with open(os.environ["TRAIN_CONFIG"], "rb") as f:
        return parse_config(f.read(), os.environ.get("CONFIG_SHA256"))


def checkpoint_every(total: int, step_seconds: float, interval_seconds: float) -> tuple[int, int]:
    """Young/Daly τ(초)를 step 간격으로 바꾼다. (step 간격 k, 예상 저장 횟수 n)"""
    expected = total * step_seconds
    n = max(1, math.floor(expected / interval_seconds)) if interval_seconds > 0 else 1
    k = max(1, math.ceil(total / n))
    return k, math.ceil(total / k)


def step_name(step: int) -> str:
    return f"step-{step:08d}"


class ProgressFile:
    """현재 상태를 PROGRESS_FILE에 덮어쓴다. 경로가 없으면(rank 0 외) 아무것도 하지 않는다.

    임시 파일 후 rename으로 바꿔 사이드카가 반쯤 쓴 파일을 읽지 않게 한다.
    """

    def __init__(self, path: str, generation: int):
        self.path = path
        self.state = {"generation": generation}

    def write(self, **values):
        if not self.path:
            return
        self.state.update(values)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f)
        os.replace(tmp, self.path)


STAGES = ("init", "train", "checkpoint", "finalize", "eval", "export", "busy")
# 사용자 코드가 busy()로 표시하는 바쁨 단계 (GPU-418). 이 단계에선 step이 안 올라도 학습 멈춤으로 보지 않는다
# (Monitoring 규칙은 90초 내내 stage="train"일 때만 정체를 본다. 바쁨이 30분 넘으면 경고만). 모르는 이름은 "busy"
BUSY_STAGES = ("eval", "export", "busy")


def busy_stage(reason: str) -> str:
    """busy(reason)의 reason → train_stage 라벨. 라벨 값이 늘지 않게 정해진 것만 쓰고 나머지는 "busy"."""
    r = str(reason or "").strip().lower()
    return r if r in BUSY_STAGES else "busy"


# 초. Monitoring docs/training-metrics.md 3절. SmolLM2(step 약 1.3초) · Qwen 큰 모델(7~23초 추정) 근처에 칸이 2~3개씩
# 있게 촘촘히 (11/20 이태림 제안 — 옛 0.1 · 0.3 · 1 · 3 · 10 · 30은 1~3초 한 칸에 몰려 p95 · p99가 안 보였음).
STEP_BUCKETS = (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 30, 60)
# train_data_wait_seconds 전용 (11/20 이태림 실측: 평균 0.25ms → STEP_BUCKETS로는 전부 첫 칸이라 0.2초로 늘어도
# 안 보여 랭크별 대기 비교(노드 쪽 스트래글러)를 못 함). ms ~ 수 초를 촘촘히
WAIT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)


LOSS_AVG_STEPS = 100  # 화면 그래프용 loss 이동평균 창 (GPU-367)
PROFILE_EVERY = 25  # N step마다 1 step만 프로파일 (규약 3-1절, 실측 뒤 조정)


def metric_labels(env) -> dict:
    """규약 2절: job_id · generation · rank(= Pod 번호 JOB_COMPLETION_INDEX)."""
    rank = env.get("JOB_COMPLETION_INDEX", env.get("RANK", "0"))
    return {"job_id": env.get("JOB_ID", "unknown"), "generation": str(env.get("GENERATION", "0")), "rank": str(rank)}


def phase_of(step: int, warmup_steps: int) -> str:
    return "warmup" if step <= warmup_steps else "steady"


def split_kernel_seconds(events) -> tuple[float, float]:
    """프로파일된 커널 이벤트 → (계산 초, NCCL 초). 이름에 nccl이 들어가면 통신 + 대기 (규약 3-1절)."""
    comp = comm = 0.0
    for e in events:
        us = getattr(e, "self_device_time_total", None)
        if us is None:  # torch 2.3 이하 이름
            us = getattr(e, "self_cuda_time_total", 0.0)
        if "nccl" in e.name.lower():
            comm += us
        else:
            comp += us
    return comp / 1e6, comm / 1e6


class Metrics:
    """학습 지표 8개를 /metrics로 연다 (GPU-96, Monitoring docs/training-metrics.md).

    prometheus_client가 없거나 METRICS_PORT=0이면 아무것도 하지 않는다 (학습은 그대로).
    """

    def __init__(self, labels: dict, port: int):
        self.on = False
        self.labels = labels
        self.current: str | None = None                       # 지금 단계 (지표가 꺼져 있어도 기록)
        self.since: float | None = None                       # 그 단계가 시작된 unix 시각
        self._lock = threading.Lock()
        try:
            from prometheus_client import CollectorRegistry, Gauge, Histogram, start_http_server
        except ImportError:
            return
        if port <= 0:
            return
        r = self.registry = CollectorRegistry()
        base = ["job_id", "generation", "rank"]
        self.step_seconds = Histogram("train_step_seconds", "한 step 벽시계 시간", base + ["phase"], buckets=STEP_BUCKETS, registry=r)
        self.data_wait = Histogram("train_data_wait_seconds", "step 시작부터 배치가 GPU에 올라올 때까지", base + ["phase"],
                                   buckets=WAIT_BUCKETS, registry=r)
        self.compute = Gauge("train_rank_compute_seconds", "프로파일된 step의 계산 커널 시간 합", base, registry=r)
        self.comm = Gauge("train_rank_comm_seconds", "프로파일된 step의 NCCL 커널 시간 합", base, registry=r)
        self.current_step = Gauge("train_current_step", "완료한 global step", base, registry=r)
        self.loss = Gauge("train_loss", "마지막 step loss (전체 rank 평균)", base, registry=r)
        self.loss_avg = Gauge("train_loss_avg", f"최근 {LOSS_AVG_STEPS} step loss 이동평균 (GPU-367)", base, registry=r)
        self.stage_g = Gauge("train_stage", "현재 단계 (해당 단계만 1)", base + ["stage"], registry=r)
        self.stage_since = Gauge("train_stage_since_seconds", "현재 단계가 시작된 unix 시각 (단계가 바뀔 때만, GPU-418)",
                                 base, registry=r)
        self.last_ckpt = Gauge("train_last_checkpoint_step", "마지막으로 .done을 만든 step", base, registry=r)
        start_http_server(port, registry=r)
        self.on = True

    def stage(self, name: str) -> None:
        """train_stage를 name만 1로. 같은 단계를 다시 부르면 since는 그대로 (실제로 바뀔 때만 새 시각)."""
        if name not in STAGES:
            raise ValueError(f"unknown stage {name!r}")
        with self._lock:
            changed = name != self.current
            if changed:
                self.current, self.since = name, time.time()
            if self.on:
                for s in STAGES:
                    self.stage_g.labels(**self.labels, stage=s).set(1 if s == name else 0)
                if changed:
                    self.stage_since.labels(**self.labels).set(self.since)

    def step(self, step: int, loss: float, step_seconds: float, data_wait: float, phase: str,
             loss_avg: float | None = None) -> None:
        if self.on:
            self.step_seconds.labels(**self.labels, phase=phase).observe(step_seconds)
            self.data_wait.labels(**self.labels, phase=phase).observe(data_wait)
            self.current_step.labels(**self.labels).set(step)
            self.loss.labels(**self.labels).set(loss)
            if loss_avg is not None:
                self.loss_avg.labels(**self.labels).set(loss_avg)

    def checkpoint(self, step: int) -> None:
        if self.on:
            self.last_ckpt.labels(**self.labels).set(step)

    def kernels(self, events) -> None:
        if self.on:
            comp, comm = split_kernel_seconds(events)
            self.compute.labels(**self.labels).set(comp)
            self.comm.labels(**self.labels).set(comm)


class LossAverage:
    """최근 n step loss의 단순 이동평균. 단일 step loss는 배치마다 크게 튀어서 화면 그래프는 이 값을 그린다 (GPU-367).

    nan · inf step은 건너뛴다 (평균 전체가 nan이 되지 않게). 재개하면 창은 비어서 다시 시작한다.
    """

    def __init__(self, n: int = LOSS_AVG_STEPS):
        from collections import deque

        self._window: deque[float] = deque(maxlen=n)

    def add(self, loss: float) -> float | None:
        if math.isfinite(loss):
            self._window.append(loss)
        return sum(self._window) / len(self._window) if self._window else None


def start_profiler(metrics: Metrics, every: int):
    """N step마다 1 step만 CUDA 커널 시간을 잰다. 지표가 꺼졌거나 GPU가 없거나 N <= 2면 None."""
    import torch

    if not metrics.on or every <= 2 or not torch.cuda.is_available():
        return None
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile, schedule

    def ready(prof):
        metrics.kernels(e for e in prof.events() if e.device_type == DeviceType.CUDA)

    prof = profile(activities=[ProfilerActivity.CUDA], schedule=schedule(wait=every - 2, warmup=1, active=1),
                   on_trace_ready=ready, record_shapes=False, with_stack=False)
    prof.start()
    return prof


def error_line(e: BaseException, limit: int = 500) -> str:
    """실패 이유 한 줄 (GPU-188): progress.json error → sidecar job.progress → DB v_job_status.progress_error."""
    if isinstance(e, SystemExit):
        text = e.code if isinstance(e.code, str) else f"exit code {e.code}"
    else:
        text = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
    text = " ".join(str(text).split())  # 줄바꿈 · 연속 공백을 한 칸으로
    return text if len(text) <= limit else text[: limit - 1] + "…"


def read_resume(ckpt_dir: str) -> tuple[int, str | None]:
    """ckpt-init이 남긴 resume.json → (이어 갈 승인 step, 그 step 폴더). 승인본이 없으면 (0, None).

    resume.json이 아예 없으면 ckpt-init 없이 띄운 경우라 처음부터 한다.
    """
    path = os.path.join(ckpt_dir, "resume.json")
    if not os.path.exists(path):
        return 0, None
    with open(path) as f:
        info = json.load(f)
    if not info.get("resume"):
        return 0, None
    step = int(info["approved_step"])
    step_dir = os.path.join(ckpt_dir, info.get("step_dir") or step_name(step))
    if not os.path.isdir(step_dir):
        raise SystemExit(f"resume.json says {step_name(step)} but {step_dir} is missing")
    return step, step_dir


def resume_position(step: int, steps_per_epoch: int) -> tuple[int, int]:
    """step개를 마친 뒤의 데이터 위치 → (epoch, 그 epoch에서 건너뛸 배치 수)."""
    return step // steps_per_epoch, step % steps_per_epoch


def pick_keys(state: dict, keys) -> dict:
    """저장 · 재개할 모델 키만 고른다 (QLoRA처럼 학습하는 파라미터만 저장할 때). keys가 None이면 state 그대로.

    없는 키가 있으면 실패한다: 이름이 바뀌어 어댑터가 저장 · 재개에서 조용히 빠지는 일을 막는다.
    """
    if keys is None:
        return state
    missing = sorted(set(keys) - set(state))
    if missing:
        more = f" (+{len(missing) - 3} more)" if len(missing) > 3 else ""
        raise SystemExit(f"model_keys not in state_dict: {', '.join(missing[:3])}{more}")
    return {k: state[k] for k in sorted(keys)}


def fsdp_state(step, model, optimizer, cfg_hash, keys=None) -> dict:
    # 모든 rank가 자기 조각을 쓴다. 모델 상태가 GPU마다 다르기 때문이다.
    # (torch 2.5.1의 get_state_dict는 조각이 0개인 rank가 있으면 실패해서 FSDP 자체 API를 쓴다)
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import StateDictType

    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
        return {
            "model": pick_keys(model.state_dict(), keys),  # keys: 학습하는 파라미터만 (QLoRA 어댑터)
            # 옵티마이저는 Adam 모멘트(state)만. param_groups(lr · betas · weight_decay)는 코드 · 스케줄이 정하고,
            # 텐서 없는 목록이라 DCP가 저장 · 불러오기 때 키를 다르게 펼쳐 불러오기가 실패한다
            "optim": {"state": FSDP.optim_state_dict(model, optimizer)["state"]},
            "step": step,
            "config_sha256": cfg_hash,
        }


def save_fsdp(step, model, optimizer, cfg_hash, step_dir, keys=None):
    import torch.distributed.checkpoint as dcp

    dcp.save(fsdp_state(step, model, optimizer, cfg_hash, keys), checkpoint_id=step_dir)


def init_optimizer_state(optimizer) -> None:
    """학습 전 옵티마이저는 상태(Adam exp_avg · exp_avg_sq · step)가 비어 있다. 비어 있으면 불러올 칸이 없어서
    저장된 상태가 안 들어간다 → 학습률 0 · 기울기 0으로 한 번 step해 칸만 만든다 (가중치는 안 바뀜)."""
    import torch

    if optimizer.state:
        return
    lrs = [g["lr"] for g in optimizer.param_groups]
    for g in optimizer.param_groups:
        g["lr"] = 0.0
        for p in g["params"]:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
    optimizer.step()
    for g, lr in zip(optimizer.param_groups, lrs):
        g["lr"] = lr
    optimizer.zero_grad(set_to_none=True)


def load_fsdp(model, optimizer, step_dir, keys=None) -> tuple[int, str]:
    # 저장과 같은 모양의 빈 state를 만들고 DCP가 내 조각을 채운다.
    # keys가 있으면 그 키만 체크포인트에서 읽고, 나머지(얼린 기본 가중치)는 지금 값을 그대로 다시 넣는다.
    import torch.distributed.checkpoint as dcp
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import StateDictType

    init_optimizer_state(optimizer)
    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
        current = FSDP.optim_state_dict(model, optimizer)
        full = model.state_dict()
        state = {"model": pick_keys(full, keys), "optim": {"state": current["state"]},
                 "step": 0, "config_sha256": ""}
        dcp.load(state, checkpoint_id=step_dir)
        if keys is None:
            model.load_state_dict(state["model"])
        else:
            full.update(state["model"])
            # strict=False: 4bit 가중치의 양자화 상태(absmax 등)는 파라미터가 아니라 모듈이 따로 들고 있다
            missing = set(keys) & set(model.load_state_dict(full, strict=False).missing_keys)
            if missing:
                raise SystemExit(f"checkpoint did not fill {sorted(missing)[:3]}")
        osd = {"state": state["optim"]["state"], "param_groups": current["param_groups"]}
        optimizer.load_state_dict(FSDP.optim_state_dict_to_load(model, optimizer, osd))
    return int(state["step"]), str(state["config_sha256"])


def load_ddp(model, optimizer, step_dir, device, keys=None) -> tuple[int, str]:
    # rank 0이 쓴 파일 하나를 모든 rank가 읽는다 (ckpt-init이 manifest의 파일을 Pod마다 다 받아 둔다).
    import torch

    state = torch.load(os.path.join(step_dir, "checkpoint.pt"), map_location=device, weights_only=False)
    missing = model.module.load_state_dict(state["model"], strict=keys is None).missing_keys
    if keys is not None and set(keys) & set(missing):
        raise SystemExit(f"checkpoint did not fill {sorted(set(keys) & set(missing))[:3]}")
    optimizer.load_state_dict(state["optim"])
    return int(state["step"]), str(state["config_sha256"])


def load_checkpoint(mode, model, optimizer, step_dir, device, want_step, cfg_hash, keys=None) -> None:
    """승인본을 불러오고, 안에 적힌 step · 설정 해시가 맞는지 확인한다."""
    if mode == "fsdp":
        step, sha = load_fsdp(model, optimizer, step_dir, keys)
    else:
        step, sha = load_ddp(model, optimizer, step_dir, device, keys)
    if step != want_step:
        raise SystemExit(f"{step_dir} holds step {step}, resume.json says {want_step}")
    if sha and sha != cfg_hash:
        raise SystemExit(f"checkpoint config {sha} != current config {cfg_hash}")


def save_ddp(step, model, optimizer, cfg_hash, step_dir, rank, keys=None):
    # 모든 rank의 상태가 같으므로 rank 0만 파일 하나를 쓴다.
    import torch

    if rank != 0:
        return
    torch.save(ddp_state(step, model, optimizer, cfg_hash, keys), os.path.join(step_dir, "checkpoint.pt"))


def ddp_state(step, model, optimizer, cfg_hash, keys=None) -> dict:
    return {
        "model": pick_keys(model.module.state_dict(), keys),
        "optim": optimizer.state_dict(),
        "step": step,
        "config_sha256": cfg_hash,
    }


def write_done(step_dir: str, save_seconds: float, blocking_seconds: float, async_save: bool,
               fallback: str | None = None) -> None:
    """step-N.done을 남긴다 = 이 rank의 저장 끝 (사이드카가 이걸 보고 업로드 · 승인).

    내용은 저장 시간 JSON (GPU-376). 사이드카 rank 0이 checkpoint.approved의 save_ms · save_blocking_ms로 보낸다.
      save_ms           저장을 시작해서 모든 조각이 디스크에 다 쓰일 때까지 (동기 저장이면 학습 정지 시간과 같다)
      save_blocking_ms  그중 학습이 멈춘 시간 (비동기면 이전 저장 대기 + state_dict · CPU 복사(staging)까지)
    빈 .done(예전 trainer · ckpt-init 재개 표시)도 그대로 유효하다: 사이드카는 이름만 보고, 내용은 없으면 비운다.
    임시 파일에 쓰고 rename해서 사이드카가 반쯤 쓴 내용을 읽지 않게 한다 (.done.<pid>.tmp는 사이드카가 안 본다).
    fallback: 비동기를 켰지만 이번 회차는 동기로 바꾼 이유 (GPU-382, "memory") → "async_fallback" 칸. 사이드카는 안 본다.
    """
    body = {"save_ms": int(round(save_seconds * 1000)), "save_blocking_ms": int(round(blocking_seconds * 1000)),
            "async": async_save}
    if fallback:
        body["async_fallback"] = fallback
    tmp = f"{step_dir}.done.{os.getpid()}.tmp"      # 폴더를 같이 쓰는 rank(로컬 시험)끼리 겹치지 않게
    with open(tmp, "w") as f:
        json.dump(body, f)
    os.replace(tmp, step_dir + ".done")


def save_checkpoint(mode, step, model, optimizer, cfg_hash, rank, ckpt_dir, keys=None, *, artifacts=None, total=0,
                    fallback: str | None = None) -> float:
    """CKPT_DIR/step-N/에 쓰고 .done을 마지막에 남긴다 (동기). 걸린 초를 돌려준다."""
    import torch.distributed as dist

    start = time.perf_counter()
    step_dir = os.path.join(ckpt_dir, step_name(step))
    os.makedirs(step_dir, exist_ok=True)
    if mode == "fsdp":
        save_fsdp(step, model, optimizer, cfg_hash, step_dir, keys)
    else:
        save_ddp(step, model, optimizer, cfg_hash, step_dir, rank, keys)
    if rank == 0 and artifacts is not None:
        artifacts(model, step_dir, step, total)
    dist.barrier()  # 모든 조각과 시연 결과가 다 쓰인 뒤에만 .done
    took = time.perf_counter() - start
    write_done(step_dir, took, took, async_save=False, fallback=fallback)
    return took


# ---------- 비동기 저장 (GPU-376) ----------
# 동기 저장은 dcp.save → barrier까지 학습을 멈춘다 (12/8 2장 잡 84회: 1회 평균 약 5.7초, 100 step마다 → 학습 시간의 약 3.7%).
# 비동기면 학습은 state_dict · CPU 복사(staging)까지만 멈추고, 파일 쓰기는 뒤 스레드에서 한다.
# 순서 보장: .done은 저장 future가 모든 rank에서 끝난 뒤에만 (report()마다 모든 rank 완료 여부를 모음).
#   다음 저장 · finish() · with 종료 때는 끝날 때까지 기다린다 (겹침 금지). STOP · 예외면 기다리되 .done은 안 쓴다.
# 메모리: 이 rank의 모델 · 옵티마이저 조각 하나만큼 CPU 메모리를 더 쓴다 (저장이 끝나면 놓음).
ASYNC_SAVE_ENV = "CKPT_ASYNC_SAVE"       # "1"이면 켬. 기본 끔 (EKS 시험 뒤 켠다)
ASYNC_SAVE_TIMEOUT = 600.0               # 초. 저장 스레드 대기 · 저장용 gloo 그룹 timeout 상한
ABANDON_WAIT_ENV = "CKPT_ABANDON_WAIT_S"  # STOP · 예외로 끝날 때 진행 중 저장을 기다리는 상한 (초, 0 = 안 기다림)
ABANDON_WAIT_DEFAULT = 5.0               # 이 저장은 .done을 안 쓰므로 버려진다 → 오래 기다릴 이유가 없다 (GPU-387)


def abandon_wait_seconds(env=None) -> float:
    """env CKPT_ABANDON_WAIT_S (초). 없거나 잘못된 값이면 5초, 음수는 0."""
    raw = (os.environ if env is None else env).get(ABANDON_WAIT_ENV, "")
    try:
        return max(0.0, float(raw)) if raw.strip() else ABANDON_WAIT_DEFAULT
    except ValueError:
        return ABANDON_WAIT_DEFAULT


def async_save_enabled(env) -> bool:
    return str(env.get(ASYNC_SAVE_ENV, "0")).strip().lower() in ("1", "true", "yes", "on")


# ---------- 비동기 저장 메모리 가드 (GPU-382) ----------
# 비동기 저장은 저장이 끝날 때까지 이 rank의 state_dict 사본을 CPU RAM에 한 벌 더 든다 (FSDP: 이 rank 조각, DDP: rank 0이 전체).
# Pod memory limit(14Gi)을 넘으면 OOMKilled라, 저장 직전에 cgroup 여유와 비교해 모자라면 그 회차만 동기로 저장한다.
# 결정은 모든 rank가 같아야 한다 (한 rank만 동기면 DCP 집단 통신이 어긋남) → any_rank all_reduce로 하나라도 모자라면 모두 동기.
ASYNC_MEM_MARGIN_ENV = "CKPT_ASYNC_MEM_MARGIN_MB"   # 여유 마진 (MiB). 없으면 max(1GiB, limit의 10%)
CGROUP_ROOT_ENV = "CKPT_CGROUP_ROOT"                # cgroup 경로 (시험용). 기본 /sys/fs/cgroup
CGROUP_UNLIMITED = 1 << 60                          # v1 무제한 값(9223372036854771712 등)은 이보다 크다
GIB = 1 << 30


def _read_int(path: str) -> int | None:
    try:
        with open(path) as f:
            text = f.read().strip()
    except OSError:
        return None
    if text == "max":
        return -1
    try:
        return int(text)
    except ValueError:
        return None


def _stat_value(path: str, key: str) -> int:
    try:
        with open(path) as f:
            for line in f:
                name, _, value = line.partition(" ")
                if name == key:
                    return int(value)
    except (OSError, ValueError):
        pass
    return 0


def memory_headroom(root: str = "/sys/fs/cgroup") -> dict | None:
    """이 컨테이너 cgroup의 메모리 한도와 여유 {"limit", "free"} (바이트). 한도가 없거나 못 읽으면 None (가드 안 함).

    free = 한도 − (사용량 − inactive_file). 사용량에는 되돌려 받을 수 있는 파일 캐시가 섞여 있어 inactive_file은 빼 준다.
    cgroup v2(memory.max · memory.current · memory.stat), 없으면 v1(memory/memory.limit_in_bytes · usage_in_bytes)."""
    for limit_f, usage_f, stat_f, inactive in (
            ("memory.max", "memory.current", "memory.stat", "inactive_file"),
            ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes", "memory/memory.stat",
             "total_inactive_file"),
            ("memory.limit_in_bytes", "memory.usage_in_bytes", "memory.stat", "total_inactive_file")):
        limit = _read_int(os.path.join(root, limit_f))
        if limit is None:
            continue
        if limit < 0 or limit >= CGROUP_UNLIMITED:
            return None
        usage = _read_int(os.path.join(root, usage_f))
        if usage is None or usage < 0:
            return None
        used = max(0, usage - _stat_value(os.path.join(root, stat_f), inactive))
        return {"limit": limit, "free": limit - used}
    return None


def async_mem_margin(env, limit: int) -> int:
    """여유 마진 (바이트). env CKPT_ASYNC_MEM_MARGIN_MB가 있으면 그 값, 없으면 max(1GiB, 한도의 10%).
    마진은 저장 중에도 계속되는 학습 · 데이터 로더 · 저장 스레드 버퍼가 쓰는 몫이다 (14Gi 한도면 1.4GiB)."""
    raw = str(env.get(ASYNC_MEM_MARGIN_ENV, "")).strip()
    if raw:
        try:
            return max(0, int(float(raw) * (1 << 20)))
        except ValueError:
            pass
    return max(GIB, limit // 10)


def state_nbytes(obj) -> int:
    """state_dict의 텐서 바이트 합 = stage_to_cpu가 이 rank에 새로 만들 CPU 사본 크기.
    FSDP 조각(ShardedTensor)은 이 rank의 local shard만, DTensor는 to_local()만 센다 (복사도 로컬 조각만 한다)."""
    import torch

    if isinstance(obj, dict):
        return sum(state_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(state_nbytes(v) for v in obj)
    if isinstance(obj, torch.Tensor):
        if hasattr(obj, "local_shards"):
            return sum(state_nbytes(s.tensor) for s in obj.local_shards())
        if hasattr(obj, "to_local"):
            return state_nbytes(obj.to_local())
        return obj.numel() * obj.element_size()
    return 0


def memory_short(need: int, headroom: dict | None, margin: int) -> bool:
    """이번 사본(need)을 들면 마진 아래로 내려가나. 한도를 모르면(None) 모자라지 않은 것으로 본다."""
    return headroom is not None and need + margin > headroom["free"]


def stage_to_cpu(obj):
    """state_dict를 CPU로 복사한다 (staging). 텐서는 이미 CPU에 있어도 반드시 새로 복사한다:
    torch의 기본 staging(.to("cpu"))은 CPU 텐서를 그대로 돌려줘서, 저장 스레드가 쓰는 동안 다음 step이 값을 바꿀 수 있다.
    FSDP 조각(ShardedTensor) · DTensor도 torch.Tensor 하위라 .to(copy=True)가 로컬 조각만 복사한다 (통신 없음)."""
    import torch

    if isinstance(obj, dict):
        return {k: stage_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(stage_to_cpu(v) for v in obj)
    if isinstance(obj, torch.Tensor):
        return obj.to(device="cpu", copy=True)
    return copy.deepcopy(obj)


@dataclass
class PendingSave:
    """진행 중인 비동기 저장 하나. done_at은 저장 스레드가 끝난 시각 (perf_counter)."""
    step: int
    step_dir: str
    future: object
    started: float
    blocking: float = 0.0
    done_at: float | None = None


def cpu_group(dist):
    """비동기 저장의 rank 간 조율(계획 · 메타데이터)에 쓸 CPU 그룹. dcp.async_save는 CPU 백엔드를 요구한다
    (torch 2.5.1: 'A CPU backend must be enabled for async save'). 기본 그룹이 NCCL만이면 gloo 그룹을 따로 만든다
    (모든 rank가 같이 불러야 한다 — 첫 저장 때 모든 rank가 같은 step에서 부른다)."""
    from datetime import timedelta

    world = dist.group.WORLD
    if "cpu" in {getattr(d, "type", str(d)) for d in getattr(world, "_device_types", ())}:
        return None                                       # 기본 그룹(gloo · cpu:gloo,cuda:nccl)을 그대로
    return dist.new_group(backend="gloo", timeout=timedelta(seconds=ASYNC_SAVE_TIMEOUT))


def start_async_save(mode, step, model, optimizer, cfg_hash, rank, ckpt_dir, keys=None, *, group=None,
                     artifacts=None, total=0, started=None, state=None) -> PendingSave:
    """state_dict를 CPU로 복사하고 쓰기는 뒤 스레드에 맡긴다. .done은 쓰지 않는다 (complete에서).
    state: 이미 만든 fsdp_state · ddp_state (메모리 가드가 크기를 재려고 먼저 만든 것, GPU-382). 없으면 여기서 만든다."""
    from concurrent.futures import Future

    started = time.perf_counter() if started is None else started
    step_dir = os.path.join(ckpt_dir, step_name(step))
    os.makedirs(step_dir, exist_ok=True)
    if mode == "fsdp":
        import torch.distributed.checkpoint as dcp

        staged = stage_to_cpu(state if state is not None else fsdp_state(step, model, optimizer, cfg_hash, keys))
        # 저장 형식은 동기 dcp.save와 같다 (같은 FileSystemWriter) → 불러오기 · 사이드카 그대로
        future = dcp.async_save(staged, checkpoint_id=step_dir, process_group=group)
    elif rank == 0:
        import torch

        staged = stage_to_cpu(state if state is not None else ddp_state(step, model, optimizer, cfg_hash, keys))
        future = Future()

        def _write():
            try:
                torch.save(staged, os.path.join(step_dir, "checkpoint.pt"))
            except BaseException as e:  # noqa: BLE001 — 실패는 future로 넘겨 complete에서 처리
                future.set_exception(e)
            else:
                future.set_result(None)
        # daemon: STOP · 예외로 버린 저장이 프로세스 종료를 붙잡지 않게 (ThreadPoolExecutor는 종료 때 join, GPU-387)
        threading.Thread(target=_write, name="ckpt-save", daemon=True).start()
    else:                                                 # DDP: rank 0만 쓴다
        future = Future()
        future.set_result(None)
    pending = PendingSave(step=step, step_dir=step_dir, future=future, started=started)

    def _done(_):
        pending.done_at = time.perf_counter()
    future.add_done_callback(_done)
    if rank == 0 and artifacts is not None:               # 시연 결과는 지금 모델로 (다음 step 전에)
        artifacts(model, step_dir, step, total)
    pending.blocking = time.perf_counter() - started
    return pending


def stop_requested(ckpt_dir: str) -> bool:
    return os.path.exists(os.path.join(ckpt_dir, "STOP"))


def wait_approved(ckpt_dir: str, step: int, timeout: float) -> bool:
    marker = os.path.join(ckpt_dir, step_name(step) + ".approved")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if os.path.exists(marker):
            return True
        if stop_requested(ckpt_dir):
            return False
        time.sleep(2)
    return os.path.exists(marker)



class Session:
    """학습 1회 동안 시스템 쪽 일을 맡는다. torch.distributed가 초기화된 뒤 모든 rank에서 같은 순서로 부른다.

    with 블록으로 쓰면 예외로 끝날 때 진행률에 FAILED와 실패 이유 한 줄을 남긴다 (STOP 75는 실패로 안 남김).
    report() 안에 all_reduce가 있어 모든 rank가 같은 step에 불러야 한다.
    """

    def __init__(self, *, mode: str, total_steps: int, cfg_hash: str = "", policy: CheckpointPolicy | None = None,
                 warmup_steps: int = 0, ckpt_dir: str | None = None, progress_file: str | None = None,
                 generation: int | None = None, metrics_port: int | None = None, profile_every: int | None = None,
                 model_keys=None, env=None, checkpoint_artifacts=None, async_save: bool | None = None):
        import torch.distributed as dist

        env = os.environ if env is None else env
        # 비동기 저장 (GPU-376). None이면 env CKPT_ASYNC_SAVE (기본 끔)
        self.async_save = async_save_enabled(env) if async_save is None else bool(async_save)
        self._pending: PendingSave | None = None
        self._cgroup_root = str(env.get(CGROUP_ROOT_ENV) or "/sys/fs/cgroup")   # 메모리 가드 (GPU-382)
        self._env = env
        self._save_group = None
        self._save_group_ready = False
        if mode not in CHECKPOINT_FORMATS:
            raise SystemExit(f"devoops_ckpt supports {sorted(CHECKPOINT_FORMATS)}, got {mode}")
        self.mode, self.total, self.cfg_hash, self.policy = mode, total_steps, cfg_hash, policy
        # 저장 · 재개할 모델 키 (None = 전부). QLoRA는 학습하는 어댑터 이름만 → 체크포인트에 4bit 기본 가중치가 안 들어간다
        self.model_keys = None if model_keys is None else frozenset(model_keys)
        self.checkpoint_artifacts = checkpoint_artifacts
        self.warmup_steps = warmup_steps
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.ckpt_dir = ckpt_dir or env["CKPT_DIR"]
        path = progress_file if progress_file is not None else env.get("PROGRESS_FILE", "")
        gen = generation if generation is not None else int(env.get("GENERATION", "0"))
        self.progress = ProgressFile(path if self.rank == 0 else "", gen)
        port = metrics_port if metrics_port is not None else int(env.get("METRICS_PORT", "8000"))
        self.metrics = Metrics(metric_labels(env), port)        # 모든 rank (GPU-96)
        self.profile_every = profile_every if profile_every is not None else int(env.get("PROFILE_EVERY", PROFILE_EVERY))
        self.start = 0
        self.last_saved = 0
        fixed = policy.every_steps if policy else 0
        # 저장 간격(step). 고정 간격(GPU-298)이면 처음부터, 아니면 측정이 끝나기 전에는 None
        self.every: int | None = fixed if fixed > 0 else None
        self._measure_start: float | None = None
        self._measure_until = 0
        self._mark: float | None = None
        self._prof = None
        self._loss_avg = LossAverage()
        self.metrics.stage("init")
        global _ACTIVE
        _ACTIVE = self                                          # 모듈 busy()가 찾는 지금 세션 (GPU-418)
        self.progress.write(status="RUNNING", step=0, total_steps=total_steps, last_checkpoint_step=0)
        if self.every is not None:
            self.progress.write(checkpoint_every_steps=self.every)
            if self.rank == 0:
                print(f"fixed checkpoint interval: save every {self.every} steps", flush=True)

    # ---------- with ----------
    def __enter__(self) -> "Session":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        global _ACTIVE
        if _ACTIVE is self:
            _ACTIVE = None
        self._stop_profiler()
        if exc is None and self._pending is not None:          # finish()를 안 부르고 끝남: 저장을 끝까지 마무리
            try:
                self._complete_pending()
            except BaseException as e:
                self.progress.write(status="FAILED", error=error_line(e))
                raise
        still_running = False
        if exc is not None:                                     # STOP · 예외: 다른 rank가 없을 수 있어 통신 없이 정리
            still_running = self._abandon_pending()
        if isinstance(exc, Stopped):
            self.progress.write(status="STOPPED")
        elif exc is not None:
            self.progress.write(status="FAILED", error=error_line(exc))
        if still_running:
            # 버린 저장의 쓰기 스레드(dcp.async_save 내부 등)가 인터프리터 종료를 붙잡지 않게 바로 끝낸다.
            # 진행률(STOPPED · FAILED)은 위에서 이미 썼다. 종료 코드는 예외로 끝났을 때와 같게 (GPU-387)
            code = exc.code if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 1
            print(f"rank {self.rank}: exiting now ({error_line(exc)}), "
                  f"exit code {code}", file=sys.stderr, flush=True)
            sys.stdout.flush()
            self._hard_exit(code)
        return False                                            # 예외는 그대로 올려 보낸다 (종료 코드 유지)

    _hard_exit = staticmethod(os._exit)                         # 시험에서 바꿔 끼운다

    # ---------- 재개 ----------
    def load(self, model, optimizer, device=None) -> int:
        """ckpt-init이 받아 둔 승인본을 불러온다. 불러온 step(다음 학습은 step+1부터), 승인본이 없으면 0."""
        import torch

        start, step_dir = read_resume(self.ckpt_dir)
        if start:
            load_checkpoint(self.mode, model, optimizer, step_dir, device or torch.device("cpu"), start, self.cfg_hash,
                            self.model_keys)
            self.progress.write(step=start, last_checkpoint_step=start)
            self.metrics.checkpoint(start)
            if self.rank == 0:
                print(f"resumed from {step_name(start)}", flush=True)
        self.start = self.last_saved = start
        warm = self.policy.warmup_measure_steps if self.policy else 1
        self._measure_until = min(start + max(1, warm), self.total)
        return start

    @staticmethod
    def data_position(start: int, steps_per_epoch: int) -> tuple[int, int]:
        """start step까지 마친 뒤의 데이터 위치 → (epoch, 그 epoch에서 건너뛸 배치 수).

        DistributedSampler(seed 고정) + 매 epoch sampler.set_epoch(epoch)이면 순서가 같아 끊김 없이 이어진다.
        """
        return resume_position(start, steps_per_epoch)

    # ---------- 학습 중 ----------
    def report(self, step: int, loss, data_wait: float | None = None) -> None:
        """step 하나가 끝날 때마다 모든 rank가 부른다: loss 평균 · 진행률 · 지표 · 저장 간격 측정 · 펜싱 STOP."""
        import torch
        import torch.distributed as dist

        now = time.perf_counter()
        if self._mark is None:                                  # 첫 report: 학습 단계 시작
            self.metrics.stage("train")
            self._prof = start_profiler(self.metrics, self.profile_every)
        step_seconds = now - self._mark if self._mark is not None else 0.0
        if isinstance(loss, torch.Tensor):                      # 화면에는 전체 rank 평균
            reduced = loss.detach().float().reshape(1).clone()
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
            loss_value = float(reduced.item()) / self.world
        else:
            loss_value = float(loss)
        values = {"step": step, "loss": loss_value}
        loss_avg = self._loss_avg.add(loss_value)
        if self._mark is not None:
            self.metrics.step(step, loss_value, step_seconds, data_wait or 0.0, phase_of(step, self.warmup_steps),
                              loss_avg=loss_avg)

        # 저장 간격: 첫 step(CUDA 초기화 · 컴파일)을 뺀 warmup_measure_steps의 평균 step 시간 → Young/Daly τ를 step으로
        if step == self.start + 1:
            _sync()
            self._measure_start = time.perf_counter()
        elif self.every is None and step >= self._measure_until and self._measure_start is not None:
            _sync()
            per = (time.perf_counter() - self._measure_start) / max(1, step - self.start - 1)
            t = torch.tensor([per], device=_device_of(dist))
            dist.all_reduce(t, op=dist.ReduceOp.MAX)            # 모든 rank가 같은 간격을 쓴다
            per = float(t.item())
            interval = self.policy.interval_seconds if self.policy else 0
            self.every, count = checkpoint_every(self.total, per, interval)
            values.update(checkpoint_every_steps=self.every, checkpoint_count=count, step_seconds=round(per, 4))
            if self.rank == 0:
                print(f"step time {per:.3f}s, expected {self.total * per / 60:.1f} min, interval {interval:.0f}s "
                      f"-> save every {self.every} steps ({count} saves)", flush=True)

        self.progress.write(**values)
        if self._prof is not None:
            self._prof.step()
        # 펜싱 STOP: 한 rank라도 받으면 모두 같은 step에서 멈춤. 비동기 저장 중이면 모든 rank가 끝났는지도 같은 all_reduce로 모은다
        pending = self._pending is not None
        stop, unfinished = any_rank(dist, stop_requested(self.ckpt_dir),
                                    pending and not self._pending.future.done())
        if stop:
            print(f"rank {self.rank}: STOP at step {step}", flush=True)
            raise Stopped(step)                                 # 진행 중 저장은 __exit__에서 기다리고 .done은 안 씀
        if pending and not unfinished:                          # 모든 rank의 조각이 다 쓰임 → .done
            self._complete_pending()
        self._mark = time.perf_counter()

    @contextlib.contextmanager
    def busy(self, reason: str = "busy"):
        """step이 안 오르는 일(평가 · 내보내기 등)을 감싼다: 블록 동안 train_stage가 바쁨 단계라 학습 멈춤으로 안 본다 (GPU-418).

            with s.busy("eval"):
                evaluate(model)

        reason은 "eval" · "export"이면 그대로, 나머지는 "busy". 끝나면(예외여도) 들어가기 전 단계로 돌아간다 (겹쳐 써도 됨).
        블록에 걸린 시간은 다음 step 시간 · 저장 간격 측정에 섞이지 않는다. 학습 스레드에서만 부른다.
        데이터 읽기가 느린 건 바쁨이 아니다 (진짜 멈춤일 수 있어 감싸지 않는다). 30분 넘으면 Monitoring이 경고한다.
        """
        prev = self.metrics.current or "train"
        t0 = time.perf_counter()
        self.metrics.stage(busy_stage(reason))
        try:
            yield self
        finally:
            self.metrics.stage(prev)
            took = time.perf_counter() - t0
            if self._mark is not None:
                self._mark += took                              # 바쁜 시간은 step 시간이 아님
            if self._measure_start is not None and self.every is None:
                self._measure_start += took                     # 저장 간격 측정에서도 뺀다

    def should_save(self, step: int) -> bool:
        """이번 step에 저장할지. 마지막 step은 항상, 그 밖에는 고정 간격 또는 측정한 간격마다 (측정 전에는 안 함)."""
        return step == self.total or (self.every is not None and step % self.every == 0)

    def save(self, model, optimizer, step: int) -> float:
        """CKPT_DIR/step-N/에 저장하고 .done을 남긴다 (모든 rank). 학습이 멈춘 초.

        동기(기본): 다 쓰고 .done까지 한 뒤 돌아온다.
        비동기(async_save): 이전 저장이 안 끝났으면 먼저 끝까지 기다리고(.done까지), CPU 복사 뒤 바로 돌아온다.
        이번 .done은 저장이 모든 rank에서 끝난 뒤 report() · 다음 save() · finish()에서 쓴다.
        """
        import torch.distributed as dist

        start = time.perf_counter()
        back = self.metrics.current if self.metrics.current in BUSY_STAGES else "train"   # busy() 안에서 저장해도 그대로 돌아감
        self.metrics.stage("checkpoint")                        # 저장 중 step이 안 오르는 걸 정체로 보지 않게
        self._complete_pending()                                # 겹침 금지
        if not self.async_save:
            took = save_checkpoint(self.mode, step, model, optimizer, self.cfg_hash, self.rank, self.ckpt_dir,
                                   self.model_keys, artifacts=self.checkpoint_artifacts, total=self.total)
            self._saved(step)
            if self.rank == 0:
                print(f"step {step}: saved {step_name(step)} in {took:.1f}s", flush=True)
        else:
            state = self._async_state(model, optimizer, step)
            if self._memory_short(state, step):                 # 메모리 가드 (GPU-382): 이번 회차만 동기
                save_checkpoint(self.mode, step, model, optimizer, self.cfg_hash, self.rank, self.ckpt_dir,
                                self.model_keys, artifacts=self.checkpoint_artifacts, total=self.total,
                                fallback="memory")
                took = time.perf_counter() - start                  # 크기 재기 · 여유 확인 포함
                self._saved(step)
                if self.rank == 0:
                    print(f"step {step}: saved {step_name(step)} in {took:.1f}s (sync, not enough memory for async)",
                          flush=True)
            else:
                if not self._save_group_ready:
                    self._save_group = cpu_group(dist) if self.mode == "fsdp" else None
                    self._save_group_ready = True
                self._pending = start_async_save(self.mode, step, model, optimizer, self.cfg_hash, self.rank,
                                                 self.ckpt_dir, self.model_keys, group=self._save_group,
                                                 artifacts=self.checkpoint_artifacts, total=self.total, started=start,
                                                 state=state)
                took = self._pending.blocking
                if self.rank == 0:
                    print(f"step {step}: saving {step_name(step)} in background (training paused {took:.1f}s)",
                          flush=True)
        self.metrics.stage(back)
        self._mark = time.perf_counter()                        # 저장 시간이 다음 step 시간에 섞이지 않게
        return took

    def _async_state(self, model, optimizer, step: int):
        """비동기로 복사할 state_dict (아직 복사 전). DDP는 rank 0만 쓰므로 다른 rank는 None (사본 없음)."""
        if self.mode == "fsdp":
            return fsdp_state(step, model, optimizer, self.cfg_hash, self.model_keys)
        if self.rank == 0:
            return ddp_state(step, model, optimizer, self.cfg_hash, self.model_keys)
        return None

    def _memory_short(self, state, step: int) -> bool:
        """이번 사본을 들면 cgroup 여유가 마진 아래로 내려가는 rank가 하나라도 있나 (모든 rank가 같이 부른다 — all_reduce 1회).
        모자란 rank는 필요 · 여유 바이트를 로그로 남긴다."""
        import torch.distributed as dist

        need = state_nbytes(state) if state is not None else 0
        headroom = memory_headroom(self._cgroup_root)
        margin = async_mem_margin(self._env, headroom["limit"]) if headroom else 0
        local = memory_short(need, headroom, margin)
        if local:
            mib = 1 << 20
            print(f"rank {self.rank}: step {step}: async checkpoint needs {need / mib:.0f}MiB + margin "
                  f"{margin / mib:.0f}MiB but only {headroom['free'] / mib:.0f}MiB free "
                  f"(limit {headroom['limit'] / mib:.0f}MiB) -> sync save", flush=True)
        (short,) = any_rank(dist, local)
        return short

    def _saved(self, step: int) -> None:
        self.metrics.checkpoint(step)
        self.last_saved = step
        self.progress.write(last_checkpoint_step=step)

    def _complete_pending(self) -> None:
        """진행 중인 비동기 저장을 끝까지 기다린 뒤 .done (모든 rank가 같이 부른다 — all_reduce 1회).

        어느 rank든 저장이 실패하면 모든 rank가 .done 없이 실패한다 (한 rank만 남아 기다리지 않게)."""
        import torch.distributed as dist

        p, self._pending = self._pending, None
        if p is None:
            return
        error = None
        try:
            p.future.result(timeout=ASYNC_SAVE_TIMEOUT)
        except BaseException as e:  # noqa: BLE001 — 저장 스레드 실패 · 시간 초과
            error = e
        (failed,) = any_rank(dist, error is not None)
        if failed:
            why = error_line(error) if error is not None else "another rank failed"
            raise SystemExit(f"async checkpoint {step_name(p.step)} failed: {why}")
        done_at = p.done_at if p.done_at is not None else time.perf_counter()
        write_done(p.step_dir, done_at - p.started, p.blocking, async_save=True)
        self._saved(p.step)
        if self.rank == 0:
            print(f"step {p.step}: saved {step_name(p.step)} in {done_at - p.started:.1f}s "
                  f"(training paused {p.blocking:.1f}s)", flush=True)

    def _abandon_pending(self) -> bool:
        """STOP · 예외로 끝날 때: 저장 스레드를 짧게만(env CKPT_ABANDON_WAIT_S, 기본 5초) 기다리고 .done은 쓰지 않는다
        (통신 없음). .done이 없으면 사이드카는 그 step을 올리지 않으므로 덜 쓴 조각이 업로드 · 승인되지 않는다.
        어차피 버리는 저장이라 오래 기다리면 Pod 종료 · 대피만 늦어진다 (스팟 예고 ~2분, GPU-387).
        상한까지 안 끝났으면 True (저장 스레드가 아직 돈다)."""
        from concurrent.futures import wait

        p, self._pending = self._pending, None
        if p is None:
            return False
        bound = abandon_wait_seconds()
        t0 = time.perf_counter()
        running = (not wait([p.future], timeout=bound)[0]) if bound > 0 else not p.future.done()
        state = "still running" if running else "finished"
        print(f"rank {self.rank}: dropped background save of {step_name(p.step)} ({state} after "
              f"{time.perf_counter() - t0:.1f}s wait, {time.perf_counter() - p.started:.1f}s since start, "
              f"limit {bound:g}s, no .done)", flush=True)
        return running

    # ---------- 끝 ----------
    def finish(self, timeout: float = APPROVAL_WAIT_SECONDS) -> None:
        """마지막 저장이 승인(.approved)될 때까지 기다린 뒤 COMPLETED. 못 받으면 실패로 끝낸다."""
        import torch.distributed as dist

        self._stop_profiler()
        self.metrics.stage("finalize")
        self._complete_pending()                                # 마지막 비동기 저장의 .done까지
        state = wait_approved_all(dist, self.ckpt_dir, self.last_saved, timeout)
        if state == "stopped":
            print(f"rank {self.rank}: STOP while waiting for {step_name(self.last_saved)}", flush=True)
            raise Stopped(self.last_saved)
        if state != "approved":
            raise SystemExit(f"{step_name(self.last_saved)} not approved within {timeout:.0f}s")
        self.progress.write(status="COMPLETED")

    def _stop_profiler(self) -> None:
        if self._prof is not None:
            self._prof.stop()
            self._prof = None


_ACTIVE: "Session | None" = None


@contextlib.contextmanager
def busy(reason: str = "busy"):
    """지금 세션의 Session.busy(reason). fit()처럼 세션을 직접 안 쥔 코드(loss_fn · 콜백)용. 세션이 없으면 아무것도 안 함.

        import devoops_ckpt as ckpt
        with ckpt.busy("eval"):
            evaluate(model)
    """
    s = _ACTIVE
    if s is None:
        yield None
        return
    with s.busy(reason):
        yield s


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def stop_anywhere(dist, local: bool) -> bool:
    """이 rank의 STOP 여부를 모든 rank에서 모은다 (MAX). STOP 파일은 Pod마다 따로라
    rank 0만 멈추면 나머지는 NCCL 오류로 죽는다 (11/20 펜싱 시험, GPU-244)."""
    return any_rank(dist, local)[0]


def any_rank(dist, *flags: bool) -> list[bool]:
    """flag마다 '어느 rank든 True인가'. all_reduce(MAX) 한 번으로 여러 개를 같이 모은다."""
    import torch

    t = torch.tensor([1.0 if f else 0.0 for f in flags], device=_device_of(dist))
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return [v > 0 for v in t.tolist()]


def wait_approved_all(dist, ckpt_dir: str, step: int, timeout: float, poll: float = 2.0) -> str:
    """마지막 저장을 모든 rank가 같이 기다린다: "approved"(모든 rank에 .approved) · "stopped"(어느 rank든 STOP) ·
    "timeout". 매 회 all_reduce로 판단을 맞춰서 모든 rank가 같은 결과로 끝난다."""
    import torch

    marker = os.path.join(ckpt_dir, step_name(step) + ".approved")
    deadline = time.monotonic() + timeout
    device = _device_of(dist)
    while True:
        t = torch.tensor([0.0 if os.path.exists(marker) else 1.0,          # 아직 안 된 rank가 있나
                          1.0 if stop_requested(ckpt_dir) else 0.0,         # STOP 받은 rank가 있나
                          1.0 if time.monotonic() >= deadline else 0.0],   # 시간 다 된 rank가 있나
                         device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        pending, stop, late = (v > 0 for v in t.tolist())
        if stop:
            return "stopped"
        if not pending:
            return "approved"
        if late:
            return "timeout"
        time.sleep(poll)


def _device_of(dist):
    """all_reduce에 쓸 장치: NCCL이면 현재 GPU, 그 밖(gloo)은 CPU."""
    import torch

    if dist.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


# ---------- 루프 소유형: fit() (GPU-209) ----------
# 사용자는 모델 · 데이터셋 · loss 함수만 준다. 분산 감싸기 · DataLoader · 학습률 · 재개 · 저장 · 진행률 · 지표 ·
# STOP · 마지막 승인 대기 · 실패 기록은 전부 fit()이 한다. 루프를 직접 짜야 하면(gradient accumulation 등) Session을 쓴다.

def total_steps(steps_per_epoch: int, epochs: int, max_steps: int | None) -> int:
    total = steps_per_epoch * epochs
    return min(total, max_steps) if max_steps is not None else total


def lr_at(step: int, base: float, warmup: int, total: int) -> float:
    """기본 학습률: warmup 동안 선형으로 올리고, 그 뒤 cosine으로 base의 10%까지 내린다."""
    if warmup > 0 and step <= warmup:
        return base * step / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def wrap_model(mode: str, net, device):
    """config.training_mode대로 감싼다. FSDP는 모델의 _no_split_modules(HF 트랜스포머 블록) 단위, 없으면 통째로."""
    gpu = device.type == "cuda"
    if mode == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP

        return DDP(net.to(device), device_ids=[device.index] if gpu else None)

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp.wrap import ModuleWrapPolicy

    names = set(getattr(net, "_no_split_modules", None) or [])
    blocks = {type(m) for m in net.modules() if type(m).__name__ in names}
    policy = ModuleWrapPolicy(blocks) if blocks else None
    # use_orig_params: 옵티마이저와 체크포인트가 원래 파라미터 이름을 그대로 쓴다
    return FSDP(net, auto_wrap_policy=policy, device_id=device, use_orig_params=True)


def clip_gradients(mode: str, model, max_norm: float) -> None:
    import torch

    if mode == "ddp":
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    else:
        model.clip_grad_norm_(max_norm)  # FSDP는 조각을 모아 전체 노름을 계산한다


def to_device(batch, device):
    """배치(텐서 · tuple · list · dict)를 device로. 원소가 하나인 tuple/list(TensorDataset)는 풀어서 준다."""
    import torch

    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        moved = [to_device(v, device) for v in batch]
        return moved[0] if len(moved) == 1 else (tuple(moved) if isinstance(batch, tuple) else moved)
    return batch


def _local_device():
    import torch

    if torch.cuda.is_available():
        index = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(index)
        return torch.device("cuda", index)
    return torch.device("cpu")


def fit(*, model, dataset, loss_fn, optimizer=None, lr_schedule=None, max_grad_norm: float | None = 1.0,
        collate_fn=None, num_workers: int = 0, config: tuple[TrainConfig, str] | None = None, **session_kwargs):
    """학습 전체를 돈다. 모든 rank에서 같은 인자로 부른다. 감싼 모델을 돌려준다.

    model         nn.Module, 또는 그걸 돌려주는 인자 없는 함수 (함수면 fit 안에서 만들어 실패가 FAILED로 남는다)
    dataset       torch Dataset, 또는 그걸 돌려주는 인자 없는 함수
    loss_fn       loss_fn(model, batch) -> loss 텐서. batch는 이미 GPU에 있다 (원소 하나인 tuple은 풀어서)
    optimizer     optimizer(params) -> Optimizer. 없으면 AdamW(lr=config.learning_rate, weight_decay=0.1)
    lr_schedule   lr_schedule(step, total) -> lr. 없으면 lr_at(warmup → cosine). None을 돌려주면 그 step은 안 바꿈
    max_grad_norm gradient clip. None이면 안 함
    collate_fn    DataLoader에 그대로
    num_workers   DataLoader 워커 프로세스 수. 0이면 학습 프로세스가 직접 읽는다 (augmentation이 무거운 데이터셋용)
    config        (TrainConfig, cfg_hash). 없으면 load_config() (/code/config.json)
    session_kwargs Session에 그대로 (ckpt_dir · progress_file · generation · metrics_port · profile_every · env, 테스트용)

    config에서 쓰는 것: training_mode · world_size · seed · batch_size_per_gpu · epochs · max_steps ·
    learning_rate · warmup_steps · checkpoint_policy
    """
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader, DistributedSampler

    cfg, cfg_hash = config if config is not None else load_config()
    own_group = not dist.is_initialized()
    if own_group:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        # total을 알기 전에 실패해도 FAILED가 남도록 먼저 0으로 연다 (데이터를 읽은 뒤 바로 고친다)
        with Session(mode=cfg.training_mode, total_steps=0, cfg_hash=cfg_hash, policy=cfg.checkpoint_policy,
                     warmup_steps=cfg.warmup_steps, **session_kwargs) as s:
            if world != cfg.world_size:
                raise SystemExit(f"WORLD_SIZE {world} != config.world_size {cfg.world_size}")
            if cfg.finetune.method != "full":   # 화면에서 고른 방식과 다르게 돌지 않게
                raise SystemExit(f"fit() trains every parameter (full); this train.py does not support "
                                 f"{cfg.finetune.method}. Use a train.py that reads cfg.finetune "
                                 f"(trainer/examples/fsdp_lm_train.py)")
            device = _local_device()
            torch.manual_seed(cfg.seed)

            if callable(dataset) and not hasattr(dataset, "__getitem__"):
                dataset = dataset()
            if not isinstance(model, torch.nn.Module):
                model = model()

            sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=cfg.seed, drop_last=True)
            loader = DataLoader(dataset, batch_size=cfg.batch_size_per_gpu, sampler=sampler, drop_last=True,
                                collate_fn=collate_fn, num_workers=num_workers, pin_memory=num_workers > 0)
            steps_per_epoch = len(loader)
            if steps_per_epoch == 0:
                raise SystemExit(f"{len(dataset)} samples is less than one batch per GPU "
                                 f"({cfg.batch_size_per_gpu} x {world})")
            total = total_steps(steps_per_epoch, cfg.epochs, cfg.max_steps)
            s.total = total
            s.progress.write(total_steps=total)
            if rank == 0:
                print(f"{cfg.training_mode} x {world}: {len(dataset)} samples, {steps_per_epoch} steps/epoch, "
                      f"{total} steps", flush=True)

            wrapped = wrap_model(cfg.training_mode, model, device)
            wrapped.train()
            opt = (optimizer(wrapped.parameters()) if optimizer is not None
                   else torch.optim.AdamW(wrapped.parameters(), lr=cfg.learning_rate, weight_decay=0.1))
            if lr_schedule is None:
                def lr_schedule(step, n):
                    return lr_at(step, cfg.learning_rate, cfg.warmup_steps, n)

            start = s.load(wrapped, opt, device)               # 승인본이 있으면 그 step까지
            epoch, skip = s.data_position(start, steps_per_epoch)
            step = start
            mark = time.perf_counter()
            while step < total:
                sampler.set_epoch(epoch)                        # 같은 seed · epoch → 같은 순서 (재개해도 이어짐)
                for batch in loader:
                    if skip:                                    # 재개한 epoch에서 이미 학습한 배치
                        skip -= 1
                        mark = time.perf_counter()
                        continue
                    step += 1
                    lr = lr_schedule(step, total)
                    if lr is not None:
                        for group in opt.param_groups:
                            group["lr"] = lr
                    data_wait = time.perf_counter() - mark
                    batch = to_device(batch, device)
                    opt.zero_grad(set_to_none=True)
                    loss = loss_fn(wrapped, batch)
                    loss.backward()
                    if max_grad_norm is not None:
                        clip_gradients(cfg.training_mode, wrapped, max_grad_norm)
                    opt.step()

                    s.report(step, loss, data_wait)             # 진행률 · 지표 · 저장 간격 · 펜싱 STOP
                    if s.should_save(step):                     # 마지막 step은 항상
                        s.save(wrapped, opt, step)
                    mark = time.perf_counter()
                    if step >= total:
                        break
                epoch += 1
            s.finish()                                          # 마지막 저장이 승인될 때까지 (최대 120초)
            return wrapped
    finally:
        if own_group and dist.is_initialized():
            dist.destroy_process_group()
