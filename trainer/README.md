# trainer

학습 Pod의 trainer 컨테이너 이미지 `ghcr.io/devoops-team/trainer`는 **학습 환경 + 시스템 라이브러리 `devoops_ckpt`**를 담는다 (torch 2.5.1 · CUDA 12.4 · transformers, QLoRA용 bitsandbytes · peft · accelerate).
이미지는 하나다: Full fine-tuning · `fit()` 학습과 QLoRA 학습이 같은 이미지에서 돈다 (QLoRA 패키지는 쓰는 train.py만 불러온다, GPU-160).
`train.py`는 이미지에 없다. 사용자가 제출 화면에서 올리면 Backend가 데이터셋(`datasets/<id>/v1/code/train.py`, manifest에 sha256)에 넣고,
ckpt-init이 모델 · 데이터와 함께 `/data/code/train.py`로 받아 trainer가 `torchrun /data/code/train.py`로 실행한다.

## 사용자 코드와 시스템의 분리 (GPU-209)

| 파일 | 누구 것 | 하는 일 |
|---|---|---|
| `train.py` | 사용자 (이건 기본 예시) | 모델 · 데이터셋 · loss 함수만 정한다 |
| `devoops_ckpt.py` | 시스템 (이미지 `/opt/train`, `PYTHONPATH`) | 학습 루프 · 분산 감싸기(FSDP/DDP) · DataLoader · 학습률 · 재개 · 체크포인트 저장 규약 · 진행률 · 학습 지표 · 펜싱 STOP · 마지막 승인 대기 · 실패 기록 · config.json 확인 |

### 기본: `ckpt.fit()` (루프 소유형)

```python
import devoops_ckpt as ckpt

def loss_fn(model, batch):                 # batch는 이미 GPU에 (원소 하나인 tuple은 풀어서)
    return model(input_ids=batch, labels=batch).loss

ckpt.fit(model=load_model, dataset=load_dataset, loss_fn=loss_fn)
```

| 인자 | 필수 | 내용 |
|---|---|---|
| `model` | O | `nn.Module` 또는 만드는 함수 (감싸기 전). 함수면 fit 안에서 만들어 실패가 FAILED로 남는다 |
| `dataset` | O | torch `Dataset` 또는 만드는 함수 |
| `loss_fn` | O | `loss_fn(model, batch) -> loss` |
| `optimizer` | | `optimizer(params) -> Optimizer`. 기본 `AdamW(lr=config.learning_rate, weight_decay=0.1)` |
| `lr_schedule` | | `lr_schedule(step, total) -> lr` (None이면 안 바꿈). 기본 warmup → cosine(10%까지) |
| `max_grad_norm` | | 기본 1.0, None이면 clip 안 함 |
| `collate_fn` | | DataLoader에 그대로 |

배치 크기 · epoch · max_steps · seed · 분산 방식(fsdp/ddp) · world_size는 config.json(제출 화면 값)에서 온다.
`fit()`은 Full fine-tuning만 한다. 제출 화면에서 학습 방식을 QLoRA로 고르면(config `finetune.method = qlora`) 바로 실패하므로, QLoRA는 `cfg.finetune`을 읽는 train.py(아래 예시)로 올린다.

### config.json 학습 방식 (`finetune`, schema 3, GPU-262)

| schema | `finetune` | 뜻 |
|---|---|---|
| 2 | 없음 | full (옛 Backend). 하네스는 2 · 3을 모두 받는다 — **배포 순서: trainer 이미지 먼저, Backend 나중** |
| 3 | `{"method": "full", "lora": null}` | 모든 파라미터 학습 |
| 3 | `{"method": "qlora", "lora": {"r", "alpha", "dropout", "target_modules"}}` | 4bit 기본 가중치 + LoRA 어댑터만 학습 (값은 Backend 설정 `finetune_methods.qlora.lora`) |

### 루프를 직접 짤 때: `ckpt.Session`

gradient accumulation · 옵티마이저 여러 개처럼 `fit()`이 못 하는 루프는 `with ckpt.Session(...) as s:` 안에서 직접 부른다 (모든 rank가 같은 순서로).
`fit()`도 내부에서 이걸 쓴다.

| 호출 | 필수 | 하는 일 |
|---|---|---|
| `ckpt.load_config()` | 권장 | `/code/config.json` 읽기 · 체크섬 · 키 확인 → `(cfg, cfg_hash)` |
| `s.load(model, optimizer, device)` | 재개하려면 | ckpt-init이 받아 둔 승인본을 불러옴 → 불러온 step (없으면 0) |
| `s.data_position(start, steps_per_epoch)` | 재개하려면 | 데이터 위치 `(epoch, 건너뛸 배치 수)` |
| `s.report(step, loss, data_wait)` | 선택 | 진행률(화면) · 지표(:8000) · 저장 간격 측정 · 펜싱 STOP 확인. **안 부르면 측정 전이라 마지막 step에만 저장** |
| `s.should_save(step)` · `s.save(model, optimizer, step)` | 저장하려면 | 간격마다 `/ckpt/step-N/` + `.done` → 사이드카가 업로드 · 승인 |
| `s.busy("eval")` · `ckpt.busy("eval")` | step이 안 오르는 일을 할 때 | `with` 블록 동안 `train_stage`가 바쁨 단계(`eval` · `export` · 그 밖은 `busy`) → 학습 멈춤 알림이 안 뜸. 끝나면(예외여도) 이전 단계로. 블록 시간은 step 시간 · 저장 간격 측정에서 빠짐. `ckpt.busy`는 `fit()`의 `loss_fn` 등 세션을 안 쥔 코드용, 세션 없으면 아무것도 안 함 (GPU-418) |
| `s.finish()` | 권장 | 마지막 저장 `.approved`를 최대 120초 대기 → COMPLETED |
| `Session(model_keys=...)` · `s.model_keys` | QLoRA | 저장 · 재개할 모델 state_dict 키 (기본 None = 전부). 어댑터 이름만 주면 체크포인트에 4bit 기본 가중치가 안 들어간다. 재개 때 그 키만 읽고, 없는 키가 있으면 실패 |

### 예시: `examples/fsdp_lm_train.py` (장애 복구 묶음 공용, GPU-160)

`Session` 직접 루프 하나로 Full fine-tuning(F1 Qwen2.5-0.5B · F2 1.5B)과 QLoRA(Q2 Qwen2.5-14B)를 돌린다. 학습 방식 · LoRA 설정은 config `finetune`(제출 화면)을 따르고, 묶음마다 다른 건 파일 맨 위 「묶음 설정」 상수(`GRAD_ACCUM` · `ACCUM_NO_SYNC`)뿐이다. FSDP 방식은 Full이면 SHARD_GRAD_OP, QLoRA면 FULL_SHARD.

- 공통: FSDP fp16 MixedPrecision(버퍼 fp32) + `ShardedGradScaler`, 기울기 누적, 청크 loss 512, activation checkpointing
- QLoRA: NF4 + double quant(compute · quant_storage fp16), LoRA는 config 값(기본 r 16 · alpha 32 · 전 선형층), 어댑터를 따로 감싸고 `use_orig_params=False`, `s.model_keys` = 어댑터 이름
- 묶음: 체크포인트 버킷 `datasets/qwen25-14b-wikitext103/v1/` (권장 제출: 학습 방식 QLoRA · gpus 4 · batch 2 · lr 2e-4)

- 라이브러리 없이 직접 짜도 된다. 그때는 `devoops_ckpt.py` 맨 위 「규약」(체크포인트 규약 3 · 6 · 7절)을 지켜야 저장 · 재개가 된다
- 안 지켜도 **안전은 깨지지 않는다**: 옛 세대는 사이드카가 업로드 · 승인 전에 DynamoDB 펜싱으로 막고, relocator가 옛 JobSet을 지워 멈춘다. 재개 · 진행률이 안 될 뿐
- 한계: Pod의 AWS 권한(ServiceAccount)이 하나라 사용자 코드도 S3 · DynamoDB에 쓸 수 있다 — 실수 방지까지이고 보안 분리는 아님

## 동작

- 체크포인트 간격: config schema 4의 `checkpoint_policy.every_steps`가 0보다 크면 그 step마다 저장한다(GPU-298, 지금 Backend 기본 100). 0이면 원래대로 `interval_seconds`(Young/Daly)를 처음 `warmup_measure_steps` step의 시간으로 step 간격으로 바꾼다 (설계 문서 5절, `report()` 안)
- 재개: ckpt-init이 승인본을 `/ckpt/step-N/`에 받고 `/ckpt/resume.json`을 남기면 그 step의 모델 · 옵티마이저(Adam 모멘트)를 불러와
  step N 다음부터 같은 데이터 순서로 이어 간다 (GPU-119). 옵티마이저는 `state`만 저장하고 `param_groups`(lr · betas 등)는 코드 · 스케줄이 정한다
- 비동기 저장 (GPU-376, **기본 끔**): env `CKPT_ASYNC_SAVE=1`(또는 `Session(async_save=True)`)이면 `dcp.async_save`로 학습은 state_dict · CPU 복사(staging)까지만 멈추고 파일 쓰기는 뒤 스레드가 한다. DDP는 rank 0이 같은 `checkpoint.pt`를 뒤 스레드에서 `torch.save`
  - 순서: `.done`은 저장 future가 **모든 rank에서** 끝난 뒤에만 쓴다 — `report()`의 STOP all_reduce에 "아직 저장 중" 칸을 같이 실어 모든 rank가 끝난 step에서 `.done`. 그 전에는 `.done`이 없어 사이드카가 덜 쓴 조각을 올리지 않는다 (manifest는 사이드카가 `.done` 뒤에 만든다)
  - 겹침 금지: 다음 `save()` · `finish()` · `with` 정상 종료는 이전 저장이 끝나고 `.done`까지 쓴 뒤 진행. 어느 rank든 저장이 실패하면 모든 rank가 `.done` 없이 실패
  - STOP · 예외로 끝날 때 (GPU-387): 진행 중 저장은 `.done`을 안 쓰니 어차피 버려진다 → 저장 스레드를 **짧게만** 기다린다. 상한은 env `CKPT_ABANDON_WAIT_S`(초, 기본 5, `0`이면 안 기다림, 통신 없음). 로그 `rank N: dropped background save of step-… (finished|still running after …s wait, …s since start, limit …s, no .done)`. 상한까지 안 끝났으면 진행률(`STOPPED` · `FAILED`)을 쓴 뒤 바로 프로세스를 끝낸다(`os._exit`, 종료 코드는 예외 때와 같게 1, `SystemExit(n)`이면 n) — `dcp.async_save` 내부 쓰기 스레드가 인터프리터 종료를 붙잡아 Pod 종료 · 대피가 늦어지지 않게 (스팟 예고 ~2분). DDP의 `torch.save` 스레드는 daemon. 덜 쓴 조각은 로컬 `step-…/`에 남지만 `.done`이 없어 사이드카가 올리지 않고 복구에도 안 쓴다. 정상 종료(`finish()` · 다음 `save()` · `with` 정상 끝)는 지금처럼 끝까지(최대 600초) 기다린다
  - 저장 형식 · 불러오기는 동기와 같다 (같은 FileSystemWriter · `checkpoint.pt`). 끈 채 저장한 것 · 켠 채 저장한 것 서로 재개 가능
  - torch 2.5.1의 `async_save`는 CPU 백엔드 그룹이 필요해서, 기본 그룹이 NCCL만이면 첫 저장 때 모든 rank가 gloo 그룹을 하나 더 만든다 (timeout 600초)
  - 메모리: 저장이 끝날 때까지 이 rank의 모델 · 옵티마이저 조각 사본을 CPU에 하나 더 든다. fp32 + AdamW면 파라미터당 12바이트 → 135M 모델 약 1.6~1.7GB(2장이면 rank당 약 0.8GB). 겹침 금지라 한 번에 한 벌만
  - 켜는 법 (12/8 Backend 노찬경 합의): 잡 설정 config schema `checkpoint_policy.async_save`(bool, 기본 false)를 true로 제출하면 Backend가 trainer 컨테이너 env에 `CKPT_ASYNC_SAVE=1`을 넣는다. 당분간 화면에는 없고 API · 시험용. 잡마다 따로 켤 수 있어 같은 회차에서 동기 · 비동기 비교 가능
  - **당분간 FSDP 잡만** (Backend가 막음): DDP는 rank 0이 모델 전체 사본을 CPU에 들어 큰 모델에서 OOM 위험이 커서, 아래 메모리 가드가 운영에 들어간 뒤 Backend가 제한을 푼다
  - 메모리 한도: trainer Pod limit 14Gi(shm 2Gi 포함), g4dn.xlarge 노드 RAM 16GiB. 추가 CPU 사본 추정 — 135M FSDP 2장 rank당 약 0.8GB(문제없음) · 1.5B Full FSDP 2장 rank당 약 9GB(첫 저장에서 OOMKilled 가능) · DDP rank 0은 0.5B만 돼도 약 6GB
  - 메모리 가드 (GPU-382): 비동기 저장 직전에 이번 사본 크기(이 rank state_dict 텐서 바이트 합, DDP는 rank 0만)와 cgroup 여유(`memory.max` − (`memory.current` − `inactive_file`), v1은 `memory.limit_in_bytes` · `usage_in_bytes`)를 비교해, 사본 + 마진이 여유보다 크면 **그 회차만 동기 저장**. 한 rank라도 모자라면 all_reduce로 모든 rank가 같이 동기 (DCP 집단 통신 어긋남 방지). 모자란 rank는 `rank N: step S: async checkpoint needs …MiB + margin …MiB but only …MiB free (limit …MiB) -> sync save` 로그, `.done`에는 `"async": false, "async_fallback": "memory"`. 마진은 env `CKPT_ASYNC_MEM_MARGIN_MB`(MiB), 없으면 max(1GiB, 한도의 10%) — 14Gi Pod면 1.4GiB. 한도가 없거나("max") 못 읽으면 가드 없이 비동기
- 저장 시간 기록 (GPU-376): `.done`에 `{"save_ms", "save_blocking_ms", "async"}` JSON. `save_ms` = 저장 시작 → 모든 조각을 다 씀, `save_blocking_ms` = 그중 학습이 멈춘 시간(이전 저장 대기 포함). 동기면 둘이 같다.
  사이드카 rank 0이 `checkpoint.approved` payload에 실어 수집기가 `data.checkpoints.save_ms`에 넣는다 (`save_blocking_ms`는 `data.events.payload`에만)
- 학습 지표 (GPU-96): 모든 rank가 `:8000/metrics`(env `METRICS_PORT`, 0이면 끔)로 연다 — 이름 · 라벨 · 버킷은 Monitoring 레포 `docs/training-metrics.md`.
  `train_step_seconds`(저장 전까지) · `train_data_wait_seconds` · `train_current_step` · `train_loss`(전체 rank 평균) · `train_loss_avg`(최근 100 step 이동평균, 학습 화면 그래프) · `train_stage`(init · train · checkpoint · finalize · 바쁨 eval · export · busy 중 하나만 1) · `train_stage_since_seconds`(지금 단계가 시작된 unix 시각, 단계가 바뀔 때만 갱신 — GPU-418) · `train_last_checkpoint_step`,
  `train_rank_compute_seconds` · `train_rank_comm_seconds`는 `PROFILE_EVERY`(기본 25) step마다 1 step만 torch.profiler로 (GPU에서만). JobSet: trainer `containerPort: 8000` + Pod `prometheus.io/*` 어노테이션.
  학습 멈춤 알림(Monitoring `FailoverTrainingStalled`)은 90초 내내 모든 rank가 `stage="train"`일 때만 step 정체를 본다 → 저장 · 바쁨 단계는 멈춤이 아니다. 바쁨이 30분 넘으면 Slack 경고만 (재시작 없음). 데이터 읽기는 바쁨으로 표시하지 않는다 (진짜 멈춤일 수 있음)
- 실패 기록 (GPU-188): `with Session` 안에서 예외로 끝나면 진행률에 `FAILED` + 이유 한 줄 → `v_job_status.progress_error`. 펜싱 STOP은 실패로 안 남김 — 어느 rank든 STOP을 받으면 모든 rank가 같은 step에서 멈추고 진행률 `STOPPED` (GPU-244). 종료 코드 75는 없앰 (ADR-43, 종료 코드 1은 뜻 없음)

## 확인

- 테스트: `cd trainer && python3 -m unittest test_train.py` (torch 없이 순수 함수만, prometheus_client가 있으면 /metrics 노출까지)
- 비동기 저장 테스트: `cd trainer && python3 -m unittest -v test_async_save.py` (CPU torch만, gloo 1 프로세스. torch가 없으면 건너뜀). 2 프로세스 재개 확인은 `CKPT_ASYNC_SAVE=1 python3 trainer/examples/resume_check.py`
- 재개 확인: `python3 trainer/examples/resume_check.py` (torch만, CPU · gloo · 2 프로세스) — 공개 API `fit()` 그대로:
  끊김 없이 6 step = 3 step 저장 → 새로 불러와 3 step, FSDP · DDP 최종 가중치 차이 0 + 마지막 승인 · COMPLETED + loss 예외 → FAILED + 이유 + (Session) rank 0에만 STOP → 모든 rank Stopped · STOPPED, 마지막 승인 대기 중 STOP도 같음. torch 2.5.1(이미지와 같음) · 2.15에서 통과
- CI: 이 레포 `.github/workflows/ci.yml` matrix `trainer`. `trainer/`가 바뀐 main push에서 이미지 push → `DEPLOY_IMAGES`에 trainer가 있으면 봇이 Gitops `onprem/platform/backend/overlays/onprem`의 `images:` digest 갱신 → Backend env `TRAINER_IMAGE`
- **배포 순서**: 새 `train.py`(라이브러리 import)는 라이브러리가 든 trainer 이미지에서만 돈다. 이미지가 먼저 배포된 뒤 새 train.py를 올린다. 옛 train.py(규약 직접 구현)는 새 이미지에서도 그대로 돈다
- 담당: 김현수 (GPU-154로 Backend 레포에서 이전)
