# checkpoint — ckpt-init · ckpt-sidecar

기준: Confluence 「체크포인트 규약」 v11 · 「체크포인트 규약 — 흐름으로 읽기」. Jira GPU-64.

| 파일 | 역할 |
|---|---|
| `ckpt/config.py` | 환경 변수 → 설정 (규약 12절) |
| `ckpt/layout.py` | 로컬 · S3 경로 규칙 (`step-00001200`, `gen-0002`) |
| `ckpt/fencing.py` | DynamoDB 펜싱 테이블 조건부 갱신: 첫 항목 · owner 선점 · 승인 · 하트비트 · (복구 쪽) 세대 +1 |
| `ckpt/storage.py` | S3 업로드 · 다운로드 · sha256 검증 · manifest |
| `ckpt/init_main.py` | ckpt-init (init 컨테이너) |
| `ckpt/sidecar.py` | ckpt-sidecar (사이드카 컨테이너) |

## 실행

```bash
python -m ckpt.init_main          # 종료 코드는 아래 표
python -m ckpt.sidecar            # 계속 실행 (--once: 한 사이클만)
```

| ckpt-init 종료 코드 | 뜻 | 복구 쪽 판단 |
|---|---|---|
| 0 | 정상 | — |
| 2 | 세대 불일치 | 옛 세대. 띄우면 안 됨 |
| 3 | owner 선점 실패 | 같은 세대가 다른 클러스터에서 실행 중 |
| 4 | 연결 오류로 실패 (재시도 · 제한 시간 초과) | 다시 띄우면 될 수 있음 |
| 5 | 승인본이 지금 작업과 다름 (config · world_size) | 설정 문제 |
| 6 | DynamoDB 항목 없음 | 제출 과정 문제 |
| 7 | 승인본 손상 (체크섬 · 크기 불일치, 파일 없음) | 같은 승인본으로는 안 됨 → prev_approved 등 판단 |

### 실패 사건 발행 (Kafka `job.init_failed`, GPU-120)

종료 코드는 EKS Pod 상태에만 남아 관리 클러스터(감시기 · MultiKueue)까지 오지 않는다. 그래서 ckpt-init이 실패하면 **직접 `job.lifecycle`에 `job.init_failed`를 보낸다** (사건은 전부 Kafka 기준). 수집기는 `data.events`에 저장, 복구 컨트롤러가 구독해 판단한다.

- `event_id` = `init-{job}-g{세대 4자리}-r{rank}-{reason}` → 같은 세대 · rank · 이유는 한 번만, 이유가 바뀌면 새 사건
- `source` = `ckpt-init`, 메시지 키 = `job_id`
- payload

| 필드 | 뜻 | 예 |
|---|---|---|
| `exit_code` | 위 표의 종료 코드 | 7 |
| `reason` | `ddb_unreachable` · `no_item` · `generation_mismatch` · `owner_claim_failed` · `corrupt` · `download_failed` · `config_mismatch` · `world_size_mismatch` | `corrupt` |
| `rank` | 실패한 Pod의 rank | 0 |
| `checkpoint_gen` · `checkpoint_step` | **실제로 복원하려던 체크포인트.** 코드 7이면 받다가 깨진 것. 복원 전에 실패하면 그때 DynamoDB 승인본, 없으면 null. 복구 컨트롤러가 정한 복원 지점과 다르면 HOLD (한송이 11/17) | 1 · 750 |
| `detail` | 이유별 상세 (`env_gen` · `ddb_gen` · `error` …) | `{"error": "체크섬 불일치 …"}` |
| `pod_uid` | 실패한 Pod의 UID. 환경 변수 `POD_UID`(Downward API `metadata.uid`, Backend jobspec). 없으면 칸을 넣지 않음 (GPU-322) | `0c1f…` |
| `jobset_uid` | 이 실행의 관리 클러스터 JobSet UID. 펜싱 표에서 JobSet 이름이 내 이름(`job-{작업}-g{세대 4자리}`)과 같은 짝의 UID: 복구 세대는 `new_jobset_name` · `new_jobset_uid`(relocator), 첫 실행 · 사용자 다시 시작은 `jobset_name` · `jobset_uid`(Backend가 JobSet 생성 뒤 기록). 실패 때 없으면 2초 간격으로 최대 10초 다시 읽고, 그래도 없으면 칸을 넣지 않음 (GPU-322) | `217e…` |

복구 컨트롤러는 `pod_uid` · `jobset_uid`가 둘 다 있어야 이 사건으로 복구한다. 없으면 `INIT_IDENTITY_MISSING`으로 HOLD (K8s `recovery-controller/recovery/init_failure.py`). 추측해 채우지 않는다.

- 최선 노력: 전달 재시도는 20초(`EVENT_TIMEOUT_MS`)까지만 하고 끝낸다 (init이 붙잡혀 복구가 늦어지지 않게). 발행이 실패해도 종료 코드는 그대로
- 환경 변수: `KAFKA_BOOTSTRAP`(없으면 안 보냄) · `KAFKA_TOPIC_LIFECYCLE`(job.lifecycle) · `NODE_NAME` — **Backend jobspec이 ckpt-init 컨테이너에도 넣어야 함** (지금은 사이드카에만)
- 보조: 같은 JSON(+ `job_id` · `generation` · `cluster`)을 `/dev/termination-log`(`TERMINATION_LOG`)에도 쓴다 → Pod 상태 `terminated.message`. Kafka가 안 닿을 때(코드 4 등) kubectl로 원인 확인용. 4KB 넘으면 `detail`만 줄임

S3 · DynamoDB 주소는 boto3 표준 `AWS_ENDPOINT_URL`로 바꾼다(로컬만). EKS에선 비워 둔다.

재시도 (규약 10절 · 한송이 「장애 복구 규약」 4절과 맞춤): `RETRY_ATTEMPTS`(3) · `RETRY_BACKOFF`(5,10,20초) · `DOWNLOAD_DEADLINE_S`(600, ckpt-init 전체). 연결 오류만 재시도, 손상 · 조건 거부는 재시도 안 함. 사이드카는 연결 오류로 STOP하거나 죽지 않고 다음 사이클에 다시 함. 업로드가 재시도까지 실패하면 그 step만 미승인.

ckpt-init 시작 진단 (GPU-433, `ckpt/init_diag.py`): 12/15 시험에서 첫 로그 전 52~60초 공백이 있었는데 그 사이 DynamoDB 요청 2번(`get_item` · `claim_owner`)이 로그를 안 남겨 원인을 못 갈랐다. 이제 `init.started`(job · 세대 · rank · 노드 · Pod) → `init.dns`(DynamoDB 주소 이름 풀이 시간, 별도 스레드라 init을 막지 않음) → 요청마다 `init.ddb_call`(요청 · 시도 번호 · 걸린 ms · 성공 여부 · 오류 종류) → 우리 재시도 직전 `init.ddb_retry`(오류 종류 · 시작부터 경과 · 다음 대기) · boto 자체 재시도 `init.boto_retry`. 오류 종류: `dns` · `endpoint_connection` · `connect_timeout` · `read_timeout` · `access_denied` · `other`. DynamoDB 클라이언트 제한은 기본 60초 대신 `CKPT_INIT_DDB_CONNECT_TIMEOUT`(5초) · `CKPT_INIT_DDB_READ_TIMEOUT`(10초) · `CKPT_INIT_DDB_MAX_ATTEMPTS`(boto standard 3회). 우리 재시도와 합쳐 최악 약 150초로 `DOWNLOAD_DEADLINE_S` 안.

ckpt-init 다운로드 감시 (GPU-263, `ckpt/download_watch.py`): EKS Kueue는 입장 뒤 `waitForPodsReady` 20분(11/23 GPU-264로 10분 → 20분) 안에 Pod 전부 Ready를 요구하고, 그 안에 다운로드 · 이미지 pull · 시작이 모두 들어간다(GPU-256). 다운로드가 길면 Kueue가 이유 없이 내리므로, ckpt-init이 받은 바이트(boto3 Callback)를 5초마다 보고 스스로 판단한다. 다운로드 시작 30초(`DOWNLOAD_WARMUP_SECONDS`) 뒤부터 예상 남은 시간 = 남은 바이트 ÷ 지금까지 속도:

| 판정 | 기준 | 동작 |
|---|---|---|
| `slow` | 예상 > `DOWNLOAD_BUDGET_S`(1020 = Kueue 1200 − 이미지 · 시작 여유 180) − init 시작부터 지난 시간 | 경고만: `job.init_slow`(예상 · 속도 · 크기) 한 번, 다운로드 계속 — 시간 안에 끝날 수도 있으므로 죽이지 않음 |
| `too_slow` | 예상 > `KUEUE_READY_TIMEOUT_S`(1200) − 지난 시간 | 실패: `job.init_failed` reason `download_too_slow` — 다운로드만으로 Kueue 한계를 넘어 실패가 확실. Kueue가 최대 3번 다시 넣으며 GPU를 잡는 것을 막음 |
| `stalled` | `DOWNLOAD_STALL_SECONDS`(60) 동안 0바이트 | 실패: reason `download_stalled` (transient) |

- 실패는 감시 스레드가 보고(Kafka · termination-log)한 뒤 프로세스를 끝냄(종료 코드 4). boto3 `download_file`은 블로킹이라 끊을 수 없음
- 큰 모델을 살리지는 않는다: 다운로드가 Kueue 한계를 넘는 모델은 어차피 실패하고, 그걸 Kueue 시간 초과 뒤가 아니라 1분 안에 이유와 함께 알린다. Kueue 대기를 바꾸면(Gitops `eks/scheduling/base/kueue-values.yaml`) `KUEUE_READY_TIMEOUT_S` · `DOWNLOAD_BUDGET_S` 기본값도 같이 바꾼다. 20분이면 130MB/s 기준 약 130GB까지 받음
- 단계(학습 데이터 · 승인본)마다 속도를 새로 잰다. 재시도로 같은 파일을 다시 받으면 바이트가 두 번 세져 속도가 조금 높게 나올 수 있음(판정이 느슨해지는 쪽)

사이드카 추가 환경 변수: `RANK_WAIT_SECONDS`(300) · `KEEP_LOCAL`(2) · `HEARTBEAT_SECONDS`(10) · `POLL_SECONDS`(2) · `IMAGE_DIGEST`

승인 막힘 로그 (GPU-228): rank 0이 복구 중(`RECOVERING`, 펜싱 테이블 `recovery_phase`가 승인 불가 값)으로 승인을 못 하는 시간이 `APPROVE_BLOCKED_WARN_SECONDS`(600)를 넘으면 `sidecar.approve_blocked`(`job_id` · `generation` · `step` · `blocked_s` · `recovery_phase` · `recovery_id`)를 남기고 같은 간격마다 반복, 승인되면 `sidecar.approve_unblocked`. 복구가 중간 단계에서 HOLD로 멈춰 학습은 도는데 승인이 안 느는 경우를 드러내려는 것 — Loki에서 이 로그로 알림을 걸 수 있다.

생존 파일 (ADR-44, GPU-213): 메인 루프가 한 바퀴 돌 때마다 `ALIVE_FILE`(기본 `/tmp/sidecar-alive`, 빈 값이면 끔)의 시각을 갱신한다. 별도 스레드가 아니라 루프 안이라, 사이드카가 멈추면(hang) 시각도 멈춘다. jobspec의 exec liveness probe가 이 시각이 300초보다 오래되면 사이드카만 재시작한다 — 업로드 · 승인 상태는 `/ckpt`의 표식 파일(`.uploaded` · `.approved`)에 있어 재시작 뒤 이어서 한다.

복구 재개 증거 (GPU-254): 복구로 뜬 세대(펜싱 테이블 `recovery_id` 있음 · `recovery_phase` `NEW_RUN_SUBMITTED` · `RESUMING`)에서 trainer 진행률 step이 복원 지점(`resume.json` `approved_step`, 처음부터면 0)을 넘으면, rank 0이 펜싱 테이블 `recovery_training_evidence`(Map)를 조건부로 쓴다 — 조건 `generation` · `owner` · `recovery_id` · `new_jobset_uid`가 모두 지금 실행과 같을 때만. 복구 컨트롤러가 이걸 읽어 RESUMING → COMPLETED (K8s `recovery-controller/recovery/evidence.py` progress 계약: `kind` · `schema_version` 1 · `job_id` · `recovery_id` · `generation` · `cluster` · `jobset_uid` · `event_id` · `observed_at` · `outcome` · `completed_step` · `checkpoint_loaded` + `restored_gen/step` 또는 `started_from_scratch`, 실패면 `failure_reason`). 컨트롤러가 300초 넘은 증거를 거절하므로 복구가 끝날 때까지 `EVIDENCE_REFRESH_SECONDS`(60)마다 다시 쓴다. 관측마다 `event_id`가 다르다(`…-progress-s{step}-t{observed_at}`, 컨트롤러가 같은 ID의 내용 변경을 거절). JobSet UID: relocator가 적는 `new_jobset_uid`는 관리 클러스터 UID라 EKS Pod(MultiKueue 복사본)는 모르므로, 표의 `new_jobset_name`이 내 이름(`job-{작업ID}-g{세대 4자리}`)과 같을 때 표의 `new_jobset_uid`를 그대로 쓴다(한송이 11/23 합의, Pod 소속의 독립 검증은 아님). 다르면 `evidence.jobset_mismatch` 로그 (`ckpt/evidence.py`).

자기 펜싱 기록 (GPU-257, relocator GPU-255): 세대 · owner 불일치로 STOP하면(`heartbeat_fenced` · `generation_or_owner_mismatch` · `approve_fenced`, `no_item` · 사용자 STOP 요청은 제외) 사이드카가 바로 끝나지 않고 SIGTERM을 기다린다. kubelet은 trainer가 끝난 뒤에야 네이티브 사이드카에 SIGTERM을 보내므로, 그때 **모든 Pod**가 내 STOP 이유와 상관없이 기록을 시도한다 — rank 0이 아닌 사이드카는 하트비트를 안 해서 펜싱을 모른 채 trainer(all_reduce로 같이 멈춤)만 끝날 수 있기 때문(11/23 EKS 시험). 진짜 펜싱인지는 아래 조건이 판단하므로 정상 완료 · 사용자 중단 · 항목 없음은 쓰지 않는다. 기록은 펜싱 항목에 자기 Pod 번호(`JOB_COMPLETION_INDEX`, 없으면 `RANK` — 둘 다 Indexed Job completion index. torch rank는 재시작 때 바뀔 수 있어 안 씀)를 남긴다 = "세대 N의 이 Pod trainer는 끝났다". 관리 클러스터와 끊겨 Pod를 못 보는 relocator가 이걸 옛 실행 종료 증거로 쓴다. 필드 `self_fence_gen` · `self_fence_cluster` · `self_fence_world_size` · `self_fence_ranks`(숫자 집합) · `self_fence_at`와 `self_fence_pods`(GPU-285: Pod 번호별 `name` · `uid` · `node` 맵 — 같은 번호 자리의 대체 Pod와 구분하려고 남기고, 비교는 복구 컨트롤러). Pod 정보는 jobspec의 Downward API env `POD_NAME`(metadata.name) · `POD_UID`(metadata.uid) · `NODE_NAME`(spec.nodeName)에서 읽고, 없는 칸은 빼며 셋 다 없으면 번호만 남긴다(옛 jobspec · 옛 사이드카 호환). 같은 세대에 Pod 정보 칸이 없는 옛 기록이 있으면 번호만 더한다. 같은 세대 기록이 있으면 `ADD self_fence_ranks`, 없거나 옛 세대 기록이면 내 번호 하나로 새로 SET(옛 번호가 섞이지 않게). 조건 `generation > :my_gen AND (attribute_not_exists(self_fence_gen) OR self_fence_gen <= :my_gen)` — 세대가 실제로 올라간 경우만, 더 새 세대 기록은 안 건드림. trainer가 멈춰 끝나지 않으면 기록이 없고 relocator는 Held (`fencing.record_self_fence`).
```yaml
livenessProbe:
  exec: {command: ["sh", "-c", "test $(( $(date +%s) - $(stat -c %Y /tmp/sidecar-alive) )) -lt 300"]}
  initialDelaySeconds: 60
  periodSeconds: 30
  failureThreshold: 2
```

### 승인 사건 발행 (Kafka)

rank 0 사이드카가 승인(OK · ALREADY)하면 `job.lifecycle` 토픽에 `checkpoint.approved`를 보낸다 → 수집기가 `data.checkpoints`에 저장.

- 환경 변수: `KAFKA_BOOTSTRAP`(없으면 발행 안 함) · `KAFKA_TOPIC_LIFECYCLE`(job.lifecycle) · `NODE_NAME`(Downward API `spec.nodeName`)
- `event_id` = `ckpt-{job}-g{세대 4자리}-s{step 8자리}` → 같은 step을 다시 보내도 DB에는 한 번만
- 메시지 키 = `job_id` (같은 job 사건은 같은 파티션 → 순서 유지)
- payload: `step` `format` `world_size` `manifest_key` `file_count` `size_bytes` `config_sha256`(필수, 수집기 기준) + `image_digest` `save_ms` · `save_blocking_ms`(rank 0 trainer가 `.done`에 남긴 저장 시간 JSON, 빈 `.done`이면 null — GPU-376) `upload_ms`(rank 0 업로드) `saved_at`(.done 시각) `approved_at`
  - `save_ms` = 저장 시작 → 모든 조각을 다 씀 (→ `data.checkpoints.save_ms`), `save_blocking_ms` = 그중 학습이 멈춘 시간 (비동기 저장이면 짧다, DB 칸 없이 `data.events.payload`)
- 최선 노력: Kafka 장애 · 전달 실패가 있어도 체크포인트 저장 · 승인은 그대로. 프로듀서는 `acks=all` · 멱등 · **30분**까지 재시도(`KAFKA_MESSAGE_TIMEOUT_MS`, 장애 복구 규약의 재개 대기 30분과 맞춤)

### 진행률 사건 발행 (Kafka `job.progress`, GPU-141)

rank 0 사이드카가 trainer가 쓰는 `PROGRESS_FILE`(`/progress/progress.json`)을 읽어 바뀌었을 때 `job.lifecycle`에 `job.progress`를 보낸다 → 수집기가 `data.job_progress`(작업당 1행)에 저장 → Backend가 `data.v_job_status`로 화면에 표시. 진행률 DynamoDB 테이블 · progress-reporter 사이드카를 대신한다 (`ckpt/progress.py`).

- 사이드카가 SIGTERM으로 끝날 때 마지막 상태가 아직 `RUNNING`이면 `STOPPED`로 보낸다 (GPU-231). trainer가 끝 상태를 못 쓰고 끝났다는 뜻(사용자 중단 · 펜싱 삭제 · 강제 종료)이고, 이유는 `job.lifecycle` 끝 사건을 본다. 진행률 상태 값: `RUNNING` · `COMPLETED` · `FAILED` · `STOPPED`

- 환경 변수: `PROGRESS_FILE`(없으면 끔) · `PROGRESS_INTERVAL_SECONDS`(30)
- 최소 30초 간격, 상태(`RUNNING` → `COMPLETED` · `FAILED`)가 바뀌면 바로, 사이드카 종료(SIGTERM) 때 남은 값 한 번 더
- `event_id` = `progress-{job}-g{세대 4자리}-s{step 8자리}`, `RUNNING`이 아니면 끝에 `-{status 소문자}`
- payload(파일에 있는 것만): `status` `step` `total_steps` `loss` `last_checkpoint_step` `checkpoint_every_steps` `checkpoint_count` `step_seconds`. `occurred_at` = 파일 갱신 시각
- 다른 세대가 쓴 파일 · 쓰는 중인 파일은 무시. 발행 실패는 로그만 (학습 · 승인 영향 없음)

### S3 대기열 (outbox) — VPN이 끊겨도 사건을 잃지 않게

EKS → 온프레 Kafka는 사이트 간 VPN을 지난다. 오래 끊기거나 그 사이 Pod가 교체되면 프로듀서 메모리에만 있던 사건이 사라진다. 그래서 Kafka로 못 보낸 사건은 S3에 보관했다가 다시 보낸다 (Confluence 「VPN 끊김 시 Kafka 사건 유실 문제」 제안 C).

| 언제 대기열로 가나 | 어떻게 |
|---|---|
| 전달 최종 실패 (30분 재시도 초과) | 실패 콜백에서 저장 |
| 보내기 즉시 오류 (버퍼 가득 등) | 예외 처리에서 저장 |
| 종료(SIGTERM) 때 못 보낸 사건 | `flush` 5초 안에 못 보내면 `purge` → 실패 콜백 → 저장 |

- 위치: `s3://{CKPT_BUCKET}/events-outbox/ckpt-sidecar/{event_id}.json` (`OUTBOX_PREFIX`, 빈 값이면 대기열 끔). 내용 = 토픽 · 키 · 사건 JSON · 저장 시각 · 이유
- 같은 사건은 같은 키라 여러 번 저장돼도 1개. 수집기가 `event_id`로 중복을 버려서 다시 보내도 안전
- 대기열 저장이 실패해도 예외 없이 로그(`outbox.store_failed`)만 남김
- **다시 보내기** (온프레에서 실행): `python -m ckpt.outbox` — `REPLAY_INTERVAL_S`(60)마다 대기열을 읽어 Kafka로 보내고 전달 확인(acks=all)된 것만 지움. `--once`는 한 번만. 깨진 객체는 건너뛰고 남겨 둠(사람이 확인)
- 필요 권한 (박기현): 학습 Pod 역할 `s3:PutObject` on `events-outbox/*` · 다시 보내기(온프레 인증 경로) `s3:ListBucket`(prefix `events-outbox/`) · `GetObject` · `DeleteObject`
- 남는 한계: 강제 종료(SIGKILL) · 노드 전원 차단 순간 메모리에만 있던 사건은 여전히 잃을 수 있음

## trainer와의 약속

- 저장: `CKPT_DIR/step-XXXXXXXX/`에 다 쓴 뒤 마지막에 `step-XXXXXXXX.done`
  - `.done` 내용 (GPU-376): 빈 파일이어도 되고, devoops_ckpt 라이브러리는 JSON `{"save_ms", "save_blocking_ms", "async"}`을 쓴다 (임시 파일 `.done.<pid>.tmp` → rename). 사이드카는 이름으로 판단하고, 내용은 rank 0 것만 읽어 `checkpoint.approved`의 `save_ms` · `save_blocking_ms`로 보낸다 (못 읽으면 null)
  - 비동기 저장(`CKPT_ASYNC_SAVE=1`, 잡 설정 `checkpoint_policy.async_save`, 당분간 FSDP만)이어도 `.done`은 모든 rank의 파일 쓰기가 끝난 뒤에만 생긴다 → 사이드카 동작은 같다
- step마다 `CKPT_DIR/STOP` 확인 → 있으면 저장 없이 종료 코드 75
- 재개: ckpt-init이 `CKPT_DIR/resume.json`(`approved_step` · `start_step` · `step_dir`)을 남긴다 **[노찬경과 형식 합의 필요]**

## 테스트 (AWS 없이, moto 서버)

```bash
python -m venv .venv && .venv/bin/pip install -r checkpoint/requirements-dev.txt
cd checkpoint && ../.venv/bin/python -m pytest -q
```

## 실제 DCP 흐름 확인 (`examples/`)

```bash
.venv/bin/pip install -r checkpoint/requirements-dev.txt
cd checkpoint && ../.venv/bin/python examples/dcp_flow.py     # moto, AWS 불필요
```

- `tiny_trainer.py`: FSDP2(CPU · gloo) 작은 trainer. 위 약속 3가지를 지키는 예시
- `dcp_flow.py`: A 끊김 없는 학습 체크섬 == B step 25 강제 종료 → 승인본 20에서 재개한 학습 체크섬, C 학습 도중 세대 +1 → STOP → 종료
- **torchrun은 worker의 종료 코드 75를 1로 바꿔 돌려준다.** 그래서 Backend jobspec의 trainer 실행 스크립트가 torchrun이 끝난 뒤 `$CKPT_DIR/STOP`이 있으면 `exit 75`, 없으면 원래 코드로 끝낸다 (Backend `internal/service/jobspec`, 11/12 반영). STOP은 사이드카가 DynamoDB 조건부 갱신이 거부됐을 때(세대 · owner 불일치 = 펜싱)만 쓰므로 75 = 펜싱으로 멈춤, 일반 학습 실패는 원래 코드 (한송이 11/17 합의)

## 남은 것

- 노찬경 train.py에 약속 3가지 적용 확인 (예시: `examples/tiny_trainer.py`)
- 실제 Kafka(3대)로 발행 → 수집기 저장까지 확인
- 저장 · 업로드 시간 측정 → 저장 주기 결정
- 학습 데이터 manifest 형식 (백엔드와 합의)
- 컨테이너 이미지 · JobSet 템플릿 연결
