# collector — Kafka 사건 → 데이터 DB

Kafka 토픽의 사건을 읽어 PostgreSQL `gpuf_data`의 `data` 스키마(`db/001_init.sql`)에 저장한다.

## 동작

| 단계 | 내용 |
|---|---|
| 읽기 | 소비자 그룹 `data-collector`, 자동 커밋 끔, 최대 `BATCH_SIZE`개씩 |
| 저장 | 모든 사건 → `events` (같은 `event_id`는 무시) |
| 거부 | 형식 오류(JSON 아님 · 필수 필드 없음 · 시간대 없는 시각) → `event_rejects`에 원본 바이트 보관 |
| 파생 | `experiment.*` → `experiments`, `checkpoint.approved` → `checkpoints`, `job.*` → `job_runs`, `job.progress` → `job_progress`(작업당 최신 1행, GPU-141), 학습 화면 타임라인 항목 → `job_timeline`(GPU-368) |
| 커밋 | DB 커밋 **뒤에** Kafka 오프셋 커밋 (최소 한 번 전달 + `event_id` 중복 제거 = 정확히 한 번 저장) |

- 메시지마다 savepoint: 한 메시지가 DB 오류(값 범위 등)를 내면 그것만 `event_rejects`로 보내고 나머지는 계속 저장한다.
- DB 연결 오류: 커밋하지 않고 읽은 위치를 되감은 뒤 `RETRY_SLEEP_S` 기다렸다가 같은 묶음을 다시 처리한다.
- 파생에 필요한 필드가 없으면 파생만 건너뛴다 (원본은 `events`에 남음, 로그 `collector.derive_skipped`).
- 복구로 생긴 세대(`job.submitted` 없이 `job.resumed`만 옴)는 같은 작업의 이전 세대에서 `exp_id` · `gpus` · `strategy` · `config_sha256` · `image_digest`를 이어받는다. `queue` · `cluster`는 복구 때 바뀌므로 이어받지 않는다.
- 실험 사건이 작업보다 늦게 와도 그 작업의 모든 세대에 `exp_id`를 붙인다.

### 파생에 필요한 payload 필드

| 사건 | 필수 | 선택 |
|---|---|---|
| `experiment.started` | `exp_id`, `scenario`, `policy`, `spare_enabled` | `name`, `fault_type`, `checkpoint_every_steps`, `conditions`, `note` |
| `experiment.ended` | `exp_id` | |
| `checkpoint.approved` | 봉투 `job_id`·`generation` + `step`, `format`, `world_size`, `manifest_key`, `file_count`, `size_bytes`, `config_sha256` | `image_digest`, `save_ms`, `upload_ms`, `saved_at`, `approved_at` (`save_blocking_ms`는 칸 없이 `data.events.payload`에만, GPU-376) |
| `job.submitted` | 봉투 `job_id`·`generation` | `jobset_name`, `gpus`, `strategy`, `queue`, `exp_id`, `config_sha256`, `image_digest` |
| `job.started` · `job.resumed` · `job.completed` · `job.failed` · `job.fenced` · `job.stopped` · `job.cancelled` | 봉투 `job_id`·`generation` | |
| `job.progress` | 봉투 `job_id`·`generation` + `step` | `status`, `total_steps`, `loss`, `last_checkpoint_step`, `checkpoint_every_steps`, `step_seconds` (빠진 칸은 이전 값 유지, 더 새로운 세대·시각일 때만 덮어씀) |

학습 화면 타임라인 (`db/017_job_timeline.sql`, GPU-368): 사용자에게 보여 줄 사건만 `job_timeline`에 넣고, 뷰 `data.v_job_timeline`이 학습 실패(`training_refusals`)와 합친다. 어떤 사건을 넣을지는 SQL 함수 `job_timeline_kind`(수집기 · 다시 채우기 공용) 한 곳에서 정한다.

| kind | 원본 사건 |
|---|---|
| `started` | `job.started` (세대 1) |
| `user_stopped` | `job.cancelled`, payload `reason=user` (`job.stopped`는 수동 삭제라 뺌) |
| `restart_requested` | `job.submitted` 세대 2 이상, payload `restart_reason=user` (자동 복구 재제출 제외) |
| `resumed` | `job.resumed` (사용자 다시 시작 · 자동 복구 모두). `from_step` = 그 시각까지 이전 세대에서 승인된 마지막 체크포인트 step |
| `completed` | `job.completed` |
| `failed` | `training_refusals` (사용자 코드 오류로 자동 복구 거절) |

HOLD 관리 (`db/021_recovery_hold_views.sql`, GPU-379, 계약 Backend `docs/hold-kafka-contract.md`): Backend는 DynamoDB 대신 두 뷰를 `backend_ro`로 읽는다.

| 뷰 | 원본 | 규칙 |
|---|---|---|
| `data.v_recovery_hold_state(source_event_id, snapshot)` | `recovery.state` (컨트롤러, `recovery.action`, 30초마다) | **events에 안 넣고** `data.recovery_hold_state`에 덮어씀. 큰 `stateVersion` 우선, 같은 버전은 `observedAt`만 갱신(스냅샷 내용 그대로), 옛 버전 무시. `sourceEventId` · `stateVersion`(양의 정수) · `observedAt`(시간대 포함)이 없으면 `event_rejects` |
| `data.v_recovery_hold_requests(source_event_id, request_id, requested_at, request)` | `recovery.evidence_recheck_requested` (Backend) + `recovery.hold_recheck_result` (컨트롤러) · `recovery.evidence_recheck_result` (분류기) | events에 저장 후 뷰에서 묶음. 유효 action은 계약의 둘뿐(`recheck_after_repair` → handler controller, `recheck_fault` → handler classifier), 모르는 action은 안 나옴. 묶는 칸: request_id · source_event_id · action · job_id · generation 같음, 컨트롤러 결과는 state_version · hold_recorded_at도 같음, 분류기 결과는 분류기 계약 칸만 (요청 handler와 결과 종류가 맞아야 함). 결과가 먼저 와도 요청이 오면 묶임. `status.state` = published → accepted → consumed · rejected · expired (늦게 온 accepted는 종료 상태를 못 덮음), 분류기는 completed + retryable(no_evidence · lookup_failed). `status.outcome`: 분류기 published → `new_fault_event`(새 gpu.fault, `newEventId`), 컨트롤러는 request_state — 둘 다 복구 완료가 아님. 원본이 사라져도 행 삭제 · 완료 처리 없음 (송이 12/8, 023) |

이 HOLD 제어 사건들은 장애 화면 뷰 `v_ui_incident_events`에 나오지 않는다. 배포 순서: 021 + 수집기 → 컨트롤러 `hold_control` 켜기 (수집기보다 먼저 켜면 스냅샷이 events에 쌓임).

화면용 뷰 `data.v_job_status` (`db/003_job_progress.sql`): 작업마다 최신 세대 1행 + `state`(PENDING · RUNNING · COMPLETED · FAILED · FENCED · STOPPED) · `recovery_count` · 진행률 · 마지막 **승인** 체크포인트(`last_approved_step`). 학습 실패 이유 한 줄은 `progress_error` (`db/005_progress_error.sql`, GPU-188).

## 환경 변수

| 변수 | 기본값 |
|---|---|
| `KAFKA_BOOTSTRAP` | (필수) 브로커 목록 `host:port,...` |
| `KAFKA_GROUP` | `data-collector` |
| `KAFKA_TOPICS` | `gpu.fault,recovery.action,job.lifecycle,monitoring.log,recovery.evidence.request,recovery.evidence.result` (`fault.injection`은 안 씀 — 주입은 CLI 수동, ADR-33. `recovery.evidence.*`는 HOLD 재검토, GPU-379) |
| `PGHOST` `PGPORT` `PGDATABASE` `PGUSER` `PGPASSWORD` `PGSSLMODE` | libpq 표준. `PGUSER=data_collector` (비밀번호는 Secret으로 주입) |

### DB 계정 (`db/002_roles.sql`)

| 계정 | 권한 | 용도 |
|---|---|---|
| `data_collector` | `events` 읽기·추가, `event_rejects` 추가, `experiments`·`job_runs` 읽기·추가·수정, `checkpoints` 읽기·추가. 삭제·DDL·`results` 없음. `statement_timeout` 30s | 수집기 |
| `postgres_exporter` | `pg_monitor` (통계 읽기만), 데이터 테이블 접근 없음, 연결 3개까지 | 모니터링 (ADR-18) |
| `backend_ro` (`db/004_backend_role.sql`) | `v_job_status` · `job_runs` · `job_progress` · `checkpoints` · `v_job_timeline`(017) 읽기만. `events` 등 사건 원본 · 쓰기 없음. `statement_timeout` 5s, 연결 10개까지 | Backend 화면 (GPU-141) |

적용 순서: `001_init.sql`(data_app) → `002_roles.sql`(postgres) → `003_job_progress.sql`(data_app) → `004_backend_role.sql`(postgres) → `\password backend_ro` → `005_progress_error.sql`(data_app) → `006_incidents_skip_restart.sql`(data_app, 사용자 다시 시작의 `job.resumed`를 `v_incidents` 복구 시각에서 뺌, GPU-234) → `007_incident_start.sql`(data_app, 수동 주입 기록 표 `data.injections` + 장애 시작 출처, GPU-239) → `008_recovery_held_view.sql`(data_app, HOLD 목록 뷰, GPU-252) → `009_incident_window.sql`(data_app, 감지 · 분류 사건을 장애 시작 뒤 15분 안으로, GPU-269) → `010_incident_resume.sql`(data_app, 복구 끝 = 새 세대가 승인본 다음 step을 실제로 진행한 첫 시각, `job.resumed`는 `pods_ready_at` 중간 단계로, GPU-283) → `011_incident_start_evidence.sql`(data_app, 주입 기록 없는 장애의 시작 = 신호 ts보다 이른 실패 증거 `job.failed` · `job.init_failed` · `job.progress` FAILED/STOPPED, `start_source = evidence` · 주입 장애의 추정 오차 `start_estimate_err_s`, GPU-316) → `012_incident_job_match.sql`(data_app, 주입 · 신호를 같은 노드 15분 창 또는 같은 작업 ID 30분 창으로 엮음 — 노드 없는 신호 · 15분 넘게 늦은 감지, GPU-321) → `013_incident_dedup.sql`(data_app, 자연 장애의 rank별 중복 신호를 같은 작업 · 세대 120초 안이면 한 장애로, GPU-339) → `014_incident_stall_start.sql`(data_app, 조용히 멈춘 장애의 시작 = 그 세대의 마지막 정상 진행 시각 — 마지막 정상 진행과 실패 증거(없으면 신호) 사이 공백이 90초를 넘고 신호 전 30분 안일 때. `fault_start_evidence()` 함수만 교체, GPU-340) → `015_incident_phases.sql`(data_app, 복구 구간별 시간 뷰 `v_incident_phases` — 분류 → 옛 세대 끝(`job.fenced`) → 새 세대 제출 → 배치 → 입장 → Pod Ready → 첫 step 간격, 더하면 MTTR. `v_incidents`는 그대로, GPU-267). → `016_ui_incident_events.sql`(data_app, UI용 장애 사건 · 사용자 거절 `training_refusals`, GPU-352) → `017_job_timeline.sql`(data_app, 학습 화면 타임라인 `job_timeline` + 뷰 `v_job_timeline`, 과거 기록 다시 채움, GPU-368) → `018_incident_same_node_dedup.sql`(data_app, 스팟 예고 뒤 같은 노드 5분 안 소실 신호를 한 장애로, GPU-370) → `019_incident_next_injection_bound.sql`(data_app, 주입 장애의 사건은 같은 작업의 다음 주입 전까지, GPU-375) → `020_ui_recovery_decision.sql`(data_app, 장애 화면에 복구 판정 액션 · 상태, GPU-374) → `021_recovery_hold_views.sql`(data_app, HOLD 상태 · 재검토 요청 뷰, GPU-379) → `022_site_recovered_exclude.sql`(data_app, 사이트 정상화 사건 `suggested_action: none` · `site_evidence.state: recovered`를 장애에서 빼고 장애 화면에서 recovery로, `category: network`는 platform, GPU-381) → `023_hold_contract_align.sql`(data_app, HOLD 재검토 요청 뷰를 계약에 맞춤: 계약 action만 · handler · 분류기 계약 칸 연결 · `status.outcome`, GPU-379) → `024_incident_evacuation_by_recovery_id.sql`(data_app, `v_incident_phases` 끝에 `evacuated` · `evac_end_at` · `evac_end_source` — `job.fenced`가 없어도 다음 제출의 `recovery_id`가 spot · node 장애면 대피, 옛 세대 끝은 `job.failed`. 기존 칸 그대로, GPU-386) → `025_incident_injection_node_bound.sql`(data_app, 작업 ID 없는 주입은 같은 노드의 다음 주입 전까지만 사건을 찾음 — 019는 같은 작업만 봐서 `--job` 없는 주입은 상한이 없었다, GPU-406). 005 뒤에는 003을 다시 돌리지 않는다 (뷰 칸 수가 달라 교체 거부).

### 장애 시작 시각 (측정, GPU-239)

장애 주입은 사람이 CLI로 직접 한다 (ADR-33). `v_incidents`는 장애 1건의 시작(`injected_at`)을 세 곳에서 찾고 출처를 `start_source`에 남긴다.

| 출처 | 언제 | 시작 시각 |
|---|---|---|
| `manual` | 기록표의 주입 시각을 `python -m collector.injection add`로 넣었을 때 | 넣은 시각 |
| `event` | 옛 시험 데이터의 `fault.injected` 사건 | 사건 시각 |
| `signal` | 주입 기록이 없는 장애 (스팟 회수 등 자연 장애) | 분류기 첫 신호의 `payload.ts`, `dedup_key`마다 1건 |

주입(manual · event) 뒤 같은 노드에서 15분 안에 온 분류기 신호는 그 주입의 감지로 보고 따로 세지 않는다. 감지(`first_signal_at`) · 분류(`classified_at`)도 장애 시작 뒤 15분 안의 사건만 붙인다 — 창 밖이면 비워 둔다(같은 노드의 나중 장애가 엮이지 않게, GPU-269).

장애 1건으로 묶는 규칙 (지금 기준, 018 · 019 · 022):
- 자연 장애: 같은 작업 · 세대의 신호가 120초 안이면 한 장애(GPU-339). 앞 신호가 스팟 예고(`source = spot`)이고 같은 노드에서 5분 안에 온 노드 소실 신호도 같은 장애(GPU-370). 세대가 다르면 별개
- 주입 장애: 감지 · 분류 · 복구 사건은 같은 작업의 **다음 주입 직전까지만** 찾는다(`next_injected_at`, GPU-375). 다음 주입 전까지 복구가 없으면 MTTR은 비움(NULL) — 뒤 주입의 복구를 빌려 오지 않음
- 사이트 정상화 사건(`suggested_action: none` + `site_evidence.state: recovered`)은 장애로 세지 않는다(GPU-381). `category: network`(VPN 단절)는 장애 화면에서 platform

```sh
# 주입 직후 (data_app, libpq 환경 변수). 시간대가 없으면 KST
python -m collector.injection add --at "2026-11-20 14:03:21" --node ip-172-28-74-75.us-east-2.compute.internal \
    --kind trainer_kill --job eb497561 --note "rank 1 워커 kill -9"
python -m collector.injection list
python -m collector.measure --exp <실험> ...    # 그 뒤 측정
```

맥에서는 DB에 바로 붙지 못하므로(pg_hba) DB VM에서 SQL로 넣어도 같다:

```sh
ssh dbvm "sudo -u postgres psql -d gpuf_data -c \"SET ROLE data_app; INSERT INTO data.injections (injected_at, node, job_id, kind, note) VALUES ('2026-11-20 14:03:21+09', 'ip-172-28-74-75.us-east-2.compute.internal', 'eb497561', 'trainer_kill', 'rank 1 kill -9')\""
```

슈퍼유저로 실행한 뒤 `\password data_collector`, `\password postgres_exporter`로 비밀번호를 지정하고, `pg_hba.conf`에 필요한 주소만 허용한다.
| `BATCH_SIZE` · `POLL_TIMEOUT_S` · `RETRY_SLEEP_S` | `500` · `1.0` · `5` |

## 실행

```bash
docker build -t devoops/collector collector
docker run --rm -e KAFKA_BOOTSTRAP=... -e PGHOST=... -e PGDATABASE=gpuf_data -e PGUSER=... -e PGPASSWORD=... devoops/collector
```

## 측정 (GPU-187)

`collector/measure.py`: 실험의 작업마다 ADR-15 측정값을 계산해 `data.results`에 쓴다. **표 주인(data_app)으로 실행** (data_collector는 results 권한 없음). 같은 입력이면 같은 값 (다시 돌리면 덮어씀).

```bash
python -m collector.measure --exp e2e-1117                                   # job_runs.exp_id로 작업 선택
python -m collector.measure --exp e2e-1117 --jobs 0cb3b0c3,3989c020 --create-exp "11/17 E2E"   # exp_id 연결 전
python -m collector.measure --exp e2e-1117 --since 2026-11-17T09:00+09:00 --until 2026-11-17T18:00+09:00 --create-exp "11/17"
... --dry-run                                                                # 계산만
```

| 값 | 계산 |
|---|---|
| `detect_s` · `classify_s` · `recover_s` | 그 작업 장애들의 `v_incidents` 평균. MTTD = detect, MTTR = classify + recover |
| `lost_steps` | 세대 교체마다 (옛 세대 마지막 `job.progress` step − 재개에 쓴 승인 step) 합 |
| `wait_s` | 첫 제출 → 첫 학습 시작 |
| `ettr` | (할당 − 정지 − 재계산) ÷ 할당. 정지 = 장애 시작(주입 시각, 없으면 옛 세대 종료) → 새 세대가 학습을 다시 진행한 첫 시각(승인본 다음 step의 첫 `job.progress` RUNNING, 없으면 `job.resumed`, 그것도 없으면 새 세대 시작 — Pod Ready에서 끊으면 승인본 받기 · 불러오기가 빠져 ETTR이 높게 나옴, GPU-404), 재계산 = 날아간 step × step 시간. step 시간은 trainer가 `job.progress`에 보낸 `step_seconds`, 없으면(저장 간격 고정 잡) 같은 세대의 이어진 진행 보고 (시각 차 ÷ step 차) 중앙값 (GPU-371) |

출력 JSON의 `summary`가 실험 단위 발표 지표 (장애 수로 가중한 MTTD · MTTR, 작업 평균 ETTR, 날아간 step 합).

## 테스트

임시 PostgreSQL 16을 띄우고 실제 `db/001_init.sql`을 적용한 뒤, 가짜 Kafka 메시지로 검증한다 (Kafka 불필요).

```bash
cd collector
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
PG_BIN=/opt/homebrew/opt/postgresql@16/bin .venv/bin/python -m pytest -q
```

확인 항목: 중복 무시 · 형식 오류 보관 · experiments/job_runs/checkpoints 파생 · 실험보다 먼저 온 job 연결 · 세대 이어받기 · 불량 메시지 격리 · DB 끊김 시 되감기·미커밋 · `v_incidents` 계산.

### 실제 경로 시험 (Kafka → 수집기 → DB)

`scripts/e2e_events.py`가 작업 1개의 흐름(실험 시작 → 제출 → 시작 → 체크포인트 승인 → 장애 주입 → 펜싱 → 세대 2 재개 → 실험 종료)과 중복 1건 · 형식 오류 1건을 `키|JSON` 줄로 만든다. 표준 라이브러리만 써서 Kafka VM에서 바로 실행된다. `--prefix`를 시험마다 바꾸면 사건 ID가 겹치지 않는다. `gpu.fault` · `recovery.action`은 복구 컨트롤러가 읽을 수 있어 쓰지 않는다.

```bash
B=172.30.0.40:9092,172.30.0.41:9092,172.30.0.42:9092
python3 e2e_events.py --prefix t1 --topic job.lifecycle | /opt/kafka/bin/kafka-console-producer.sh \
  --bootstrap-server $B --topic job.lifecycle --producer-property acks=all --property parse.key=true --property key.separator='|'
```


### Training · Admin 사건 조회 (GPU-352)

분류기 실제 발행 계약인 **topic `gpu.fault`, type `fault.detected`, payload `category=app`, `suggested_action=refuse`**만 사용자 오류다. 유효한 `job_id`와 양수 `generation`을 함께 저장한다. 수집기는 원본 `events`와 파생 `training_refusals`를 같은 트랜잭션에 기록하고 `event_id`로 중복을 제거한다. 작업·세대가 없는 사건은 원본에 보관하고 사용자 오류로 노출하지 않는다. 단순 FAILED나 app 라벨만으로 사용자가 원인이라고 추정하지 않는다.

`data.v_ui_incident_events`는 fault/recovery 사건과 작업·체크포인트 흐름을 제공한다. 원인은 user/platform/injected/unknown으로 구분하며 미확정 사건도 Admin에 남긴다. 수동 주입은 `manual:<injection_id>`로 구분한다. Backend 계정은 이 뷰만 SELECT할 수 있고 원본 events 접근 권한은 추가하지 않는다.

**배포 순서: DB 016 → Data collector → Backend → Frontend.** 기존 015까지 적용된 DB에서 소유자 `data_app`으로 `db/016_ui_incident_events.sql`을 실행한다. 016은 재실행 가능하며 기존 원본의 app/refuse 기록을 backfill한다. 이전 수집기가 원본만 저장해도 뷰는 같은 조건으로 해석하므로 전환 중 누락을 방지한다. DB 마이그레이션은 이미지 배포만으로 자동 실행되지 않는다.

Backend `/api/jobs/{id}/incidents`는 작업 ID + user 원인으로 강제 제한한다. Training의 **오른쪽 타임라인**은 이 API만 사용하며 일반 실행·인프라·복구 사건은 표시하지 않는다. `/api/admin/incidents`는 전체 장애·복구, 작업 ID/원인/복구 ID 필터와 커서 페이지네이션을 제공한다. 선택한 작업의 전체 세대 흐름은 `includeLifecycle=true&jobId=...`로 읽는다. 노드·시간만으로 서로 다른 작업을 엮지 않는다. DB 미설정·조회 실패는 오류로 반환하며 목업을 대신 표시하지 않는다. 화면 경로 분리는 별도 관리자 인증 기능을 추가하지 않는다.

컨테이너 등 **폐기 가능한 전용 DB**로도 테스트할 수 있다. 아래 옵션은 data 스키마를 초기화하므로 운영 DB에는 사용하지 않는다.

```sh
COLLECTOR_TEST_PG_DSN='host=127.0.0.1 port=59246 dbname=gpuf_data' python -m pytest -q
```
