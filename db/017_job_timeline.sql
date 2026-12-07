-- GPU-368: 학습 화면 타임라인. 016 다음 data_app으로 실행. 재실행 가능.
-- 사용자에게 보여 줄 작업 사건만 job_timeline에 둔다: 학습 시작 · 사용자 중단 · 다시 시작 요청 · 재개 · 완료.
-- 학습 실패는 기존 training_refusals(016)를 그대로 쓰고, 화면용 뷰 v_job_timeline에서 합친다.
SET search_path = data;

CREATE TABLE IF NOT EXISTS job_timeline (
  event_id    text PRIMARY KEY REFERENCES events(event_id) ON DELETE CASCADE,
  job_id      text NOT NULL,
  generation  integer NOT NULL CHECK (generation > 0),
  occurred_at timestamptz NOT NULL,
  kind        text NOT NULL CHECK (kind IN ('started','user_stopped','restart_requested','resumed','completed')),
  cluster     text,
  from_step   bigint            -- resumed: 이어받은 승인 체크포인트 step (없으면 NULL)
);
CREATE INDEX IF NOT EXISTS job_timeline_job_idx ON job_timeline (job_id, occurred_at);

-- 사건 하나를 화면 항목 종류로. 보여 주지 않는 사건은 NULL. 수집기와 아래 다시 채우기가 같은 함수를 쓴다.
--   job.started   세대 1 → started (세대 2 이상은 재개로 본다)
--   job.resumed   → resumed (사용자 다시 시작 · 자동 복구 모두)
--   job.cancelled reason=user → user_stopped (job.stopped는 화면 밖 수동 삭제라 뺀다)
--   job.submitted 세대 2 이상 + restart_reason=user → restart_requested (자동 복구 재제출은 recovery_id만 있어 빠짐)
--   job.completed → completed
CREATE OR REPLACE FUNCTION job_timeline_kind(type text, generation integer, payload jsonb)
RETURNS text LANGUAGE sql IMMUTABLE SET search_path = data AS $$
  SELECT CASE
    WHEN type = 'job.started' THEN CASE WHEN generation > 1 THEN 'resumed' ELSE 'started' END
    WHEN type = 'job.resumed' THEN 'resumed'
    WHEN type = 'job.cancelled' AND payload->>'reason' = 'user' THEN 'user_stopped'
    WHEN type = 'job.submitted' AND generation > 1 AND payload->>'restart_reason' = 'user' THEN 'restart_requested'
    WHEN type = 'job.completed' THEN 'completed'
  END
$$;

-- events에 이미 들어간 사건 하나를 job_timeline에 넣는다 (보여 줄 사건이 아니면 아무것도 안 함).
-- 재개는 그 시각까지 이전 세대에서 승인된 마지막 체크포인트 step을 함께 남긴다.
CREATE OR REPLACE FUNCTION job_timeline_add(p_event_id text)
RETURNS boolean LANGUAGE sql SET search_path = data AS $$  -- 호출 계정의 search_path와 무관하게
  WITH ins AS (
    INSERT INTO job_timeline (event_id, job_id, generation, occurred_at, kind, cluster, from_step)
    SELECT e.event_id, e.job_id, e.generation, e.occurred_at, k.kind,
           COALESCE(NULLIF(e.cluster, ''), NULLIF(e.payload->>'cluster', '')),
           CASE WHEN k.kind = 'resumed' THEN
             (SELECT max(c.step) FROM checkpoints c
              WHERE c.job_id = e.job_id AND c.generation < e.generation AND c.approved_at <= e.occurred_at)
           END
    FROM events e
    CROSS JOIN LATERAL (SELECT job_timeline_kind(e.type, e.generation, e.payload) AS kind) k
    WHERE e.event_id = p_event_id AND k.kind IS NOT NULL
      AND NULLIF(e.job_id, '') IS NOT NULL AND e.generation > 0
    ON CONFLICT (event_id) DO NOTHING
    RETURNING 1)
  SELECT EXISTS (SELECT 1 FROM ins)
$$;

-- 과거 기록 다시 채우기
SELECT count(*) FILTER (WHERE job_timeline_add(event_id)) AS backfilled
FROM events
WHERE topic = 'job.lifecycle'
  AND type IN ('job.started','job.resumed','job.cancelled','job.submitted','job.completed');

-- 화면용: 위 항목 + 학습 실패(사용자 코드 오류로 자동 복구 거절, 016)
CREATE OR REPLACE VIEW v_job_timeline AS
SELECT event_id, job_id, generation, occurred_at, kind, cluster, from_step, ''::text AS message
FROM job_timeline
UNION ALL
SELECT event_id, job_id, generation, occurred_at, 'failed', NULL::text, NULL::bigint, message
FROM training_refusals;
COMMENT ON VIEW v_job_timeline IS
  'GPU-368: 학습 화면 타임라인. kind = started · user_stopped · restart_requested · resumed · completed · failed';

DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'data_collector') THEN
    GRANT SELECT, INSERT ON job_timeline TO data_collector;
  END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'backend_ro') THEN
    GRANT SELECT ON v_job_timeline TO backend_ro;
  END IF;
END $$;
