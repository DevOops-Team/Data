-- 012_incident_job_match.sql — v_incidents: 주입 · 신호를 노드뿐 아니라 작업 ID로도 엮는다 (GPU-321, 2026-11-30)
-- 실행: data_app으로 (뷰 소유자), 011 다음.  psql -v ON_ERROR_STOP=1 -1 -d gpuf_data -f 012_incident_job_match.sql
-- 다시 실행해도 안전. 칸은 011과 같다 (이름 · 순서 그대로), 엮는 조건만 바뀐다.
--
-- 011까지 장애 시작(주입 · 자연 장애)과 감지 · 분류 사건은 같은 노드 + 15분 창으로만 엮었다 (GPU-269). 11/30 시험에서
--   - 16d60026 디스크 채우기: 분류기 신호(jobset failed)에 node가 비어 감지 · 분류 · 복구가 계산되지 않음
--   - 2af544ba 통신 차단: 학습이 15분 멈춘 뒤에야 신호 → 15분 창 밖이라 주입 행과 신호 행이 따로 나뉨
-- 그래서 같은 노드(15분 창) 또는 같은 작업 ID(30분 창)면 엮는다. 다른 작업의 같은 노드 신호는 지금처럼 15분 창.
-- fault_start_evidence()는 011 그대로 쓴다.

SET search_path = data;

CREATE OR REPLACE VIEW v_incidents AS
WITH injected AS (
  SELECT 'manual:' || i.injection_id AS injection_id, i.node, i.injected_at AS started_at, i.job_id,
         'manual' AS start_source
  FROM injections i
  UNION ALL
  SELECT e.event_id, e.node, e.occurred_at, e.job_id, 'event'
  FROM events e WHERE e.type = 'fault.injected'
),
natural_faults AS (
  SELECT DISTINCT ON (COALESCE(e.payload->>'dedup_key', e.event_id))
         e.event_id, e.node, COALESCE((e.payload->>'ts')::timestamptz, e.occurred_at) AS signal_at, e.job_id,
         e.generation, e.occurred_at
  FROM events e
  WHERE e.type IN ('fault.detected','fault.held')
  ORDER BY COALESCE(e.payload->>'dedup_key', e.event_id), e.occurred_at
),
starts AS (
  SELECT injection_id, node, started_at, job_id, start_source FROM injected
  UNION ALL
  SELECT n.event_id, n.node,
         LEAST(n.signal_at, ev.at),                                        -- 증거가 더 이르면 증거 (GPU-316)
         n.job_id,
         CASE WHEN ev.at < n.signal_at THEN 'evidence' ELSE 'signal' END
  FROM natural_faults n
  CROSS JOIN LATERAL (SELECT fault_start_evidence(n.job_id, n.generation, n.signal_at) AS at) ev
  WHERE NOT EXISTS (SELECT 1 FROM injected j
                    WHERE n.occurred_at >= j.started_at
                      AND ((j.node = n.node     AND n.occurred_at < j.started_at + interval '15 minutes')
                        OR (j.job_id = n.job_id AND n.occurred_at < j.started_at + interval '30 minutes')))
)
SELECT st.injection_id,
       st.node,
       st.started_at                                         AS injected_at,
       jb.job_id                                             AS job_id,
       sig.signal_ts                                         AS raw_signal_at,
       sig.occurred_at                                       AS first_signal_at,
       cls.occurred_at                                       AS classified_at,
       res.occurred_at                                       AS resumed_at,
       EXTRACT(EPOCH FROM sig.occurred_at - st.started_at)   AS detect_s,
       EXTRACT(EPOCH FROM cls.occurred_at - st.started_at)   AS classify_s,
       EXTRACT(EPOCH FROM res.occurred_at - cls.occurred_at) AS recover_s,
       EXTRACT(EPOCH FROM sig.occurred_at - sig.signal_ts)   AS signal_lag_s,
       st.start_source,
       rdy.occurred_at                                       AS pods_ready_at,
       EXTRACT(EPOCH FROM rdy.occurred_at - cls.occurred_at) AS pods_ready_s,
       est.at                                                AS est_start_at,
       CASE WHEN st.start_source IN ('manual','event')       -- 추정 − 실제 주입 (음수 = 주입보다 이르게 추정)
            THEN EXTRACT(EPOCH FROM est.at - st.started_at) END AS start_estimate_err_s
FROM starts st
LEFT JOIN LATERAL (
  SELECT e.occurred_at, e.job_id, e.generation, (e.payload->>'ts')::timestamptz AS signal_ts FROM events e
  WHERE e.type IN ('fault.detected','fault.held') AND e.occurred_at >= st.started_at
    AND ((e.node = st.node     AND e.occurred_at < st.started_at + interval '15 minutes')   -- 다른 장애의 나중 사건 제외 (GPU-269)
      OR (e.job_id = st.job_id AND e.occurred_at < st.started_at + interval '30 minutes'))  -- 노드 없는 신호 · 늦은 감지 (GPU-321)
  ORDER BY e.occurred_at LIMIT 1) sig ON true
LEFT JOIN LATERAL (
  SELECT e.occurred_at, e.job_id, e.generation FROM events e
  WHERE e.type IN ('fault.detected','fault.reclassified') AND e.occurred_at >= st.started_at
    AND ((e.node = st.node     AND e.occurred_at < st.started_at + interval '15 minutes')
      OR (e.job_id = st.job_id AND e.occurred_at < st.started_at + interval '30 minutes'))
  ORDER BY e.occurred_at LIMIT 1) cls ON true
CROSS JOIN LATERAL (SELECT COALESCE(cls.job_id, sig.job_id, st.job_id) AS job_id) jb
LEFT JOIN LATERAL (
  SELECT COALESCE(cls.generation, sig.generation,
                  (SELECT max(e.generation) FROM events e
                   WHERE e.job_id = jb.job_id AND e.occurred_at <= st.started_at),
                  (SELECT min(e.generation) - 1 FROM events e      -- 그것도 없으면 복구로 생긴 첫 새 세대 바로 앞
                   WHERE e.type = 'job.resumed' AND e.job_id = jb.job_id AND e.occurred_at >= st.started_at
                     AND NOT (e.payload ? 'restart_reason'))) AS generation) fg ON true
LEFT JOIN LATERAL (
  SELECT COALESCE(max(c.step), 0) AS step FROM checkpoints c
  WHERE c.job_id = jb.job_id AND c.generation <= fg.generation) ap ON true
LEFT JOIN LATERAL (
  SELECT e.occurred_at FROM events e
  WHERE e.type = 'job.resumed' AND e.job_id = jb.job_id
    AND e.occurred_at >= cls.occurred_at
    AND NOT (e.payload ? 'restart_reason')                 -- 사용자 다시 시작은 장애 복구가 아님 (GPU-234)
  ORDER BY e.occurred_at LIMIT 1) rdy ON true
LEFT JOIN LATERAL (
  SELECT e.occurred_at FROM events e
  WHERE e.type = 'job.progress' AND e.job_id = jb.job_id
    AND e.occurred_at >= st.started_at
    AND e.generation > fg.generation
    AND e.payload->>'status' = 'RUNNING'
    AND (e.payload->>'step')::bigint > ap.step              -- 승인본 다음 step이 실제로 진행됨 (ADR-48)
    AND NOT EXISTS (SELECT 1 FROM events u                 -- 사용자 다시 시작으로 생긴 세대 제외 (GPU-234)
                    WHERE u.type = 'job.resumed' AND u.job_id = e.job_id AND u.generation = e.generation
                      AND u.payload ? 'restart_reason')
  ORDER BY e.occurred_at LIMIT 1) res ON true
CROSS JOIN LATERAL (                                       -- 주입 여부와 상관없이 같은 방법으로 낸 추정 (GPU-316)
  SELECT LEAST(sig.signal_ts, fault_start_evidence(jb.job_id, fg.generation, sig.signal_ts)) AS at) est;
