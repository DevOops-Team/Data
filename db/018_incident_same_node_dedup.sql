-- 018_incident_same_node_dedup.sql — v_incidents: 스팟 예고 뒤 같은 노드의 소실 신호를 한 장애로 (GPU-370, 2026-12-07)
-- 실행: data_app으로 (뷰 소유자), 017 다음.  psql -v ON_ERROR_STOP=1 -1 -d gpuf_data -f 018_incident_same_node_dedup.sql
-- 다시 실행해도 안전. 칸은 013과 같다 (이름 · 순서 그대로), 자연 장애 행을 고르는 규칙만 바뀐다.
--
-- 013(GPU-339)은 같은 작업 · 같은 세대에서 120초 안에 이어진 신호만 한 장애로 묶었다. 스팟 회수는 예고 신호(source spot)
-- 뒤 노드가 사라진 신호(source node)가 2분 넘게 늦게 올 수 있어 두 장애로 갈렸다 (12/7 59526640: 11:42:49 spot →
-- 11:45:19 node, 150초). 앞 신호가 스팟 예고이고 같은 노드에서 5분 안에 이어진 신호면 같은 장애로 묶는다.
-- 그 밖의 같은 세대 신호는 013 그대로 120초 — 복구가 막혀 같은 세대에 장애가 다시 난 경우는 별개로 남긴다.
-- 세대가 다르면 별개 장애. 주입 장애(manual · event)는 그대로.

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
natural_raw AS (
  SELECT DISTINCT ON (COALESCE(e.payload->>'dedup_key', e.event_id))
         e.event_id, e.node, COALESCE((e.payload->>'ts')::timestamptz, e.occurred_at) AS signal_at, e.job_id,
         e.generation, e.occurred_at, e.payload->>'source' AS source
  FROM events e
  WHERE e.type IN ('fault.detected','fault.held')
  ORDER BY COALESCE(e.payload->>'dedup_key', e.event_id), e.occurred_at
),
natural_faults AS (                                       -- 같은 작업 · 같은 세대의 120초 안 신호는 한 장애 (GPU-339)
  SELECT n.* FROM natural_raw n
  WHERE n.job_id IS NULL OR NOT EXISTS (
    SELECT 1 FROM natural_raw p
    WHERE p.job_id = n.job_id AND p.generation IS NOT DISTINCT FROM n.generation AND p.event_id <> n.event_id
      AND (p.occurred_at < n.occurred_at OR (p.occurred_at = n.occurred_at AND p.event_id < n.event_id))
      AND (n.occurred_at - p.occurred_at < interval '120 seconds'
           OR (p.source = 'spot' AND p.node = n.node                 -- 스팟 예고 뒤 같은 노드 소실은 같은 장애 (GPU-370)
               AND n.occurred_at - p.occurred_at < interval '5 minutes')))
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
