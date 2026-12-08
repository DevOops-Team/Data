-- 019_incident_next_injection_bound.sql — v_incidents: 주입 장애의 사건은 같은 작업의 다음 주입 전까지만 (GPU-375, 2026-12-07)
-- 실행: data_app으로 (뷰 소유자), 018 다음.  psql -v ON_ERROR_STOP=1 -1 -d gpuf_data -f 019_incident_next_injection_bound.sql
-- 다시 실행해도 안전. v_incidents 칸은 018 그대로 두고 맨 끝에 next_injected_at 하나를 더한다 (CREATE OR REPLACE는 끝에만 더할 수 있음).
--
-- 주입 장애(manual · event)는 주입 시각 뒤 같은 작업의 첫 분류 · Pod 준비 · 재개를 찾는데, "다음 주입 전까지"라는 상한이 없어
-- 같은 작업에 주입이 여러 번이면 앞 주입이 뒤 주입의 사건을 가져갔다. 12/3 279792c7 (세대 1):
--   manual:32 (17:02:03) HOLD로 끝나 재개가 없는데 manual:34의 재개를 가져와 MTTR 2,961초
--   manual:33 (17:21:16) 분류기 발행이 없는데 manual:34의 분류를 가져와 MTTD 1,534초
--   manual:34 (17:42:33) MTTD 257 · MTTR 531 (정상)
-- 주입 장애마다 같은 작업의 다음 주입 시각(next_injected_at, 없으면 상한 없음) 직전까지만 사건을 찾는다. 범위 안에 없으면 비어 있다.
-- 감지 · 분류 · 세대 추정 · Pod 준비 · 재개, v_incident_phases의 제출 · 옛 세대 끝 · 배치 · 입장 모두 같은 상한.
-- 다른 작업의 주입(클러스터 장애 동시 주입 등)은 서로 막지 않는다. 자연 장애(signal · evidence)는 상한 없이 018 그대로.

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
),
bounded AS (                                              -- 주입 장애는 같은 작업의 다음 주입 직전까지 (GPU-375)
  SELECT s.*,
         CASE WHEN s.start_source IN ('manual','event') THEN
           (SELECT min(j.started_at) FROM injected j
            WHERE j.job_id = s.job_id AND j.started_at > s.started_at) END AS next_at   -- 없으면 상한 없음
  FROM starts s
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
            THEN EXTRACT(EPOCH FROM est.at - st.started_at) END AS start_estimate_err_s,
       st.next_at                                            AS next_injected_at   -- 사건을 찾는 상한 (GPU-375)
FROM bounded st
LEFT JOIN LATERAL (
  SELECT e.occurred_at, e.job_id, e.generation, (e.payload->>'ts')::timestamptz AS signal_ts FROM events e
  WHERE e.type IN ('fault.detected','fault.held') AND e.occurred_at >= st.started_at
    AND (st.next_at IS NULL OR e.occurred_at < st.next_at)                         -- 다음 주입 전까지 (GPU-375)
    AND ((e.node = st.node     AND e.occurred_at < st.started_at + interval '15 minutes')   -- 다른 장애의 나중 사건 제외 (GPU-269)
      OR (e.job_id = st.job_id AND e.occurred_at < st.started_at + interval '30 minutes'))  -- 노드 없는 신호 · 늦은 감지 (GPU-321)
  ORDER BY e.occurred_at LIMIT 1) sig ON true
LEFT JOIN LATERAL (
  SELECT e.occurred_at, e.job_id, e.generation FROM events e
  WHERE e.type IN ('fault.detected','fault.reclassified') AND e.occurred_at >= st.started_at
    AND (st.next_at IS NULL OR e.occurred_at < st.next_at)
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
                     AND (st.next_at IS NULL OR e.occurred_at < st.next_at)
                     AND NOT (e.payload ? 'restart_reason'))) AS generation) fg ON true
LEFT JOIN LATERAL (
  SELECT COALESCE(max(c.step), 0) AS step FROM checkpoints c
  WHERE c.job_id = jb.job_id AND c.generation <= fg.generation) ap ON true
LEFT JOIN LATERAL (
  SELECT e.occurred_at FROM events e
  WHERE e.type = 'job.resumed' AND e.job_id = jb.job_id
    AND e.occurred_at >= cls.occurred_at
    AND (st.next_at IS NULL OR e.occurred_at < st.next_at)
    AND NOT (e.payload ? 'restart_reason')                 -- 사용자 다시 시작은 장애 복구가 아님 (GPU-234)
  ORDER BY e.occurred_at LIMIT 1) rdy ON true
LEFT JOIN LATERAL (
  SELECT e.occurred_at FROM events e
  WHERE e.type = 'job.progress' AND e.job_id = jb.job_id
    AND e.occurred_at >= st.started_at
    AND (st.next_at IS NULL OR e.occurred_at < st.next_at)
    AND e.generation > fg.generation
    AND e.payload->>'status' = 'RUNNING'
    AND (e.payload->>'step')::bigint > ap.step              -- 승인본 다음 step이 실제로 진행됨 (ADR-48)
    AND NOT EXISTS (SELECT 1 FROM events u                 -- 사용자 다시 시작으로 생긴 세대 제외 (GPU-234)
                    WHERE u.type = 'job.resumed' AND u.job_id = e.job_id AND u.generation = e.generation
                      AND u.payload ? 'restart_reason')
  ORDER BY e.occurred_at LIMIT 1) res ON true
CROSS JOIN LATERAL (                                       -- 주입 여부와 상관없이 같은 방법으로 낸 추정 (GPU-316)
  SELECT LEAST(sig.signal_ts, fault_start_evidence(jb.job_id, fg.generation, sig.signal_ts)) AS at) est;

-- 구간 뷰도 같은 상한 (GPU-375). 칸은 015 그대로
CREATE OR REPLACE VIEW v_incident_phases AS
SELECT v.injection_id, v.job_id, v.node, v.start_source, v.injected_at,
       v.first_signal_at, v.classified_at,
       f.at AS fenced_at, s.at AS submitted_at, p.at AS placed_at, a.at AS admitted_at,
       v.pods_ready_at, v.resumed_at,
       v.detect_s, v.classify_s,
       EXTRACT(EPOCH FROM f.at - v.classified_at)       AS fence_s,
       EXTRACT(EPOCH FROM s.at - COALESCE(f.at, v.classified_at)) AS submit_s,
       EXTRACT(EPOCH FROM p.at - s.at)                  AS place_s,
       EXTRACT(EPOCH FROM a.at - p.at)                  AS admit_s,
       EXTRACT(EPOCH FROM v.pods_ready_at - a.at)       AS pods_s,
       EXTRACT(EPOCH FROM v.resumed_at - v.pods_ready_at) AS step_s,
       v.classify_s + v.recover_s                       AS mttr_s
FROM v_incidents v
LEFT JOIN LATERAL (
  SELECT e.occurred_at AS at, e.generation FROM events e
  WHERE e.type = 'job.submitted' AND e.job_id = v.job_id AND e.occurred_at >= v.classified_at
    AND (v.next_injected_at IS NULL OR e.occurred_at < v.next_injected_at)   -- 다음 주입 전까지 (GPU-375)
    AND NOT (e.payload ? 'restart_reason')
  ORDER BY e.occurred_at LIMIT 1) s ON true
LEFT JOIN LATERAL (
  SELECT max(e.occurred_at) AS at FROM events e
  WHERE e.type = 'job.fenced' AND e.job_id = v.job_id
    AND e.occurred_at >= v.classified_at AND e.occurred_at <= s.at
    AND (v.next_injected_at IS NULL OR e.occurred_at < v.next_injected_at)) f ON true
LEFT JOIN LATERAL (
  SELECT min(e.occurred_at) AS at FROM events e
  WHERE e.type = 'job.placed' AND e.job_id = v.job_id AND e.generation = s.generation
    AND e.occurred_at >= s.at
    AND (v.next_injected_at IS NULL OR e.occurred_at < v.next_injected_at)) p ON true
LEFT JOIN LATERAL (
  SELECT min(e.occurred_at) AS at FROM events e
  WHERE e.type = 'job.admitted' AND e.job_id = v.job_id AND e.generation = s.generation
    AND e.occurred_at >= s.at
    AND (v.next_injected_at IS NULL OR e.occurred_at < v.next_injected_at)) a ON true;

COMMENT ON VIEW v_incident_phases IS '장애 1건의 복구 구간별 시각 · 간격 (v_incidents 기반, 구간을 더하면 mttr_s, 다음 주입 전까지) — GPU-267 · GPU-375';
