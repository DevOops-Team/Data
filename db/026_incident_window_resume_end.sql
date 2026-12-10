-- 026_incident_window_resume_end.sql — 주입 장애의 범위를 복구 완료(재개)에서 끝냄 (GPU-413, 2026-12-10)
-- 실행: data_app으로 (뷰 · 함수 소유자), 025 다음.  psql -v ON_ERROR_STOP=1 -1 -d gpuf_data -f 026_incident_window_resume_end.sql
-- 다시 실행해도 안전. v_incidents 칸 이름 · 순서 · 타입은 025 그대로. v_incident_phases는 v_incidents를 읽으므로 그대로.
--
-- 주입 뒤 같은 노드 15분 · 같은 작업 30분 안의 장애 신호는 그 주입에 묶이고 따로 세지 않는다(GPU-269 · 321).
-- 다음 주입이 있으면 거기서 끊지만(019 · 025), 없으면 주입 장애가 이미 복구된 뒤 온 다른 원인의 실제 장애까지 삼켰다.
-- (12/10 KAFKA-002: manual:91 재개 16:10:19 → 16:13:34 실제 스팟 회수 예고가 같은 노드 · 같은 작업이라 목록에서 빠짐)
--
-- 바뀌는 것: 자연 장애 신호가 주입에 묶이는 조건에 「그 주입 장애가 아직 복구 전」을 더한다.
--   재개(resumed_at)가 있고, 신호가 재개 뒤이고, 신호의 세대가 주입 장애 세대보다 새것이면 → 새 장애(signal)로 센다.
--   재개가 없거나(HOLD · 거절) 세대를 모르면(NULL) 지금처럼 묶는다. 주입 장애 자신의 지표(감지 · 분류 · 재개)는 그대로.
-- 주입 장애의 재개 시각이 필요해서, 장애 한 건의 지표 계산(025의 LATERAL들)을 함수 incident_metrics()로 옮겨
-- 주입 행에 먼저 돌리고 → 그 재개 시각으로 자연 장애를 거른 뒤 → 자연 장애 행에 다시 돌린다. 계산 내용은 025와 같다.

SET search_path = data;

-- 장애 한 건(시작 노드 · 시각 · 작업 · 다음 주입 상한)의 사건 시각. 025 v_incidents 본문의 LATERAL 그대로.
-- SECURITY DEFINER: 뷰만 읽을 수 있는 계정(grafana_ro · backend_ro)도 events를 함수 소유자(data_app) 권한으로 읽는다 (011과 같음).
CREATE OR REPLACE FUNCTION incident_metrics(p_node text, p_started timestamptz, p_job text, p_next timestamptz)
RETURNS TABLE (m_job_id text, m_generation integer, m_signal_ts timestamptz, m_first_signal_at timestamptz,
               m_classified_at timestamptz, m_resumed_at timestamptz, m_pods_ready_at timestamptz,
               m_est_start_at timestamptz)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = data, pg_temp AS $$
SELECT jb.job_id, fg.generation, sig.signal_ts, sig.occurred_at, cls.occurred_at, res.occurred_at, rdy.occurred_at, est.at
FROM (SELECT p_node AS node, p_started AS started_at, p_job AS job_id, p_next AS next_at) st
LEFT JOIN LATERAL (
  SELECT e.occurred_at, e.job_id, e.generation, (e.payload->>'ts')::timestamptz AS signal_ts FROM events e
  WHERE e.type IN ('fault.detected','fault.held') AND e.occurred_at >= st.started_at
    AND (e.payload->>'suggested_action' = 'none'                      -- 사이트 정상화 사건 제외 (GPU-381)
         AND e.payload->'site_evidence'->>'state' = 'recovered') IS NOT TRUE
    AND (st.next_at IS NULL OR e.occurred_at < st.next_at)                         -- 다음 주입 전까지 (GPU-375)
    AND ((e.node = st.node     AND e.occurred_at < st.started_at + interval '15 minutes')   -- 다른 장애의 나중 사건 제외 (GPU-269)
      OR (e.job_id = st.job_id AND e.occurred_at < st.started_at + interval '30 minutes'))  -- 노드 없는 신호 · 늦은 감지 (GPU-321)
  ORDER BY e.occurred_at LIMIT 1) sig ON true
LEFT JOIN LATERAL (
  SELECT e.occurred_at, e.job_id, e.generation FROM events e
  WHERE e.type IN ('fault.detected','fault.reclassified') AND e.occurred_at >= st.started_at
    AND (e.payload->>'suggested_action' = 'none'
         AND e.payload->'site_evidence'->>'state' = 'recovered') IS NOT TRUE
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
  SELECT LEAST(sig.signal_ts, fault_start_evidence(jb.job_id, fg.generation, sig.signal_ts)) AS at) est
$$;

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
    AND (e.payload->>'suggested_action' = 'none'                      -- 사이트 정상화 사건은 장애가 아님 (GPU-381)
         AND e.payload->'site_evidence'->>'state' = 'recovered') IS NOT TRUE   -- 칸이 없으면 NULL → 그대로 남김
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
inj AS (                                                  -- 주입 장애는 같은 작업의 다음 주입 직전까지 (GPU-375)
  SELECT j.*,
         (SELECT min(k.started_at) FROM injected k
          WHERE k.started_at > j.started_at
            AND (k.job_id = j.job_id                                          -- 작업 ID가 있으면 같은 작업
                 OR (j.job_id IS NULL AND k.node = j.node))) AS next_at        -- 없으면 같은 노드 (GPU-406)
  FROM injected j
),
inj_m AS (
  SELECT i.injection_id, i.node, i.started_at, i.job_id, i.start_source, i.next_at, m.*
  FROM inj i CROSS JOIN LATERAL incident_metrics(i.node, i.started_at, i.job_id, i.next_at) m
),
nat AS (
  SELECT n.event_id AS injection_id, n.node,
         LEAST(n.signal_at, ev.at) AS started_at,                          -- 증거가 더 이르면 증거 (GPU-316)
         n.job_id,
         CASE WHEN ev.at < n.signal_at THEN 'evidence' ELSE 'signal' END AS start_source,
         NULL::timestamptz AS next_at
  FROM natural_faults n
  CROSS JOIN LATERAL (SELECT fault_start_evidence(n.job_id, n.generation, n.signal_at) AS at) ev
  WHERE NOT EXISTS (SELECT 1 FROM inj_m j
                    WHERE n.occurred_at >= j.started_at
                      AND ((j.node = n.node     AND n.occurred_at < j.started_at + interval '15 minutes')
                        OR (j.job_id = n.job_id AND n.occurred_at < j.started_at + interval '30 minutes'))
                      -- 주입 장애가 복구된 뒤 새 세대에 온 신호는 다른 장애 (GPU-413)
                      AND (j.m_resumed_at IS NULL OR n.occurred_at < j.m_resumed_at
                           OR n.generation IS NULL OR j.m_generation IS NULL OR n.generation <= j.m_generation))
),
nat_m AS (
  SELECT n.injection_id, n.node, n.started_at, n.job_id, n.start_source, n.next_at, m.*
  FROM nat n CROSS JOIN LATERAL incident_metrics(n.node, n.started_at, n.job_id, NULL) m
),
st AS (
  SELECT * FROM inj_m
  UNION ALL
  SELECT * FROM nat_m
)
SELECT st.injection_id,
       st.node,
       st.started_at                                               AS injected_at,
       st.m_job_id                                                 AS job_id,
       st.m_signal_ts                                              AS raw_signal_at,
       st.m_first_signal_at                                        AS first_signal_at,
       st.m_classified_at                                          AS classified_at,
       st.m_resumed_at                                             AS resumed_at,
       EXTRACT(EPOCH FROM st.m_first_signal_at - st.started_at)    AS detect_s,
       EXTRACT(EPOCH FROM st.m_classified_at - st.started_at)      AS classify_s,
       EXTRACT(EPOCH FROM st.m_resumed_at - st.m_classified_at)    AS recover_s,
       EXTRACT(EPOCH FROM st.m_first_signal_at - st.m_signal_ts)   AS signal_lag_s,
       st.start_source,
       st.m_pods_ready_at                                          AS pods_ready_at,
       EXTRACT(EPOCH FROM st.m_pods_ready_at - st.m_classified_at) AS pods_ready_s,
       st.m_est_start_at                                           AS est_start_at,
       CASE WHEN st.start_source IN ('manual','event')             -- 추정 − 실제 주입 (음수 = 주입보다 이르게 추정)
            THEN EXTRACT(EPOCH FROM st.m_est_start_at - st.started_at) END AS start_estimate_err_s,
       st.next_at                                                  AS next_injected_at   -- 사건을 찾는 상한 (GPU-375)
FROM st;
