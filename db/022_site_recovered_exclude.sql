-- 022_site_recovered_exclude.sql — 사이트 정상화 사건을 장애에서 빼고 network 분류 반영 (GPU-381, 2026-12-08)
-- 실행: data_app으로 (뷰 소유자), 021 다음.  psql -v ON_ERROR_STOP=1 -1 -d gpuf_data -f 022_site_recovered_exclude.sql
-- 다시 실행해도 안전. 칸 이름 · 순서는 019(v_incidents) · 021(v_ui_incident_events) 그대로, 고르는 규칙만 바뀐다.
--
-- Monitoring v1.72.0 (GPU-220, docs/fault-event.md 2.2): gpu.fault 사이트 사건에 site_evidence가 붙는다.
--   VPN 단절: category network · suggested_action hold (지금까지 사이트 사건은 항상 category site)
--   정상화:   fault.detected인데 suggested_action none · site_evidence.state recovered · 원본은 site_evidence.recovers_event_id
-- 정상화 사건은 장애가 아니라 장애가 끝났다는 신호인데, dedup_key가 원본과 달라 v_incidents가 새 장애 행으로 잡았다
-- (예시 12 → 13: 같은 작업 · 세대, 8분 뒤라 120초 묶음 밖). 자연 장애 후보 · 주입 장애의 감지 · 분류 탐색에서 뺀다.
-- v_incident_phases는 v_incidents를 읽으므로 따로 바꾸지 않는다.
-- 장애 화면(v_ui_incident_events): network는 platform, 정상화 사건은 event_class recovery.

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
    AND (e.payload->>'suggested_action' = 'none'                      -- 사이트 정상화 사건 제외 (GPU-381)
         AND e.payload->'site_evidence'->>'state' = 'recovered') IS NOT TRUE
    AND (st.next_at IS NULL OR e.occurred_at < st.next_at)                         -- 다음 주입 전까지 (GPU-375)
    AND ((e.node = st.node     AND e.occurred_at < st.started_at + interval '15 minutes')   -- 다른 장애의 나중 사건 제외 (GPU-269)
      OR (e.job_id = st.job_id AND e.occurred_at < st.started_at + interval '30 minutes'))  -- 노드 없는 신호 · 늦은 감지 (GPU-321)
  ORDER BY e.occurred_at LIMIT 1) sig ON true
LEFT JOIN LATERAL (
  SELECT e.occurred_at, e.job_id, e.generation FROM events e
  WHERE e.type IN ('fault.detected','fault.reclassified') AND e.occurred_at >= st.started_at
    AND (e.payload->>'suggested_action' = 'none'                      -- 사이트 정상화 사건 제외 (GPU-381)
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
  SELECT LEAST(sig.signal_ts, fault_start_evidence(jb.job_id, fg.generation, sig.signal_ts)) AS at) est;

-- 장애 화면: 021과 같은 칸 · 정의. network는 platform, 사이트 정상화 사건은 recovery (GPU-381)
CREATE OR REPLACE VIEW v_ui_incident_events AS
SELECT e.event_id, e.type AS event_type, e.occurred_at, e.received_at,
       e.job_id, e.generation, e.cluster, e.node, e.source,
       CASE WHEN e.payload->>'suggested_action' = 'none' AND e.payload->'site_evidence'->>'state' = 'recovered'
              THEN 'recovery'                                                                  -- GPU-381
            WHEN e.type LIKE 'fault.%' OR e.type IN ('job.failed','job.init_failed')
           OR (e.type='job.progress' AND e.payload->>'status'='FAILED') THEN 'failure'
         WHEN e.type LIKE 'recovery.%' THEN 'recovery' ELSE 'lifecycle' END AS event_class,
       CASE
         WHEN e.topic='gpu.fault' AND e.type='fault.detected' AND e.payload->>'category'='app' AND e.payload->>'suggested_action'='refuse' AND NULLIF(e.job_id,'') IS NOT NULL AND e.generation>0 THEN 'user'
         WHEN e.type='fault.injected' THEN 'injected'
         WHEN e.payload->>'category' IN ('hw','hw_warn','driver','infra','site','network','straggler','node_hardware') THEN 'platform'
         ELSE 'unknown' END AS origin,
       COALESCE(e.payload->>'category','') AS category,
       e.topic, COALESCE(e.payload->>'suggested_action','') AS suggested_action,
       COALESCE(e.payload->>'recovery_id',e.payload->>'request_id',e.payload->>'requestId','') AS recovery_id,
       COALESCE(e.payload->>'recovery_phase',e.payload->>'phase',e.payload->>'stage',e.payload->>'state',e.payload->>'action',e.payload->>'suggested_action',e.type) AS phase,
       COALESCE(r.reason_code,e.payload->>'reason_code',e.payload->>'reason','') AS reason,
       left(COALESCE(r.message,NULLIF(e.payload->>'error',''), NULLIF(e.payload->>'message',''),
                     NULLIF(e.payload#>>'{raw,log_line}',''),NULLIF(e.payload->>'reason',''),e.type),2000) AS message,
       CASE WHEN e.type LIKE 'recovery.%' THEN COALESCE(e.payload->>'action','') ELSE '' END AS recovery_action,
       CASE WHEN e.type LIKE 'recovery.%' THEN COALESCE(e.payload->>'state','') ELSE '' END AS recovery_state,
       COALESCE(e.payload->>'source_event_id','') AS source_event_id,
       COALESCE(e.payload->>'fault_event_id','') AS fault_event_id,
       COALESCE(e.payload->>'dedup_key','') AS dedup_key
FROM events e LEFT JOIN training_refusals r ON r.event_id=e.event_id
WHERE (e.type LIKE 'fault.%' OR e.type LIKE 'recovery.%'
   OR e.type IN ('job.failed','job.init_failed','job.submitted','job.placed','job.admitted','job.started',
                'job.resumed','job.fenced','job.completed','job.stopped','job.cancelled','checkpoint.approved')
   OR (e.type='job.progress' AND e.payload->>'status'='FAILED'))
  AND e.type NOT IN ('recovery.state', 'recovery.evidence_recheck_requested', 'recovery.hold_recheck_result',
                     'recovery.evidence_recheck_result')                                         -- GPU-379
UNION ALL
SELECT 'manual:'||i.injection_id, 'fault.injected',i.injected_at,i.injected_at,i.job_id,NULL::integer,
       NULL::text,i.node,'manual','failure','injected',i.kind,'manual','','','injected',i.kind,left(COALESCE(i.note,i.kind),2000),''::text,''::text,''::text,''::text,''::text
FROM injections i;
