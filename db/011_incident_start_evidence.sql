-- 011_incident_start_evidence.sql — 주입 기록 없는 장애의 시작을 가장 이른 증거로 추정 (GPU-316, 2026-11-30)
-- 실행: data_app으로 (뷰 소유자), 010 다음.  psql -v ON_ERROR_STOP=1 -1 -d gpuf_data -f 011_incident_start_evidence.sql
-- 다시 실행해도 안전. 010의 칸은 그대로(이름 · 순서), 뒤에 est_start_at · start_estimate_err_s 두 칸을 더한다.
--
-- 010까지 주입 기록이 없는 장애(start_source = signal)의 시작은 분류기 payload ts였다. ts는 알람이 조건을 처음 본
-- 시각이라 장애보다 늦다 (지표 · 로그 수집 → 알람 평가를 거친 뒤). 그래서 운영 장애의 MTTD가 실제보다 짧게 나온다.
-- 같은 작업 · 세대의 실패 증거 가운데 ts보다 이른 것이 있으면 그 시각을 시작으로 본다 (start_source = evidence).
--   증거: job.failed (JobSet Failed 조건 시각, k8s) · job.init_failed · job.progress status FAILED / STOPPED
--   범위: ts 이전 10분 안, 그 세대의 마지막 RUNNING 진행 이후 (그 전 실패는 이 장애가 아님)
-- 주입 기록이 있는 장애도 같은 방법의 추정값(est_start_at)과 오차(start_estimate_err_s = 추정 − 주입)를 낸다
-- → 시험 때 추정이 실제 주입 시각과 몇 초 차이 나는지 확인 (운영 MTTD의 오차 범위 근거).

SET search_path = data;

-- 장애 신호 시각(p_signal) 이전의 가장 이른 실패 증거. 없으면 null
-- SECURITY DEFINER: 뷰만 읽을 수 있는 계정(grafana_ro)도 뷰를 조회할 수 있게 함수 소유자(data_app) 권한으로 events를 읽는다.
-- search_path 고정: 다른 스키마의 같은 이름 표로 바뀌지 않게.
CREATE OR REPLACE FUNCTION fault_start_evidence(p_job text, p_gen integer, p_signal timestamptz)
RETURNS timestamptz LANGUAGE sql STABLE SECURITY DEFINER SET search_path = data, pg_temp AS $$
  WITH g AS (                                               -- 신호에 세대가 없으면(Pod 라벨 못 찾음) 신호 직전 학습 중이던 세대
    SELECT COALESCE(p_gen, (SELECT x.generation FROM events x
                            WHERE x.job_id = p_job AND x.type = 'job.progress'
                              AND upper(COALESCE(x.payload->>'status', 'RUNNING')) = 'RUNNING'
                              AND x.occurred_at <= p_signal
                            ORDER BY x.occurred_at DESC LIMIT 1)) AS gen
  )
  SELECT min(e.occurred_at)
  FROM events e, g
  WHERE p_job IS NOT NULL AND p_signal IS NOT NULL
    AND e.job_id = p_job
    AND (g.gen IS NULL OR e.generation IS NULL OR e.generation = g.gen)
    AND e.occurred_at <= p_signal
    AND e.occurred_at >  p_signal - interval '10 minutes'
    AND (e.type IN ('job.failed', 'job.init_failed')
         OR (e.type = 'job.progress' AND upper(e.payload->>'status') IN ('FAILED', 'STOPPED')))
    AND e.occurred_at >= COALESCE((                         -- 그 세대가 마지막으로 정상 진행한 시각 이후만
          SELECT max(r.occurred_at) FROM events r
          WHERE r.job_id = p_job AND r.type = 'job.progress'
            AND upper(COALESCE(r.payload->>'status', 'RUNNING')) = 'RUNNING'
            AND (g.gen IS NULL OR r.generation IS NULL OR r.generation = g.gen)
            AND r.occurred_at <= p_signal), '-infinity')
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
                    WHERE j.node = n.node AND n.occurred_at >= j.started_at
                      AND n.occurred_at <  j.started_at + interval '15 minutes')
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
  WHERE e.type IN ('fault.detected','fault.held') AND e.node = st.node AND e.occurred_at >= st.started_at
    AND e.occurred_at <  st.started_at + interval '15 minutes'      -- 다른 장애의 나중 사건을 엮지 않음 (GPU-269)
  ORDER BY e.occurred_at LIMIT 1) sig ON true
LEFT JOIN LATERAL (
  SELECT e.occurred_at, e.job_id, e.generation FROM events e
  WHERE e.type IN ('fault.detected','fault.reclassified') AND e.node = st.node AND e.occurred_at >= st.started_at
    AND e.occurred_at <  st.started_at + interval '15 minutes'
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
