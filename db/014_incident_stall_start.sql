-- 014_incident_stall_start.sql — 조용히 멈춘 장애의 시작 = 마지막 정상 진행 시각 (GPU-340, 2026-12-02)
-- 실행: data_app으로 (함수 소유자), 013 다음.  psql -v ON_ERROR_STOP=1 -1 -d gpuf_data -f 014_incident_stall_start.sql
-- 다시 실행해도 안전. 뷰(v_incidents)는 그대로 두고 fault_start_evidence() 함수만 바꾼다 (011 정의의 대체).
--
-- 011은 장애 시작을 「신호보다 이른 실패 증거(job.failed · init_failed · 진행 FAILED/STOPPED)」로 추정했다. 시작하자마자
-- 죽는 장애(kill · OOM · 통신 거부)는 오차 0 ~ 5초였지만, 조용히 멈추는 장애는 틀렸다. 11/30 통신 DROP(b2011d47):
-- 주입 직후 학습이 멈췄는데 분산 학습이 10분 뒤 스스로 실패해서 job.failed가 그때 나왔고, 추정 오차가 608초였다.
-- 진행 사건(job.progress)은 30초마다 오므로 마지막 정상 진행 뒤 공백이 길면 그 시점부터 멈춘 것이다.
--   기준 = 실패 증거 시각(없으면 신호 시각)
--   마지막 정상 진행(그 세대의 마지막 RUNNING)과 기준 사이 공백이 90초를 넘고 신호 전 30분 안이면 → 마지막 정상 진행 시각
--   아니면 011과 같음 (실패 증거 시각, 없으면 null)
-- 30분 제한: 진행이 한참 전에 끝난 작업의 오래된 기록을 장애 시작으로 잡지 않게.

SET search_path = data;

CREATE OR REPLACE FUNCTION fault_start_evidence(p_job text, p_gen integer, p_signal timestamptz)
RETURNS timestamptz LANGUAGE sql STABLE SECURITY DEFINER SET search_path = data, pg_temp AS $$
  WITH g AS (                                               -- 신호에 세대가 없으면(Pod 라벨 못 찾음) 신호 직전 학습 중이던 세대
    SELECT COALESCE(p_gen, (SELECT x.generation FROM events x
                            WHERE x.job_id = p_job AND x.type = 'job.progress'
                              AND upper(COALESCE(x.payload->>'status', 'RUNNING')) = 'RUNNING'
                              AND x.occurred_at <= p_signal
                            ORDER BY x.occurred_at DESC LIMIT 1)) AS gen
  ),
  lr AS (                                                   -- 그 세대가 마지막으로 정상 진행한 시각
    SELECT max(r.occurred_at) AS at FROM events r, g
    WHERE p_job IS NOT NULL AND p_signal IS NOT NULL
      AND r.job_id = p_job AND r.type = 'job.progress'
      AND upper(COALESCE(r.payload->>'status', 'RUNNING')) = 'RUNNING'
      AND (g.gen IS NULL OR r.generation IS NULL OR r.generation = g.gen)
      AND r.occurred_at <= p_signal
  ),
  ev AS (                                                   -- 그 뒤의 가장 이른 실패 증거 (011과 같음)
    SELECT min(e.occurred_at) AS at FROM events e, g, lr
    WHERE p_job IS NOT NULL AND p_signal IS NOT NULL
      AND e.job_id = p_job
      AND (g.gen IS NULL OR e.generation IS NULL OR e.generation = g.gen)
      AND e.occurred_at <= p_signal
      AND e.occurred_at >  p_signal - interval '10 minutes'
      AND (e.type IN ('job.failed', 'job.init_failed')
           OR (e.type = 'job.progress' AND upper(e.payload->>'status') IN ('FAILED', 'STOPPED')))
      AND e.occurred_at >= COALESCE(lr.at, '-infinity')
  )
  SELECT CASE
           WHEN lr.at IS NOT NULL
            AND lr.at >  p_signal - interval '30 minutes'
            AND COALESCE(ev.at, p_signal) - lr.at > interval '90 seconds'
           THEN lr.at                                       -- 조용히 멈춤: 마지막 정상 진행이 시작
           ELSE ev.at
         END
  FROM lr, ev
$$;
