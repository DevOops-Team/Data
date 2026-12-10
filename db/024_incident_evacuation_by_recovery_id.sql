-- 024_incident_evacuation_by_recovery_id.sql — 대피 판단을 job.fenced 하나에 기대지 않기 (GPU-386, 2026-12-10)
-- 실행: data_app으로 (뷰 소유자), 023 다음.  psql -v ON_ERROR_STOP=1 -1 -d gpuf_data -f 024_incident_evacuation_by_recovery_id.sql
-- 다시 실행해도 안전. v_incident_phases의 기존 칸 이름 · 순서 · 값은 그대로(019 정의), 끝에 칸 3개만 붙인다. v_incidents는 그대로.
--
-- 12/8 7866b5bd: 같은 잡이 스팟 예고로 두 번 대피했는데
--   세대 1: 컨트롤러가 JobSet을 먼저 지움 → job-watcher가 job.fenced
--   세대 2: EKS 관리형 노드그룹이 예고 즉시 노드를 비워 Pod가 먼저 죽음 → JobSet Failed → job.failed (fenced 안 나감)
-- job-watcher는 세대마다 끝 사건을 먼저 확인된 하나만 내므로, 노드그룹 비우기(예고 후 약 60~70초)와
-- 우리 감지(28~35초) + 삭제(약 26초)가 겹치면 매번 갈린다. job.failed는 늦추지 않는다 (12/9 결정).
-- 대신 컨트롤러가 다음 세대 제출에 남기는 recovery_id = 원인 장애 사건(fault.detected) event_id로 대피를 판단한다.
-- 컨트롤러는 job.failed를 진행 중인 스팟 복구에 묶어(job_failed_event_id) 복구를 두 번 하지 않는다 → 장애 1건 그대로.
--
-- 붙는 칸 (v_incident_phases 끝):
--   evacuated        대피로 끝났나: 분류 ~ 다음 제출 사이 job.fenced가 있거나,
--                    다음 제출의 recovery_id가 이 잡의 spot · node 장애 사건(같은 세대 또는 세대 없음)을 가리킴
--   evac_end_at      옛 세대가 끝난 시각: job.fenced, 없고 recovery_id로 대피면 옛 세대의 job.failed
--   evac_end_source  'job.fenced' | 'job.failed' | NULL
-- fenced_at · fence_s · submit_s는 지금처럼 job.fenced만 쓴다 (구간 합 = MTTR 유지). 대피 끝은 새 칸으로 본다.
-- 한계: 재조정 권고만으로 노드가 비워지면 스팟 사건이 없어 recovery_id로도 대피로 안 잡힌다.

SET search_path = data;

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
       v.classify_s + v.recover_s                       AS mttr_s,
       (f.at IS NOT NULL OR rf.hit)                     AS evacuated,          -- GPU-386
       COALESCE(f.at, CASE WHEN rf.hit THEN fl.at END)  AS evac_end_at,
       CASE WHEN f.at IS NOT NULL THEN 'job.fenced'
            WHEN rf.hit AND fl.at IS NOT NULL THEN 'job.failed' END AS evac_end_source
FROM v_incidents v
LEFT JOIN LATERAL (
  SELECT e.occurred_at AS at, e.generation, e.payload->>'recovery_id' AS recovery_id FROM events e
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
    AND (v.next_injected_at IS NULL OR e.occurred_at < v.next_injected_at)) a ON true
CROSS JOIN LATERAL (                                       -- 다음 제출이 이 잡의 spot · node 장애 때문인가 (GPU-386)
  SELECT EXISTS (SELECT 1 FROM events e
                 WHERE e.event_id = s.recovery_id AND e.type = 'fault.detected'
                   AND e.job_id = v.job_id AND e.payload->>'source' IN ('spot','node')
                   AND (e.generation IS NULL OR e.generation = s.generation - 1)) AS hit) rf
LEFT JOIN LATERAL (                                        -- 옛 세대의 실패 (장애 시작 ~ 다음 제출)
  SELECT min(e.occurred_at) AS at FROM events e
  WHERE e.type = 'job.failed' AND e.job_id = v.job_id AND e.generation = s.generation - 1
    AND e.occurred_at >= v.injected_at AND e.occurred_at <= s.at) fl ON true;

COMMENT ON VIEW v_incident_phases IS '장애 1건의 복구 구간별 시각 · 간격 (v_incidents 기반, 구간을 더하면 mttr_s, 다음 주입 전까지) — GPU-267 · GPU-375. evacuated · evac_end_* — GPU-386';

DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'grafana_ro') THEN
    GRANT SELECT ON v_incident_phases TO grafana_ro;
  END IF;
END $$;
