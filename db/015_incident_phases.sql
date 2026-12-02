-- 015_incident_phases.sql — 장애 복구 구간별 시간 뷰 v_incident_phases (GPU-267, 2026-12-02)
-- 실행: data_app으로 (뷰 소유자), 014 다음.  psql -v ON_ERROR_STOP=1 -1 -d gpuf_data -f 015_incident_phases.sql
-- 다시 실행해도 안전. v_incidents는 건드리지 않고, 그 위에 구간별 시각 · 간격만 더한다.
--
-- 11/24 한송이와 합의: 복구는 「기존 Pod 그룹 다시 만들기」를 유지하고(ADR-47), 다시 만드는 비용을 구간별로 따로 잰다.
-- v_incidents의 MTTR(= classify_s + recover_s)을 아래 구간으로 쪼개 어디가 느린지 본다. 구간을 모두 더하면 MTTR.
--
--   장애 시작 ─ detect_s ─▶ 감지(fault.detected 등) ─ classify_s ─▶ 분류 확정
--   분류 확정 ─ fence_s ──▶ 옛 세대 끝 확인(job.fenced)      복구 판단 · 옛 실행 정리 (컨트롤러 · relocator, 사건이 있을 때만)
--   옛 세대 끝 ─ submit_s ▶ 새 세대 제출(job.submitted)       새 JobSet 만들기 (fenced가 없으면 분류 확정부터)
--   제출 ─ place_s ───────▶ 배치(job.placed)                 디스패처가 워커를 고름
--   배치 ─ admit_s ───────▶ 입장(job.admitted)               Kueue 입장
--   입장 ─ pods_s ────────▶ Pod 전부 Ready(job.resumed)      이미지 · ckpt-init(승인본 받기) 포함 (ckpt-init 끝은 사건이 없음)
--   Ready ─ step_s ───────▶ 새 세대 첫 진행 step(v_incidents.resumed_at, ADR-48)
-- 기준은 새 세대 제출: 분류 확정 이후 같은 작업의 첫 job.submitted(사용자 다시 시작 제외)를 잡고, 옛 세대 끝(job.fenced)은
-- 분류 확정 ~ 제출 사이에서 마지막 것을 쓴다. 배치 · 입장은 그 제출 세대의 job.placed · job.admitted.
-- job.fenced가 없는 복구(11/30 ~ 12/1 운영 24건 중 14건)는 fenced_at · fence_s가 비고, submit_s는 분류 확정부터 잰다
-- (옛 실행 정리 시간이 submit_s에 들어감). 사건이 없는 구간은 비어 있고, 그 구간 앞뒤 간격도 비어 있다.
-- 사용자 다시 시작(job.submitted · job.resumed의 restart_reason)은 v_incidents와 같이 제외한다.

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
       v.classify_s + v.recover_s                       AS mttr_s
FROM v_incidents v
LEFT JOIN LATERAL (
  SELECT e.occurred_at AS at, e.generation FROM events e
  WHERE e.type = 'job.submitted' AND e.job_id = v.job_id AND e.occurred_at >= v.classified_at
    AND NOT (e.payload ? 'restart_reason')
  ORDER BY e.occurred_at LIMIT 1) s ON true
LEFT JOIN LATERAL (
  SELECT max(e.occurred_at) AS at FROM events e
  WHERE e.type = 'job.fenced' AND e.job_id = v.job_id
    AND e.occurred_at >= v.classified_at AND e.occurred_at <= s.at) f ON true
LEFT JOIN LATERAL (
  SELECT min(e.occurred_at) AS at FROM events e
  WHERE e.type = 'job.placed' AND e.job_id = v.job_id AND e.generation = s.generation
    AND e.occurred_at >= s.at) p ON true
LEFT JOIN LATERAL (
  SELECT min(e.occurred_at) AS at FROM events e
  WHERE e.type = 'job.admitted' AND e.job_id = v.job_id AND e.generation = s.generation
    AND e.occurred_at >= s.at) a ON true;

COMMENT ON VIEW v_incident_phases IS '장애 1건의 복구 구간별 시각 · 간격 (v_incidents 기반, 구간을 더하면 mttr_s) — GPU-267';

-- 대시보드(grafana_ro)는 읽기 (계정이 있을 때만, 003 · 007 · 008과 같은 방식)
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'grafana_ro') THEN
    GRANT SELECT ON v_incident_phases TO grafana_ro;
  END IF;
END $$;
