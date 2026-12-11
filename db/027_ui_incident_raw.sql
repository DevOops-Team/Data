-- GPU-349: 관리자 사건 이력의 원본 raw / init detail 조회.
-- 적용: data_app, 026 이후. Backend의 operator 전용 경로에서만 응답에 포함한다.
-- 기존 v_ui_incident_events와 events는 수정하지 않는다.
CREATE OR REPLACE VIEW data.v_ui_incident_raw AS
SELECT e.event_id, e.job_id, e.cluster,
       CASE WHEN jsonb_typeof(e.payload->'raw')='object' THEN e.payload->'raw' END AS raw,
       CASE WHEN e.type='job.init_failed' AND jsonb_typeof(e.payload->'detail')='object'
            THEN e.payload->'detail' END AS init_detail,
       CASE WHEN e.type='job.init_failed' THEN COALESCE(e.payload->>'reason','') ELSE '' END AS init_reason
FROM data.events e
WHERE e.type LIKE 'fault.%' OR e.type LIKE 'recovery.%' OR e.type='job.init_failed';
COMMENT ON VIEW data.v_ui_incident_raw IS
 'GPU-349: 관리자 사건 원본 raw 및 job.init_failed detail. API는 operator만 반환. 전체 payload·인증정보를 추가로 조합하지 않음';
DO $$ BEGIN
 IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='backend_ro') THEN
  GRANT SELECT ON data.v_ui_incident_raw TO backend_ro;
 END IF;
END $$;
