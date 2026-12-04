-- GPU-352: UI용 장애/복구 사건 계약. 015 다음 data_app으로 실행. 재실행 가능.
SET search_path = data;
CREATE TABLE IF NOT EXISTS training_refusals (
 event_id text PRIMARY KEY REFERENCES events(event_id) ON DELETE CASCADE,
 job_id text NOT NULL,
 generation integer NOT NULL CHECK (generation > 0),
 occurred_at timestamptz NOT NULL,
 reason_code text NOT NULL DEFAULT '',
 message text NOT NULL,
 recovery_id text NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS training_refusals_job_idx ON training_refusals(job_id, generation, occurred_at);
INSERT INTO training_refusals(event_id,job_id,generation,occurred_at,reason_code,message,recovery_id)
 SELECT event_id,job_id,generation,occurred_at,
 COALESCE(payload->>'reason_code',payload->>'reason','app/refuse'),
 left(COALESCE(payload->>'message',payload#>>'{raw,log_line}',payload->>'reason','자동 복구가 거절되었습니다.'),2000),
 COALESCE(payload->>'recovery_id',payload->>'request_id','')
 FROM events WHERE topic='gpu.fault' AND type='fault.detected' AND payload->>'category'='app' AND payload->>'suggested_action'='refuse' AND NULLIF(job_id,'') IS NOT NULL AND generation>0
 ON CONFLICT(event_id) DO NOTHING;
DO $$ BEGIN
 IF EXISTS(SELECT 1 FROM pg_roles WHERE rolname='data_collector') THEN
  GRANT SELECT, INSERT ON training_refusals TO data_collector;
 END IF;
END $$;

CREATE OR REPLACE VIEW v_ui_incident_events AS
SELECT e.event_id, e.type AS event_type, e.occurred_at, e.received_at,
       e.job_id, e.generation, e.cluster, e.node, e.source,
       CASE WHEN e.type LIKE 'fault.%' OR e.type IN ('job.failed','job.init_failed')
           OR (e.type='job.progress' AND e.payload->>'status'='FAILED') THEN 'failure'
         WHEN e.type LIKE 'recovery.%' THEN 'recovery' ELSE 'lifecycle' END AS event_class,
       CASE
         WHEN e.topic='gpu.fault' AND e.type='fault.detected' AND e.payload->>'category'='app' AND e.payload->>'suggested_action'='refuse' AND NULLIF(e.job_id,'') IS NOT NULL AND e.generation>0 THEN 'user'
         WHEN e.type='fault.injected' THEN 'injected'
         WHEN e.payload->>'category' IN ('hw','hw_warn','driver','infra','site','straggler','node_hardware') THEN 'platform'
         ELSE 'unknown' END AS origin,
       COALESCE(e.payload->>'category','') AS category,
       e.topic, COALESCE(e.payload->>'suggested_action','') AS suggested_action,
       COALESCE(e.payload->>'recovery_id',e.payload->>'request_id',e.payload->>'requestId','') AS recovery_id,
       COALESCE(e.payload->>'recovery_phase',e.payload->>'phase',e.payload->>'stage',e.payload->>'state',e.payload->>'action',e.payload->>'suggested_action',e.type) AS phase,
       COALESCE(r.reason_code,e.payload->>'reason_code',e.payload->>'reason','') AS reason,
       left(COALESCE(r.message,NULLIF(e.payload->>'error',''), NULLIF(e.payload->>'message',''),
                     NULLIF(e.payload#>>'{raw,log_line}',''),NULLIF(e.payload->>'reason',''),e.type),2000) AS message
FROM events e LEFT JOIN training_refusals r ON r.event_id=e.event_id
WHERE e.type LIKE 'fault.%' OR e.type LIKE 'recovery.%'
   OR e.type IN ('job.failed','job.init_failed','job.submitted','job.placed','job.admitted','job.started',
                'job.resumed','job.fenced','job.completed','job.stopped','job.cancelled','checkpoint.approved')
   OR (e.type='job.progress' AND e.payload->>'status'='FAILED')
UNION ALL
SELECT 'manual:'||i.injection_id, 'fault.injected',i.injected_at,i.injected_at,i.job_id,NULL::integer,
       NULL::text,i.node,'manual','failure','injected',i.kind,'manual','','','injected',i.kind,left(COALESCE(i.note,i.kind),2000)
FROM injections i;
COMMENT ON VIEW v_ui_incident_events IS 'GPU-352: 표시용 사건, user/platform/injected/unknown 원인. gpu.fault/fault.detected/app/refuse만 user로 표시. 단순 app/Failed는 user로 추정하지 않음';
DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='backend_ro') THEN
    GRANT SELECT ON v_ui_incident_events TO backend_ro;
  END IF;
END $$;

-- 대부분의 RUNNING progress를 제외한 표시용 사건만 시각 순으로 찾는다.
CREATE INDEX IF NOT EXISTS events_ui_incident_time_idx ON events (occurred_at DESC,event_id DESC)
WHERE type LIKE 'fault.%' OR type LIKE 'recovery.%'
   OR type IN ('job.failed','job.init_failed','job.submitted','job.placed','job.admitted','job.started',
               'job.resumed','job.fenced','job.completed','job.stopped','job.cancelled','checkpoint.approved')
   OR (type='job.progress' AND payload->>'status'='FAILED');
