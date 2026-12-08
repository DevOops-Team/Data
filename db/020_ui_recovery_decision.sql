-- GPU-374: data_app으로 019 이후 적용 (원래 018, 번호 겹침으로 020). 재실행 가능. 원본 events 권한 추가 없음.
-- 기존 열 순서·정의를 유지하고 마지막에 표시용 action/state만 추가한다.
SET search_path = data;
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
                     NULLIF(e.payload#>>'{raw,log_line}',''),NULLIF(e.payload->>'reason',''),e.type),2000) AS message,
       CASE WHEN e.type LIKE 'recovery.%' THEN COALESCE(e.payload->>'action','') ELSE '' END AS recovery_action,
       CASE WHEN e.type LIKE 'recovery.%' THEN COALESCE(e.payload->>'state','') ELSE '' END AS recovery_state,
       COALESCE(e.payload->>'source_event_id','') AS source_event_id,
       COALESCE(e.payload->>'fault_event_id','') AS fault_event_id,
       COALESCE(e.payload->>'dedup_key','') AS dedup_key
FROM events e LEFT JOIN training_refusals r ON r.event_id=e.event_id
WHERE e.type LIKE 'fault.%' OR e.type LIKE 'recovery.%'
   OR e.type IN ('job.failed','job.init_failed','job.submitted','job.placed','job.admitted','job.started',
                'job.resumed','job.fenced','job.completed','job.stopped','job.cancelled','checkpoint.approved')
   OR (e.type='job.progress' AND e.payload->>'status'='FAILED')
UNION ALL
SELECT 'manual:'||i.injection_id, 'fault.injected',i.injected_at,i.injected_at,i.job_id,NULL::integer,
       NULL::text,i.node,'manual','failure','injected',i.kind,'manual','','','injected',i.kind,left(COALESCE(i.note,i.kind),2000),''::text,''::text,''::text,''::text,''::text
FROM injections i;
