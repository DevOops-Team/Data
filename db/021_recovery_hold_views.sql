-- 021_recovery_hold_views.sql — HOLD 상태 · 재검토 요청 뷰 (GPU-379, 2026-12-08)
-- 실행: data_app으로 (뷰 · 표 소유자), 020 다음.  psql -v ON_ERROR_STOP=1 -1 -d gpuf_data -f 021_recovery_hold_views.sql
-- 다시 실행해도 안전.
--
-- 계약: Backend docs/hold-kafka-contract.md (GPU-365). Backend는 DynamoDB 대신 이 두 뷰를 backend_ro로 읽는다.
--   v_recovery_hold_state    (source_event_id, snapshot)          ← recovery.state (컨트롤러, recovery.action, 30초마다)
--   v_recovery_hold_requests (source_event_id, request_id, requested_at, request)
--                                                                 ← recovery.evidence_recheck_requested (Backend)
--                                                                   + recovery.hold_recheck_result (컨트롤러)
--                                                                   + recovery.evidence_recheck_result (분류기)
-- recovery.state는 30초 하트비트라 events에 쌓지 않고 수집기가 recovery_hold_state에 덮어쓴다 (collector store.py).
--   버전(stateVersion)이 큰 쪽이 이기고, 같은 버전은 observedAt만 새로 (스냅샷 내용은 그대로), 옛 버전은 무시.
-- 요청 · 결과는 양이 적어 events에 그대로 두고 뷰에서 묶는다. 결과가 요청보다 먼저 와도 events에 남아 있다가 묶인다.
--   묶는 범위: request_id · source_event_id · action · job_id · generation 같음 + 컨트롤러 결과는 state_version · hold_recorded_at도 같음.
--   늦게 온 accepted는 consumed · rejected · expired를 덮지 못한다.
-- 송이 확인 (12/8, Slack):
--   action은 계약에 있는 둘만 유효 요청: recheck_after_repair → handler controller (결과 recovery.hold_recheck_result),
--   recheck_fault → handler classifier (결과 recovery.evidence_recheck_result). 모르는 action은 뷰에 안 나온다.
--   분류기 결과는 분류기 계약 칸(request_id · source_event_id · action · 봉투 job_id · generation)으로만 묶는다. 추정 칸 없음.
--   status.outcome으로 「새 장애 사건이 나갔다(new_fault_event)」와 컨트롤러 진행 상태를 나눈다. 둘 다 복구 완료가 아니다.
--   DynamoDB 원본이 사라져도 행을 지우거나 완료로 바꾸지 않는다 (DELETE · CASCADE 없음). 같은 버전 observedAt은 앞으로만.
-- v_ui_incident_events(장애 화면)에서는 이 HOLD 제어 사건들을 뺀다 (계약: 일반 장애 목록에서 제외).

SET search_path = data;

CREATE TABLE IF NOT EXISTS recovery_hold_state (
  source_event_id text        PRIMARY KEY,
  state_version   bigint      NOT NULL CHECK (state_version > 0),
  observed_at     timestamptz NOT NULL,
  snapshot        jsonb       NOT NULL,                  -- recovery.state payload 그대로 (observedAt만 갱신)
  event_id        text        NOT NULL,                  -- 마지막으로 반영한 봉투
  updated_at      timestamptz NOT NULL DEFAULT now()
);
COMMENT ON TABLE recovery_hold_state IS
  'GPU-379: recovery.state 최신 1행 (source_event_id). 수집기가 덮어씀: 큰 stateVersion 우선, 같은 버전은 observedAt만';

CREATE OR REPLACE VIEW v_recovery_hold_state AS
SELECT source_event_id, snapshot FROM recovery_hold_state;
COMMENT ON VIEW v_recovery_hold_state IS 'GPU-379: HOLD 상태 투영 (Backend hold-kafka-contract.md)';

CREATE INDEX IF NOT EXISTS events_hold_request_idx ON events ((payload->>'request_id'))
  WHERE type IN ('recovery.evidence_recheck_requested', 'recovery.hold_recheck_result',
                 'recovery.evidence_recheck_result');

CREATE OR REPLACE VIEW v_recovery_hold_requests AS
WITH req AS (                                           -- 같은 요청이 다른 event_id로 다시 와도 처음 것 하나
  SELECT DISTINCT ON (q.payload->>'source_event_id', q.payload->>'request_id') q.*
  FROM events q
  WHERE q.type = 'recovery.evidence_recheck_requested'
    AND NULLIF(q.payload->>'source_event_id', '') IS NOT NULL AND NULLIF(q.payload->>'request_id', '') IS NOT NULL
    AND q.payload->>'action' IN ('recheck_after_repair', 'recheck_fault')          -- 계약에 있는 action만 (송이 12/8)
  ORDER BY q.payload->>'source_event_id', q.payload->>'request_id', q.occurred_at, q.event_id
)
SELECT q.payload->>'source_event_id'                                      AS source_event_id,
       q.payload->>'request_id'                                           AS request_id,
       CASE WHEN jsonb_typeof(q.payload->'requested_at') = 'number'          -- 형식이 틀린 한 건이 뷰 전체를 깨지 않게 캐스트 대신 확인
            THEN to_timestamp((q.payload->>'requested_at')::double precision) ELSE q.occurred_at END AS requested_at,
       jsonb_build_object(
         'sourceEventId',  q.payload->>'source_event_id',
         'jobId',          q.job_id,
         'cluster',        q.cluster,
         'actor',          q.payload->>'actor',
         'generation',     q.generation,
         'stateVersion',   q.payload->'state_version',                         -- JSON 값 그대로 (숫자)
         'holdRecordedAt', q.payload->'hold_recorded_at',
         'reasonCode',     q.payload->>'reason_code',
         'note',           q.payload->>'note',
         'expiresAt',      q.payload->'expires_at',
         'action',         q.payload->>'action',
         'handler',        CASE q.payload->>'action' WHEN 'recheck_after_repair' THEN 'controller' ELSE 'classifier' END,
         'status', jsonb_strip_nulls(jsonb_build_object(
            'requestId',  q.payload->>'request_id',
            'action',     q.payload->>'action',
            'handler',    CASE q.payload->>'action' WHEN 'recheck_after_repair' THEN 'controller' ELSE 'classifier' END,
            'state',      COALESCE(r.state, 'published'),
            'outcome',    r.outcome,                       -- new_fault_event · no_evidence · … / accepted · consumed · … (복구 완료 아님)
            'resultCode', r.result_code,
            'newEventId', r.new_event_id,
            'resultAt',   r.result_at,
            'retryable',  r.retryable)))                                  AS request
FROM req q
LEFT JOIN LATERAL (
  SELECT CASE WHEN e.type = 'recovery.evidence_recheck_result' THEN 'completed'
              ELSE e.payload->>'request_state' END                        AS state,
         e.payload->>'result_code'                                        AS result_code,
         CASE WHEN e.type = 'recovery.evidence_recheck_result'               -- 분류기: 새 gpu.fault를 냈다 ≠ 복구 완료
              THEN CASE e.payload->>'result_code' WHEN 'published' THEN 'new_fault_event' ELSE e.payload->>'result_code' END
              ELSE e.payload->>'request_state' END                        AS outcome,
         e.payload->>'new_event_id'                                       AS new_event_id,
         to_char(e.occurred_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"') AS result_at,
         CASE WHEN e.type = 'recovery.evidence_recheck_result'
              THEN e.payload->>'result_code' IN ('no_evidence', 'lookup_failed') END AS retryable
  FROM events e
  WHERE e.payload->>'request_id' = q.payload->>'request_id'
    AND e.payload->>'source_event_id' = q.payload->>'source_event_id'
    AND e.payload->>'action' = q.payload->>'action'
    AND e.job_id IS NOT DISTINCT FROM q.job_id
    AND e.generation IS NOT DISTINCT FROM q.generation
    AND (   (q.payload->>'action' = 'recheck_after_repair'                 -- 컨트롤러 결과만, 같은 HOLD 스냅샷
             AND e.type = 'recovery.hold_recheck_result'
             AND e.payload->>'state_version' IS NOT DISTINCT FROM q.payload->>'state_version'
             AND e.payload->>'hold_recorded_at' IS NOT DISTINCT FROM q.payload->>'hold_recorded_at')
         OR (q.payload->>'action' = 'recheck_fault'                        -- 분류기 결과만, 분류기 계약 칸으로만
             AND e.type = 'recovery.evidence_recheck_result'))
  ORDER BY (e.type = 'recovery.hold_recheck_result' AND e.payload->>'request_state' = 'accepted'),  -- 종료 상태 먼저
           e.occurred_at DESC, e.event_id DESC
  LIMIT 1) r ON true;
COMMENT ON VIEW v_recovery_hold_requests IS
  'GPU-379: HOLD 재검토 요청 + 최신 결과 (published → accepted → consumed/rejected/expired, 분류기는 completed)';

-- 장애 화면: 020과 같은 칸 · 정의, HOLD 제어 사건만 뺀다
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

DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'data_collector') THEN
    GRANT SELECT, INSERT, UPDATE ON recovery_hold_state TO data_collector;
  END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'backend_ro') THEN
    GRANT SELECT ON v_recovery_hold_state, v_recovery_hold_requests TO backend_ro;
  END IF;
END $$;
