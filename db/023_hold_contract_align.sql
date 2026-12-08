-- 023_hold_contract_align.sql — HOLD 재검토 요청 뷰를 계약 · 송이 확인에 맞춤 (GPU-379, 2026-12-08)
-- 실행: data_app으로 (뷰 소유자), 022 다음.  psql -v ON_ERROR_STOP=1 -1 -d gpuf_data -f 023_hold_contract_align.sql
-- 다시 실행해도 안전. v_recovery_hold_requests의 칸(source_event_id, request_id, requested_at, request)은 021과 같고
-- request JSON 안의 내용만 바뀐다 → CREATE OR REPLACE.
--
-- 송이 확인 (12/8, Slack) · Backend docs/hold-kafka-contract.md · Monitoring classifier/recheck.py:
--   action은 계약에 있는 둘만 유효 요청: recheck_after_repair → handler controller (결과 recovery.hold_recheck_result),
--   recheck_fault → handler classifier (결과 recovery.evidence_recheck_result). 모르는 action은 뷰에 안 나온다.
--   결과는 action까지 같아야 묶고, 요청 handler에 맞는 결과 종류만 묶는다.
--   분류기 결과는 분류기 계약 칸(request_id · source_event_id · action · 봉투 job_id · generation)으로만 묶는다. 추정 칸 없음.
--   status.outcome으로 「분류기가 새 장애 사건을 냈다(new_fault_event)」와 컨트롤러 진행 상태(request_state)를 나눈다.
--   둘 다 복구 완료가 아니다.
-- 021에서 이미 지키는 것 (바꾸지 않음): 같은 버전 observedAt은 앞으로만 (수집기 upsert), 원본이 사라져도 행 삭제 · 완료 처리 없음.

SET search_path = data;

CREATE OR REPLACE VIEW v_recovery_hold_requests AS
WITH req AS (                                           -- 같은 요청이 다른 event_id로 다시 와도 처음 것 하나
  SELECT DISTINCT ON (q.payload->>'source_event_id', q.payload->>'request_id') q.*
  FROM events q
  WHERE q.type = 'recovery.evidence_recheck_requested'
    AND NULLIF(q.payload->>'source_event_id', '') IS NOT NULL AND NULLIF(q.payload->>'request_id', '') IS NOT NULL
    AND q.payload->>'action' IN ('recheck_after_repair', 'recheck_fault')          -- 계약에 있는 action만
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
  'GPU-379: HOLD 재검토 요청 + 최신 결과. 계약 action만, action/handler 표시, status.outcome (023: 송이 확인 12/8)';

DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'backend_ro') THEN
    GRANT SELECT ON v_recovery_hold_requests TO backend_ro;
  END IF;
END $$;
