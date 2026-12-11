-- GPU-349: 복구 전후 노드 비교를 위한 job-watcher의 실제 배치 관측.
-- data_app으로 027 다음 적용. 이름 비교는 Node UID에 의한 동일 개체 확인이 아님.
CREATE OR REPLACE VIEW data.v_ui_job_placements AS
SELECT event_id, job_id, generation, occurred_at,
       payload->>'placement_cluster' AS cluster,
       payload->'active_nodes' AS nodes,
       payload->>'jobset_uid' AS jobset_uid,
       payload->>'recovery_id' AS recovery_id
FROM data.events
WHERE type='job.placement' AND source='job-watcher'
  AND job_id IS NOT NULL AND generation IS NOT NULL AND generation > 0
  AND payload->>'placement_generation'=generation::text
  AND payload->>'jobset_name'='job-' || job_id || '-g' || repeat('0',greatest(0,4-length(generation::text))) || generation::text
  AND payload->>'placement_cluster' IN ('eks-a','eks-b','eks-c','onprem')
  AND jsonb_typeof(payload->'active_nodes')='array'
  AND COALESCE(payload->>'jobset_uid','')<>'';
DO $$ BEGIN
 IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='backend_ro') THEN
  GRANT SELECT ON data.v_ui_job_placements TO backend_ro;
 END IF;
END $$;
