"""GPU-368: 학습 화면 타임라인 (db/017_job_timeline.sql + 수집기 파생)."""
from __future__ import annotations

import psycopg
import pytest

from conftest import ROOT, msg
from test_collector import run


def rows(conn, job="J"):
    return conn.execute(
        "SELECT generation, kind, cluster, from_step, message FROM data.v_job_timeline "
        "WHERE job_id = %s ORDER BY occurred_at, kind", (job,)).fetchall()


def ckpt(gen, step, at):
    return msg("checkpoint.approved", job_id="J", generation=gen, occurred_at=at,
               payload={"step": step, "format": "dcp", "world_size": 1, "manifest_key": f"m/{gen}/{step}",
                        "file_count": 1, "size_bytes": 1, "config_sha256": "c"})


def test_shows_start_user_stop_restart_resume_and_completion(conn, collector_conn):
    run(collector_conn, [
        msg("job.submitted", job_id="J", generation=1, occurred_at="2026-12-04T05:41:55Z", payload={"queue": "q"}),
        msg("job.placed", job_id="J", generation=1, occurred_at="2026-12-04T05:42:07Z", payload={"cluster": "eks-a"}),
        msg("job.started", job_id="J", generation=1, occurred_at="2026-12-04T05:42:30Z", cluster="eks-a"),
        ckpt(1, 100, "2026-12-04T06:00:00Z"),
        ckpt(1, 200, "2026-12-04T07:00:00Z"),
        msg("job.cancelled", job_id="J", generation=1, occurred_at="2026-12-04T08:52:31Z", payload={"reason": "user"}),
        msg("job.submitted", job_id="J", generation=2, occurred_at="2026-12-07T01:58:09Z",
            payload={"restart_reason": "user", "restart_requested_at": "2026-12-07T01:58:08Z"}),
        msg("job.resumed", job_id="J", generation=2, occurred_at="2026-12-07T02:00:42Z",
            payload={"cluster": "eks-b", "restart_reason": "user"}),
        msg("job.progress", job_id="J", generation=2, occurred_at="2026-12-07T02:01:00Z", payload={"step": 201}),
        msg("job.completed", job_id="J", generation=2, occurred_at="2026-12-07T05:00:00Z"),
    ])
    assert rows(conn) == [
        (1, "started", "eks-a", None, ""),
        (1, "user_stopped", None, None, ""),
        (2, "restart_requested", None, None, ""),
        (2, "resumed", "eks-b", 200, ""),
        (2, "completed", None, None, ""),
    ]


def test_hides_recovery_resubmission_manual_delete_and_internal_steps(conn, collector_conn):
    run(collector_conn, [
        msg("job.started", job_id="J", generation=1, occurred_at="2026-12-04T00:00:00Z"),
        msg("job.fenced", job_id="J", generation=1, occurred_at="2026-12-04T01:00:00Z", payload={"request_id": "r"}),
        msg("job.failed", job_id="J", generation=1, occurred_at="2026-12-04T01:00:01Z"),
        msg("job.submitted", job_id="J", generation=2, occurred_at="2026-12-04T01:00:10Z", payload={"recovery_id": "r"}),
        msg("job.admitted", job_id="J", generation=2, occurred_at="2026-12-04T01:00:20Z"),
        msg("job.evicted", job_id="J", generation=2, occurred_at="2026-12-04T01:00:30Z"),
        msg("job.stopped", job_id="J", generation=2, occurred_at="2026-12-04T02:00:00Z"),
        msg("job.cancelled", job_id="J", generation=2, occurred_at="2026-12-04T02:00:00Z", payload={"reason": "other"}),
    ])
    assert [r[1] for r in rows(conn)] == ["started"]


def test_failure_is_the_existing_user_refusal(conn, collector_conn):
    run(collector_conn, [
        msg("job.started", job_id="J", generation=1, occurred_at="2026-12-04T00:00:00Z"),
        msg("fault.detected", topic="gpu.fault", job_id="J", generation=1, occurred_at="2026-12-04T00:10:00Z",
            payload={"category": "app", "suggested_action": "refuse", "raw": {"log_line": "CUDA out of memory"}}),
        msg("fault.detected", topic="gpu.fault", job_id="J", generation=1, occurred_at="2026-12-04T00:11:00Z",
            payload={"category": "infra", "suggested_action": "isolate_migrate"}),
    ])
    assert rows(conn) == [(1, "started", None, None, ""), (1, "failed", None, None, "CUDA out of memory")]


def test_duplicate_events_are_stored_once(conn, collector_conn):
    m = msg("job.started", job_id="J", generation=1, occurred_at="2026-12-04T00:00:00Z")
    run(collector_conn, [m], [m])
    assert len(rows(conn)) == 1


def test_migration_backfills_existing_events_and_reruns_safely(pg_dsn, conn):
    for i, (type_, gen, payload) in enumerate([
        ("job.started", 1, {}), ("job.cancelled", 1, {"reason": "user"}),
        ("job.submitted", 2, {"restart_reason": "user"}), ("job.resumed", 2, {}), ("job.placed", 2, {}),
    ]):
        conn.execute(
            "INSERT INTO data.events (event_id, schema_version, type, topic, occurred_at, job_id, generation, payload, "
            "kafka_partition, kafka_offset) VALUES (%s,1,%s,'job.lifecycle',%s,'J',%s,%s,0,%s)",
            (f"old-{i}", type_, f"2026-12-0{i + 1}T00:00:00Z", gen, psycopg.types.json.Jsonb(payload), i))
    sql = (ROOT / "db" / "017_job_timeline.sql").read_text()
    conn.execute(sql)
    conn.execute(sql)
    assert [r[1] for r in rows(conn)] == ["started", "user_stopped", "restart_requested", "resumed"]


def test_backend_reads_only_the_view(pg_dsn, conn):
    with psycopg.connect(pg_dsn["backend"], autocommit=True) as reader:
        reader.execute("SELECT * FROM data.v_job_timeline").fetchall()
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            reader.execute("SELECT * FROM data.job_timeline")


def test_function_works_without_the_data_search_path(pg_dsn, conn):
    """Backend 등 search_path가 data가 아닌 계정에서도 함수가 표를 찾는다."""
    conn.execute("INSERT INTO data.events (event_id, schema_version, type, topic, occurred_at, job_id, generation, "
                 "payload, kafka_partition, kafka_offset) VALUES ('sp-1',1,'job.started','job.lifecycle',now(),'J',1,'{}',0,1)")
    with psycopg.connect(pg_dsn["owner"], autocommit=True) as c:
        c.execute("SET search_path = public")
        assert c.execute("SELECT data.job_timeline_add('sp-1')").fetchone() == (True,)
