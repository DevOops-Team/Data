"""사이트 정상화 사건은 장애가 아니고, network는 platform (GPU-381, db/022).

Monitoring v1.72.0 (GPU-220) docs/fault-event.md 2.2 예시 12(VPN 단절 hold) · 13(정상화 none) 그대로.
"""
from __future__ import annotations

import json

from collector.main import Collector
from conftest import FakeConsumer, msg

DOWN = {  # schemas/examples/12-network-vpn-hold.json
    "schema_version": "1", "event_id": "7a1f0c9e2b4d4e6f8a0b1c2d3e4f5a6b", "ts": "2026-12-08T05:10:00Z",
    "cluster": "eks-a", "az": "unknown", "node": None, "gpu_uuid": None, "job_id": "3f9a1c2e", "generation": 2,
    "source": "site", "raw": {"xid": None, "exit_code": None, "metric": None, "value": None, "log_line": None},
    "correlated": [], "collector_healthy": False, "dedup_key": "eks-a/3f9a1c2e|site|1796706600",
    "category": "network", "confidence": 0.8, "suggested_action": "hold",
    "site_evidence": {"state": "down", "cause": "management_path", "observed_at": "2026-12-08T05:12:20Z",
                      "vpn_tunnels_up": 0, "vpn_tunnels_total": 2, "instances_running": 5, "instances_impaired": 0,
                      "aws_observed_at": "2026-12-08T05:12:10Z"},
}
RECOVERED = {  # schemas/examples/13-site-recovered-none.json
    "schema_version": "1", "event_id": "c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9", "ts": "2026-12-08T05:19:30Z",
    "cluster": "eks-a", "az": "unknown", "node": None, "gpu_uuid": None, "job_id": "3f9a1c2e", "generation": 2,
    "source": "site", "raw": {"xid": None, "exit_code": None, "metric": None, "value": None, "log_line": None},
    "correlated": [], "collector_healthy": True, "dedup_key": "eks-a/3f9a1c2e|site|1796707170",
    "category": "site", "confidence": 1.0, "suggested_action": "none",
    "site_evidence": {"state": "recovered", "observed_at": "2026-12-08T05:20:35Z", "vpn_tunnels_up": 2,
                      "vpn_tunnels_total": 2, "instances_running": 5, "instances_impaired": 0,
                      "aws_observed_at": "2026-12-08T05:20:25Z",
                      "recovers_event_id": "7a1f0c9e2b4d4e6f8a0b1c2d3e4f5a6b", "job_running": True},
}


def _collect(collector_conn, *payloads_at):
    msgs = [msg("fault.detected", topic="gpu.fault", event_id=p["event_id"], occurred_at=at,
                job_id=p["job_id"], generation=p["generation"], cluster=p["cluster"], payload=p)
            for p, at in payloads_at]
    col = Collector(FakeConsumer([msgs]), lambda: collector_conn, sleep=lambda _: None)
    col.run_once()
    return col


def _down_then_recovered(collector_conn):
    return _collect(collector_conn, (DOWN, "2026-12-08T05:12:20.000Z"), (RECOVERED, "2026-12-08T05:20:35.000Z"))


def test_site_evidence_events_are_stored(conn, collector_conn):
    _down_then_recovered(collector_conn)
    assert conn.execute("SELECT count(*) FROM data.event_rejects").fetchone() == (0,)
    rows = conn.execute("SELECT payload->>'category', payload->>'suggested_action', payload->'site_evidence'->>'state' "
                        "FROM data.events ORDER BY occurred_at").fetchall()
    assert rows == [("network", "hold", "down"), ("site", "none", "recovered")]


def test_recovered_event_is_not_a_new_incident(conn, collector_conn):
    """정상화 사건은 dedup_key가 다르고 8분 뒤라 120초 묶음 밖 → 예전엔 v_incidents 2행."""
    _down_then_recovered(collector_conn)
    rows = conn.execute("SELECT injection_id, start_source FROM data.v_incidents").fetchall()
    assert rows == [(DOWN["event_id"], "signal")]
    assert conn.execute("SELECT injection_id FROM data.v_incident_phases").fetchall() == [(DOWN["event_id"],)]


def test_ui_network_is_platform_and_recovered_is_recovery(conn, collector_conn):
    _down_then_recovered(collector_conn)
    rows = conn.execute("SELECT event_id, event_class, origin, category, suggested_action "
                        "FROM data.v_ui_incident_events ORDER BY occurred_at").fetchall()
    assert rows == [(DOWN["event_id"], "failure", "platform", "network", "hold"),
                    (RECOVERED["event_id"], "recovery", "platform", "site", "none")]


def test_plain_site_fault_unchanged(conn, collector_conn):
    """site_evidence 없는 예전 사이트 사건은 그대로 장애 · platform · failure."""
    old = {k: v for k, v in DOWN.items() if k != "site_evidence"}
    old.update(event_id="old-site", category="site", suggested_action="fence_evacuate", dedup_key="old")
    _collect(collector_conn, (old, "2026-12-08T05:12:20.000Z"))
    assert conn.execute("SELECT injection_id FROM data.v_incidents").fetchall() == [("old-site",)]
    assert conn.execute("SELECT event_class, origin FROM data.v_ui_incident_events").fetchall() == [("failure", "platform")]


def test_injected_site_fault_does_not_take_recovered_as_signal(conn, collector_conn):
    """주입 장애의 감지 · 분류 탐색에서도 정상화 사건은 빠진다 (주입 뒤 첫 신호가 정상화면 예전엔 그걸 감지로 잡음)."""
    from collector import injection
    injection.add(conn.cursor(), at=injection.parse_at("2026-12-08 14:19:00"), node="vpn", kind="other", job_id="3f9a1c2e")
    _collect(collector_conn, (RECOVERED, "2026-12-08T05:20:35.000Z"))
    rows = conn.execute("SELECT injection_id, first_signal_at, classified_at FROM data.v_incidents").fetchall()
    assert len(rows) == 1 and rows[0][0].startswith("manual:") and rows[0][1:] == (None, None)


def test_grafana_and_backend_still_read_views(pg_dsn, conn, collector_conn):
    import psycopg
    _down_then_recovered(collector_conn)
    with psycopg.connect(pg_dsn["grafana"]) as g:
        assert g.execute("SELECT count(*) FROM data.v_incidents").fetchone() == (1,)
    with psycopg.connect(pg_dsn["backend"]) as b:
        assert b.execute("SELECT count(*) FROM data.v_ui_incident_events").fetchone() == (2,)


def test_payload_json_roundtrip_kept_raw(conn, collector_conn):
    _down_then_recovered(collector_conn)
    p = conn.execute("SELECT payload FROM data.events WHERE event_id = %s", (RECOVERED["event_id"],)).fetchone()[0]
    assert json.loads(json.dumps(p))["site_evidence"]["recovers_event_id"] == DOWN["event_id"]
