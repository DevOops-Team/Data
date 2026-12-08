"""HOLD 상태 · 재검토 요청 (GPU-379, db/021, Backend docs/hold-kafka-contract.md)."""
import psycopg
import pytest

from conftest import msg
from test_collector import one, run

SRC, REQ, JOB = "fault-abc", "0b6c1f7e-2a4d-4c1e-9a3b-5d6e7f8a9b0c", "J1"


def state(version, observed, *, event_id=None, src=SRC, **extra):
    payload = {"sourceEventId": src, "jobId": JOB, "cluster": "eks-a", "generation": 2, "state": "HOLD",
               "stage": "HOLD", "reasonCode": "config_mismatch", "holdRecordedAt": 1796700000,
               "availableActions": ["recheck_after_repair"], "stateVersion": version, "observedAt": observed, **extra}
    return msg("recovery.state", topic="recovery.action", event_id=event_id or f"{src}:control:{version}:{observed}",
               occurred_at=observed, job_id=JOB, generation=2, cluster="eks-a", source="recovery-controller",
               payload=payload)


def request(*, req=REQ, gen=2, state_version=3, event_id=None, at="2026-12-08T06:00:00Z", action="recheck_after_repair"):
    return msg("recovery.evidence_recheck_requested", topic="recovery.evidence.request",
               event_id=event_id or f"hold-recheck-{SRC}-{req}", occurred_at=at, job_id=JOB, generation=gen,
               cluster="eks-a", source="backend",
               payload={"request_id": req, "source_event_id": SRC, "recovery_id": "r1", "action": action,
                        "state_version": state_version, "hold_recorded_at": 1796700000, "reason_code": "config_mismatch",
                        "actor": "admin", "note": "disk replaced", "requested_at": 1796709600,
                        "expires_at": 1796710500, "signature": "ab" * 32})


def controller_result(req_state, *, req=REQ, gen=2, state_version=3, at="2026-12-08T06:00:05Z"):
    return msg("recovery.hold_recheck_result", topic="recovery.evidence.result",
               event_id=f"hold-recheck-controller/{req}/{req_state}", occurred_at=at, job_id=JOB, generation=gen,
               cluster="eks-a", source="recovery-controller",
               payload={"request_id": req, "source_event_id": SRC, "action": "recheck_after_repair",
                        "request_state": req_state, "result_code": {"accepted": "recheck_recorded",
                        "consumed": "recheck_consumed"}.get(req_state, "hold_changed"),
                        "state_version": state_version, "hold_recorded_at": 1796700000,
                        "reason_code": "config_mismatch"})


def status(conn, req=REQ):
    row = one(conn, "SELECT request FROM data.v_recovery_hold_requests WHERE request_id = %s", req)
    return row[0]["status"] if row else None


# ---------- recovery.state ----------
def test_state_goes_to_table_not_events_and_newer_version_wins(conn, collector_conn):
    run(collector_conn, [state(2, "2026-12-08T06:00:00Z", state="HOLD")])
    run(collector_conn, [state(3, "2026-12-08T06:00:30Z", state="RECOVERING")])
    assert one(conn, "SELECT count(*) FROM data.events")[0] == 0
    snap = one(conn, "SELECT snapshot FROM data.v_recovery_hold_state WHERE source_event_id = %s", SRC)[0]
    assert (snap["stateVersion"], snap["state"]) == (3, "RECOVERING")


def test_same_version_refreshes_observed_at_only(conn, collector_conn):
    run(collector_conn, [state(3, "2026-12-08T06:00:00Z", note_field="first")])
    run(collector_conn, [state(3, "2026-12-08T06:00:30Z", note_field="changed")])
    snap = one(conn, "SELECT snapshot FROM data.v_recovery_hold_state")[0]
    assert snap["observedAt"] == "2026-12-08T06:00:30Z"
    assert snap["note_field"] == "first"                              # 같은 버전은 내용을 바꾸지 않음


def test_older_version_and_replay_are_ignored(conn, collector_conn):
    run(collector_conn, [state(5, "2026-12-08T06:01:00Z", state="RECOVERING")])
    col, _ = run(collector_conn, [state(4, "2026-12-08T06:02:00Z", state="HOLD"),       # 늦게 온 옛 버전
                                  state(5, "2026-12-08T06:00:30Z", state="HOLD")])      # 같은 버전, 더 옛 시각
    snap = one(conn, "SELECT snapshot FROM data.v_recovery_hold_state")[0]
    assert (snap["stateVersion"], snap["state"], snap["observedAt"]) == (5, "RECOVERING", "2026-12-08T06:01:00Z")
    assert col.stats["hold_state_unchanged"] == 2


def test_bad_state_goes_to_rejects(conn, collector_conn):
    bad = [state(0, "2026-12-08T06:00:00Z"), state(True, "2026-12-08T06:00:00Z"),
           state(1, "2026-12-08T06:00:00"), state(1, "2026-12-08T06:00:00Z", src="")]
    col, _ = run(collector_conn, bad)
    assert col.stats["rejected"] == 4
    assert one(conn, "SELECT count(*) FROM data.recovery_hold_state")[0] == 0


# ---------- requests · results ----------
def test_request_resend_is_one_row_and_starts_published(conn, collector_conn):
    run(collector_conn, [request(), request()])
    rows = conn.execute("SELECT source_event_id, request_id, requested_at, request FROM data.v_recovery_hold_requests").fetchall()
    assert len(rows) == 1
    src, req, at, body = rows[0]
    assert (src, req, int(at.timestamp())) == (SRC, REQ, 1796709600)
    assert (body["jobId"], body["generation"], body["stateVersion"], body["expiresAt"]) == (JOB, 2, 3, 1796710500)
    assert (body["action"], body["handler"]) == ("recheck_after_repair", "controller")
    assert body["status"] == {"requestId": REQ, "action": "recheck_after_repair", "handler": "controller",
                              "state": "published"}


def test_result_before_request_is_linked_later(conn, collector_conn):
    run(collector_conn, [controller_result("accepted")])
    assert status(conn) is None
    run(collector_conn, [request()])
    assert status(conn)["state"] == "accepted" and status(conn)["resultCode"] == "recheck_recorded"


def test_late_accepted_does_not_override_consumed(conn, collector_conn):
    run(collector_conn, [request(), controller_result("consumed", at="2026-12-08T06:01:00Z")])
    run(collector_conn, [controller_result("accepted", at="2026-12-08T06:02:00Z")])     # 늦게 도착 (시각도 더 늦음)
    assert status(conn)["state"] == "consumed"


def test_result_of_other_generation_or_hold_version_is_not_linked(conn, collector_conn):
    run(collector_conn, [request(), controller_result("rejected", gen=3), controller_result("expired", state_version=4)])
    assert status(conn)["state"] == "published"


def test_classifier_result_is_completed_with_retryable(conn, collector_conn):
    req = "1a2b3c4d-0000-4000-8000-000000000001"
    result = msg("recovery.evidence_recheck_result", topic="recovery.evidence.result",
                 event_id=f"hold-recheck-result/{SRC}/{req}", occurred_at="2026-12-08T06:03:00Z", job_id=JOB,
                 generation=2, cluster="eks-a", source="classifier",
                 payload={"request_id": req, "source_event_id": SRC, "action": "recheck_fault", "result_code": "no_evidence"})
    run(collector_conn, [request(req=req, action="recheck_fault"), result])
    s = status(conn, req)
    assert (s["state"], s["resultCode"], s["retryable"], s["resultAt"]) == ("completed", "no_evidence", True,
                                                                            "2026-12-08T06:03:00.000Z")
    assert (s["handler"], s["outcome"]) == ("classifier", "no_evidence")


# ---------- 송이 확인 (12/8): action · handler · 분류기 연결 · outcome ----------
def classifier_result(req, code, *, gen=2, new_event_id=None, action="recheck_fault", at="2026-12-08T06:03:00Z"):
    payload = {"request_id": req, "source_event_id": SRC, "action": action, "result_code": code}
    if new_event_id:
        payload["new_event_id"] = new_event_id
    return msg("recovery.evidence_recheck_result", topic="recovery.evidence.result",
               event_id=f"hold-recheck-result/{SRC}/{req}/{gen}/{action}", occurred_at=at, job_id=JOB, generation=gen,
               cluster="eks-a", source="classifier", payload=payload)


def test_unknown_action_is_not_a_request(conn, collector_conn):
    run(collector_conn, [request(req="r-unknown", action="release_fencing"), request(req="r-empty", action="")])
    assert one(conn, "SELECT count(*) FROM data.v_recovery_hold_requests")[0] == 0


def test_handler_follows_action(conn, collector_conn):
    run(collector_conn, [request(req="r-ctl"), request(req="r-cls", action="recheck_fault")])
    rows = dict(conn.execute("SELECT request_id, request->>'handler' FROM data.v_recovery_hold_requests").fetchall())
    assert rows == {"r-ctl": "controller", "r-cls": "classifier"}


def test_classifier_result_links_only_by_contract_fields(conn, collector_conn):
    req = "1a2b3c4d-0000-4000-8000-000000000002"
    run(collector_conn, [request(req=req, action="recheck_fault"),
                         classifier_result(req, "no_evidence", gen=3),                       # 다른 세대
                         classifier_result(req, "no_evidence", action="recheck_after_repair"),  # 다른 action
                         controller_result("accepted", req=req)])                            # 다른 처리 주체 결과
    assert status(conn, req)["state"] == "published"


def test_controller_request_ignores_classifier_result(conn, collector_conn):
    run(collector_conn, [request(), classifier_result(REQ, "no_evidence", action="recheck_after_repair")])
    assert status(conn)["state"] == "published"


def test_outcome_new_fault_event_is_not_recovery(conn, collector_conn):
    req = "1a2b3c4d-0000-4000-8000-000000000003"
    run(collector_conn, [request(req=req, action="recheck_fault"),
                         classifier_result(req, "published", new_event_id="fault-new-1"),
                         request(), controller_result("consumed")])
    cls, ctl = status(conn, req), status(conn)
    assert (cls["state"], cls["outcome"], cls["newEventId"], cls["retryable"]) == ("completed", "new_fault_event",
                                                                                 "fault-new-1", False)
    assert (ctl["state"], ctl["outcome"]) == ("consumed", "consumed")              # consumed = 워크플로 소비, 복구 완료 아님
    assert "recovered" not in {cls["outcome"], ctl["outcome"]}


def test_hold_state_rows_are_never_deleted_by_collector(conn, collector_conn):
    run(collector_conn, [state(2, "2026-12-08T06:00:00Z")])
    run(collector_conn, [request(), controller_result("expired")])            # 원본이 사라져 만료돼도
    assert one(conn, "SELECT count(*) FROM data.recovery_hold_state")[0] == 1


# ---------- 권한 · 장애 화면 ----------
def test_backend_reads_both_views_only(pg_dsn, conn, collector_conn):
    run(collector_conn, [state(1, "2026-12-08T06:00:00Z"), request()])
    with psycopg.connect(pg_dsn["backend"], autocommit=True) as reader:
        assert len(reader.execute("SELECT * FROM data.v_recovery_hold_state").fetchall()) == 1
        assert len(reader.execute("SELECT * FROM data.v_recovery_hold_requests").fetchall()) == 1
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            reader.execute("SELECT * FROM data.recovery_hold_state")


def test_hold_control_events_are_not_in_incident_screen(conn, collector_conn):
    run(collector_conn, [request(), controller_result("accepted"),
                         msg("recovery.decided", topic="recovery.action", job_id=JOB, generation=2,
                             payload={"action": "RETRY_GROUP"})])
    rows = conn.execute("SELECT event_type FROM data.v_ui_incident_events").fetchall()
    assert rows == [("recovery.decided",)]
