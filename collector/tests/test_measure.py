"""측정 (GPU-187): 사건 · 세대 · 체크포인트로 MTTD · MTTR · ETTR · 날아간 step 계산 → data.results."""
from __future__ import annotations

import json
from datetime import datetime

import pytest

from collector import measure

_n = {"off": 0}


def event(conn, type_, at, *, job=None, gen=None, node=None, payload=None, eid=None):
    _n["off"] += 1
    conn.execute(
        "INSERT INTO data.events (event_id, schema_version, type, topic, occurred_at, node, job_id, generation, payload, "
        "kafka_partition, kafka_offset) VALUES (%s,1,%s,'t',%s,%s,%s,%s,%s,0,%s)",
        (eid or f"e{_n['off']}", type_, at, node, job, gen, json.dumps(payload or {}), _n["off"]))


def run_row(conn, job, gen, submitted, started, ended, reason):
    conn.execute(
        "INSERT INTO data.job_runs (job_id, generation, jobset_name, gpus, strategy, submitted_at, started_at, ended_at, "
        "end_reason) VALUES (%s,%s,%s,2,'fsdp',%s,%s,%s,%s)",
        (job, gen, f"job-{job}-g{gen:04d}", submitted, started, ended, reason))


def ckpt(conn, job, gen, step, approved):
    conn.execute(
        "INSERT INTO data.checkpoints (job_id, generation, step, format, world_size, manifest_key, file_count, size_bytes, "
        "config_sha256, saved_at, approved_at) VALUES (%s,%s,%s,'fsdp-dcp',2,'k',4,1,'c',%s,%s)",
        (job, gen, step, approved, approved))


T = "2026-11-17T10:{}+09:00".format


@pytest.fixture
def scenario(conn):
    """작업 J: 세대 1에서 step 400 승인 뒤 장애, step 500까지 진행했다가 펜싱 → 세대 2가 400에서 재개해 완료."""
    run_row(conn, "J", 1, T("00:00"), T("01:00"), T("20:00"), "fenced")
    run_row(conn, "J", 2, T("20:30"), T("23:00"), T("40:00"), "completed")
    ckpt(conn, "J", 1, 400, T("15:00"))
    for step, at in ((200, "08:00"), (400, "15:00"), (500, "18:30")):
        event(conn, "job.progress", T(at), job="J", gen=1, payload={"step": step, "step_seconds": 1.2})
    event(conn, "fault.injected", T("19:00"), job="J", node="n1")
    event(conn, "fault.detected", T("19:30"), job="J", node="n1", payload={"ts": T("19:10")})
    event(conn, "job.resumed", T("23:00"), job="J", gen=2)
    event(conn, "job.progress", T("23:00"), job="J", gen=2, payload={"status": "RUNNING", "step": 401, "step_seconds": 1.2})  # 새 세대 첫 step (GPU-283)
    return conn


def test_one_failover_gives_adr15_numbers(scenario):
    r = measure.compute_job(scenario.cursor(), "J")
    assert (r.generations, r.incidents) == (2, 1)
    assert (r.detect_s, r.classify_s, r.recover_s) == (30.0, 30.0, 210.0)   # 주입 → 감지 · 분류, 분류 → 재개
    assert r.lost_steps == 100                                              # 500까지 갔다가 400에서 재개
    assert r.wait_s == 60.0
    assert r.downtime_s == 240.0                                            # 장애 시작(10:19) → 세대 2 시작(10:23)
    assert r.recompute_s == pytest.approx(120.0)                            # 100 step × 1.2초
    assert r.ettr == pytest.approx((2340 - 240 - 120) / 2340, abs=1e-4)     # 할당 10:01 → 10:40


def test_run_writes_results_and_is_repeatable(scenario):
    out1 = measure.run(scenario, "exp-1", jobs=["J"], create_exp="시험")
    out2 = measure.run(scenario, "exp-1", jobs=["J"])                        # 다시 돌려도 같은 값으로 덮어씀
    assert out1["summary"] == out2["summary"]
    assert out1["summary"]["mttd_s"] == 30.0 and out1["summary"]["mttr_s"] == 240.0
    rows = scenario.execute("SELECT job_id, lost_steps, incidents, ettr, calc_version FROM data.results").fetchall()
    assert len(rows) == 1 and rows[0][:3] == ("J", 100, 1) and float(rows[0][3]) == pytest.approx(0.8462, abs=1e-4)


def test_jobs_by_exp_id_or_time_range(scenario):
    run_row(scenario, "K", 1, T("50:00"), T("51:00"), T("55:00"), "completed")
    scenario.execute("INSERT INTO data.experiments (exp_id, name, scenario, policy, spare_enabled) VALUES ('e2','x','s','ours',true)")
    scenario.execute("UPDATE data.job_runs SET exp_id = 'e2' WHERE job_id = 'K'")
    cur = scenario.cursor()
    assert measure.select_jobs(cur, "e2", None, None, None) == ["K"]
    assert measure.select_jobs(cur, "x", None, T("00:00"), T("30:00")) == ["J"]


def test_step_seconds_estimated_from_progress_when_not_reported(conn):
    """저장 간격을 고정한 잡은 진행 보고에 step_seconds가 없다 → 이어진 보고의 시각 차 ÷ step 차 중앙값 (GPU-371)."""
    run_row(conn, "F", 1, T("00:00"), T("01:00"), T("20:00"), "fenced")
    run_row(conn, "F", 2, T("20:30"), T("23:00"), T("40:00"), "completed")
    ckpt(conn, "F", 1, 400, T("15:00"))
    for step, at in ((200, "08:00"), (300, "10:00"), (400, "12:00"), (500, "14:00")):   # 100 step / 120초 = 1.2초
        event(conn, "job.progress", T(at), job="F", gen=1, payload={"status": "RUNNING", "step": step})
    event(conn, "fault.injected", T("19:00"), job="F", node="n1")
    event(conn, "fault.detected", T("19:30"), job="F", node="n1", payload={"ts": T("19:10")})
    event(conn, "job.resumed", T("23:00"), job="F", gen=2)
    event(conn, "job.progress", T("23:00"), job="F", gen=2, payload={"status": "RUNNING", "step": 401})
    r = measure.compute_job(conn.cursor(), "F")
    assert r.lost_steps == 100
    assert r.recompute_s == pytest.approx(120.0)
    assert r.ettr == pytest.approx((2340 - 240 - 120) / 2340, abs=1e-4)


def test_downtime_ends_at_first_progress_after_resume_not_pod_ready(conn):
    """Pod Ready(10:23) 뒤 승인본 받기 · 불러오기로 첫 step이 10:23:40 → 정지는 10:19 → 10:23:40 = 280초 (GPU-404)."""
    run_row(conn, "P", 1, T("00:00"), T("01:00"), T("20:00"), "fenced")
    run_row(conn, "P", 2, T("20:30"), T("23:00"), T("40:00"), "completed")
    ckpt(conn, "P", 1, 400, T("15:00"))
    for step, at in ((400, "15:00"), (500, "18:30")):
        event(conn, "job.progress", T(at), job="P", gen=1, payload={"step": step, "step_seconds": 1.2})
    event(conn, "fault.injected", T("19:00"), job="P", node="n1")
    event(conn, "fault.detected", T("19:30"), job="P", node="n1", payload={"ts": T("19:10")})
    event(conn, "job.resumed", T("23:00"), job="P", gen=2)                                   # Pod 전부 Ready
    event(conn, "job.progress", T("23:20"), job="P", gen=2, payload={"status": "RUNNING", "step": 400})   # 승인 step 그대로 = 아직
    event(conn, "job.progress", T("23:40"), job="P", gen=2, payload={"status": "RUNNING", "step": 401})
    r = measure.compute_job(conn.cursor(), "P")
    assert r.downtime_s == 280.0
    assert r.ettr == pytest.approx((2340 - 280 - 120) / 2340, abs=1e-4)


def test_downtime_falls_back_to_resumed_then_start(conn):
    """진행 보고가 없으면 job.resumed, 그것도 없으면 새 세대 시작(지금까지 방식)."""
    run_row(conn, "B", 1, T("00:00"), T("01:00"), T("20:00"), "fenced")
    run_row(conn, "B", 2, T("20:30"), T("22:00"), T("40:00"), "completed")
    ckpt(conn, "B", 1, 400, T("15:00"))
    event(conn, "job.progress", T("18:30"), job="B", gen=1, payload={"step": 500, "step_seconds": 1.2})
    event(conn, "fault.injected", T("19:00"), job="B", node="n1")
    event(conn, "fault.detected", T("19:30"), job="B", node="n1", payload={"ts": T("19:10")})
    assert measure.compute_job(conn.cursor(), "B").downtime_s == 180.0                     # 시작 10:22까지
    event(conn, "job.resumed", T("23:00"), job="B", gen=2)
    assert measure.compute_job(conn.cursor(), "B").downtime_s == 240.0                     # job.resumed 10:23까지


def test_reported_step_seconds_wins_over_estimate(scenario):
    assert measure.compute_job(scenario.cursor(), "J").recompute_s == pytest.approx(120.0)   # 보고값 1.2초 그대로


def test_no_failure_job_has_full_ettr_and_no_incidents(conn):
    run_row(conn, "Q", 1, T("00:00"), T("00:30"), T("10:30"), "completed")
    r = measure.compute_job(conn.cursor(), "Q")
    assert (r.incidents, r.lost_steps, r.ettr, r.wait_s) == (0, 0, 1.0, 30.0)


def test_unknown_experiment_needs_create_flag_and_dry_run_writes_nothing(scenario):
    with pytest.raises(SystemExit):
        measure.run(scenario, "nope", jobs=["J"])
    out = measure.run(scenario, "new", jobs=["J"], create_exp="x", dry_run=True)
    assert out["summary"]["incidents"] == 1
    assert scenario.execute("SELECT count(*) FROM data.results").fetchone()[0] == 0
    assert scenario.execute("SELECT count(*) FROM data.experiments WHERE exp_id = 'new'").fetchone()[0] == 0


def test_exp_id_from_submit_without_experiment_started(scenario):
    """투입기 없이 exp_id만 붙여 제출 (submit_job.py --exp-id): 실험 행이 없어 job_runs.exp_id는 비어 있다.
    measure --create-exp가 실험 행을 만들고 세대 1 · 2 줄을 모두 연결해 --jobs 없이 찾는다."""
    event(scenario, "job.submitted", T("00:00"), job="J", gen=1, payload={"exp_id": "e2e-x"})
    cur = scenario.cursor()
    assert measure.select_jobs(cur, "e2e-x", None, None, None) == ["J"]          # 연결 전에도 제출 사건으로 찾음
    out = measure.run(scenario, "e2e-x", create_exp="11/17 E2E")
    assert out["linked_job_runs"] == 2 and [j["job_id"] for j in out["jobs"]] == ["J"]
    assert scenario.execute("SELECT DISTINCT exp_id FROM data.job_runs WHERE job_id = 'J'").fetchall() == [("e2e-x",)]
    assert measure.run(scenario, "e2e-x")["linked_job_runs"] == 0                 # 다시 돌려도 그대로


# ---- 장애 시작: 수동 주입 기록 · 분류기 payload.ts (GPU-239, db/007) ----

def _scenario_without_injection_event(conn):
    """scenario와 같지만 fault.injected 사건이 없다 (ADR-33: 주입은 CLI 수동, 사건 없음)."""
    run_row(conn, "J", 1, T("00:00"), T("01:00"), T("20:00"), "fenced")
    run_row(conn, "J", 2, T("20:30"), T("23:00"), T("40:00"), "completed")
    ckpt(conn, "J", 1, 400, T("15:00"))
    for step, at in ((200, "08:00"), (400, "15:00"), (500, "18:30")):
        event(conn, "job.progress", T(at), job="J", gen=1, payload={"step": step, "step_seconds": 1.2})
    event(conn, "fault.detected", T("19:30"), job="J", node="n1", payload={"ts": T("19:10"), "dedup_key": "d1"})
    event(conn, "job.resumed", T("23:00"), job="J", gen=2)
    event(conn, "job.progress", T("23:00"), job="J", gen=2, payload={"status": "RUNNING", "step": 401, "step_seconds": 1.2})  # 새 세대 첫 step (GPU-283)


def test_manual_injection_record_gives_same_numbers(conn):
    _scenario_without_injection_event(conn)
    from collector import injection
    injection.add(conn.cursor(), at=injection.parse_at("2026-11-17 10:19:00"), node="n1", kind="trainer_kill", job_id="J")
    rows = conn.execute("SELECT start_source, detect_s, classify_s, recover_s FROM data.v_incidents").fetchall()
    assert [(r[0], *map(float, r[1:])) for r in rows] == [("manual", 30.0, 30.0, 210.0)]   # 신호는 주입의 감지로만
    r = measure.compute_job(conn.cursor(), "J")
    assert (r.incidents, r.detect_s, r.downtime_s) == (1, 30.0, 240.0)


def test_natural_fault_starts_at_signal_payload_ts(conn):
    _scenario_without_injection_event(conn)
    rows = conn.execute("SELECT start_source, injected_at, detect_s, classify_s, signal_lag_s FROM data.v_incidents").fetchall()
    assert len(rows) == 1 and rows[0][0] == "signal"
    assert rows[0][1] == datetime.fromisoformat(T("19:10"))                        # payload.ts (10:19:10 KST)
    assert [float(x) for x in rows[0][2:]] == [20.0, 20.0, 20.0]                     # 신호 시각 − 원본 시각


def test_same_dedup_key_is_one_natural_fault(conn):
    event(conn, "fault.held", T("05:00"), job="Z", node="n9", payload={"ts": T("04:50"), "dedup_key": "dz"})
    event(conn, "fault.reclassified", T("05:40"), job="Z", node="n9", payload={"dedup_key": "dz"})
    event(conn, "fault.detected", T("05:41"), job="Z", node="n9", payload={"ts": T("04:50"), "dedup_key": "dz"})
    rows = conn.execute("SELECT start_source, detect_s, classify_s FROM data.v_incidents").fetchall()
    assert [(r[0], float(r[1]), float(r[2])) for r in rows] == [("signal", 10.0, 50.0)]  # held 감지, reclassified 분류


def test_injection_cli_add_list_delete(conn):
    from collector import injection
    cur = conn.cursor()
    assert injection.parse_at("2026-11-20 14:03:21").utcoffset().total_seconds() == 9 * 3600   # 시간대 없으면 KST
    iid = injection.add(cur, at=injection.parse_at("2026-11-20T05:03:21Z"), node=" n1 ", kind="xid", note="79")
    got = injection.recent(cur)
    assert [(g["injection_id"], g["node"], g["kind"]) for g in got] == [(iid, "n1", "xid")]
    with pytest.raises(ValueError):
        injection.add(cur, at=injection.parse_at("2026-11-20 14:00"), node="n1", kind="bogus")
    assert injection.delete(cur, iid) and injection.recent(cur) == []


# ---- 장애 시작 추정: 신호보다 이른 실패 증거 (GPU-316, db/011) ----

def _natural_fault_with_failure(conn, *, failed_at="19:02", gen=1):
    """scenario처럼 세대 1이 18:30까지 진행하다 장애. 주입 기록 없이 분류기 신호(ts 19:10)만 있다."""
    _scenario_without_injection_event(conn)
    event(conn, "job.failed", T(failed_at), job="J", gen=gen)                 # JobSet Failed 조건 시각 (k8s)


def test_natural_fault_starts_at_earliest_failure_evidence(conn):
    _natural_fault_with_failure(conn)
    event(conn, "job.progress", T("19:05"), job="J", gen=1, payload={"status": "STOPPED", "step": 500})
    rows = conn.execute("SELECT start_source, injected_at, detect_s, est_start_at, start_estimate_err_s "
                        "FROM data.v_incidents").fetchall()
    assert len(rows) == 1
    src, start, detect, est, err = rows[0]
    assert src == "evidence" and start == datetime.fromisoformat(T("19:02"))   # 신호 ts(19:10)보다 이른 job.failed
    assert float(detect) == 28.0                                              # 10:19:02 → 감지 10:19:30
    assert est == start and err is None                                       # 주입 기록이 없으니 오차 없음


def test_evidence_ignores_other_generation_and_before_last_running(conn):
    _scenario_without_injection_event(conn)
    event(conn, "job.failed", T("19:02"), job="J", gen=7)                     # 다른 세대
    event(conn, "job.progress", T("18:20"), job="J", gen=1, payload={"status": "FAILED"})  # 마지막 RUNNING(18:30) 전
    rows = conn.execute("SELECT start_source, injected_at FROM data.v_incidents").fetchall()
    assert rows == [("signal", datetime.fromisoformat(T("19:10")))]


def test_manual_injection_reports_estimate_error(conn):
    _natural_fault_with_failure(conn, failed_at="19:05")
    from collector import injection
    injection.add(conn.cursor(), at=injection.parse_at("2026-11-17 10:19:00"), node="n1", kind="trainer_kill", job_id="J")
    rows = conn.execute("SELECT start_source, est_start_at, start_estimate_err_s FROM data.v_incidents").fetchall()
    assert len(rows) == 1 and rows[0][0] == "manual"
    assert rows[0][1] == datetime.fromisoformat(T("19:05")) and float(rows[0][2]) == 5.0     # 추정이 주입보다 5초 늦음


def _injected_job(conn, *, node="n1"):
    """작업 J에 10:10:00 수동 주입. 세대 1은 10:09까지 진행."""
    from collector import injection
    event(conn, "job.progress", T("09:00"), job="J", gen=1, payload={"status": "RUNNING", "step": 50})
    injection.add(conn.cursor(), at=injection.parse_at("2026-11-17 10:10:00"), node=node, kind="other", job_id="J")


def test_signal_without_node_links_to_injection_by_job(conn):
    """GPU-321: 분류기 신호에 node가 비어도(jobset failed) 같은 작업이면 주입에 엮는다."""
    _injected_job(conn)
    event(conn, "fault.detected", T("12:30"), job="J", gen=1, node=None, payload={"ts": T("12:10"), "dedup_key": "dn"})
    rows = conn.execute("SELECT start_source, detect_s, classify_s FROM data.v_incidents").fetchall()
    assert [(r[0], float(r[1]), float(r[2])) for r in rows] == [("manual", 150.0, 150.0)]   # 주입 한 줄만, 자연 장애 행 없음


def test_late_signal_of_same_job_links_beyond_15_minutes(conn):
    """GPU-321: 통신 차단처럼 학습이 오래 멈춘 뒤에야 온 신호(주입 뒤 20분)도 같은 작업이면 엮는다."""
    _injected_job(conn, node="n9")
    event(conn, "fault.detected", T("30:00"), job="J", gen=1, node="n1", payload={"ts": T("29:50"), "dedup_key": "dl"})
    rows = conn.execute("SELECT start_source, detect_s FROM data.v_incidents").fetchall()
    assert [(r[0], float(r[1])) for r in rows] == [("manual", 1200.0)]


def test_other_job_on_same_node_keeps_15_minute_window(conn):
    """다른 작업의 같은 노드 신호는 지금처럼 15분 창 (GPU-269): 20분 뒤 신호는 별도 장애."""
    _injected_job(conn)
    event(conn, "fault.detected", T("30:00"), job="K", gen=1, node="n1", payload={"ts": T("29:50"), "dedup_key": "dk"})
    rows = conn.execute("SELECT start_source, job_id, detect_s FROM data.v_incidents ORDER BY injected_at").fetchall()
    assert [(r[0], r[1]) for r in rows] == [("manual", "J"), ("signal", "K")] and rows[0][2] is None


# ---- 자연 장애 중복 제거: 같은 작업 · 세대의 rank별 신호는 한 장애 (GPU-339, db/013) ----

def test_natural_fault_signals_of_each_rank_are_one_incident(conn):
    """분류기가 rank마다(노드마다) 낸 신호는 dedup_key가 달라도 같은 작업 · 세대면 한 줄."""
    event(conn, "job.progress", T("00:00"), job="N", gen=1, payload={"status": "RUNNING", "step": 10})
    event(conn, "fault.detected", T("05:00"), job="N", gen=1, node="n1", payload={"ts": T("04:50"), "dedup_key": "a|n1"})
    event(conn, "fault.detected", T("05:00"), job="N", gen=1, node="n2", payload={"ts": T("04:50"), "dedup_key": "b|n2"})
    rows = conn.execute("SELECT start_source, job_id FROM data.v_incidents").fetchall()
    assert rows == [("evidence", "N")]          # 진행 한 번 뒤 5분 침묵 = 조용히 멈춤 → 마지막 정상 진행이 시작 (GPU-340)


def test_natural_faults_of_different_generations_stay_separate(conn):
    event(conn, "fault.detected", T("05:00"), job="N", gen=1, node="n1", payload={"ts": T("04:50"), "dedup_key": "a"})
    event(conn, "fault.detected", T("05:30"), job="N", gen=2, node="n1", payload={"ts": T("05:20"), "dedup_key": "b"})
    assert conn.execute("SELECT count(*) FROM data.v_incidents").fetchone()[0] == 2


def test_natural_faults_far_apart_in_same_generation_stay_separate(conn):
    """같은 세대라도 120초를 넘게 떨어진 신호는 별개 장애 (복구가 막혀 같은 세대에 다시 난 경우)."""
    event(conn, "fault.detected", T("05:00"), job="N", gen=1, node="n1", payload={"ts": T("04:50"), "dedup_key": "a"})
    event(conn, "fault.detected", T("09:00"), job="N", gen=1, node="n1", payload={"ts": T("08:50"), "dedup_key": "b"})
    assert conn.execute("SELECT count(*) FROM data.v_incidents").fetchone()[0] == 2


# ---- 스팟 예고 뒤 같은 노드 소실은 한 장애 (GPU-370, db/018) ----

def _spot_then(conn, *, node2, after):
    event(conn, "fault.detected", T("05:00"), job="S", gen=1, node="n1",
          payload={"ts": T("04:30"), "dedup_key": "n1|spot|1", "source": "spot"})
    event(conn, "fault.detected", T(after), job="S", gen=1, node=node2,
          payload={"ts": T(after), "dedup_key": f"{node2}|node|2", "source": "node"})
    return conn.execute("SELECT injection_id FROM data.v_incidents").fetchall()


def test_spot_notice_then_node_lost_is_one_incident(conn):
    """12/7 59526640: spot 예고 11:42:49 → 같은 노드 소실 11:45:19 (150초). 이른 spot 신호 하나만 남는다."""
    rows = _spot_then(conn, node2="n1", after="07:30")
    assert len(rows) == 1


def test_spot_notice_then_other_node_after_120s_stays_separate(conn):
    assert len(_spot_then(conn, node2="n2", after="07:30")) == 2


def test_spot_notice_then_same_node_after_5_minutes_stays_separate(conn):
    assert len(_spot_then(conn, node2="n1", after="10:30")) == 2


def test_grafana_can_read_view_with_evidence(pg_dsn, conn):
    import psycopg
    _natural_fault_with_failure(conn)
    with psycopg.connect(pg_dsn["grafana"]) as g:                             # events 권한 없이 뷰만 읽는 계정
        assert g.execute("SELECT start_source FROM data.v_incidents").fetchone() == ("evidence",)


# ---- 조용히 멈춘 장애: 시작 = 마지막 정상 진행 시각 (GPU-340, db/014) ----

def _silent_stall(conn):
    """작업 S: 세대 1이 10:00:30까지 30초마다 진행하다 멈춤 → 10분 뒤 job.failed(10:10:00) → 신호(ts 10:10:10, 발행 10:10:40)."""
    for sec in ("00:00", "00:30"):
        event(conn, "job.progress", T(sec), job="S", gen=1, payload={"status": "RUNNING", "step": 100})
    event(conn, "job.failed", T("10:00"), job="S", gen=1)
    event(conn, "fault.detected", T("10:40"), job="S", gen=1, node="n1", payload={"ts": T("10:10"), "dedup_key": "s"})


def test_silent_stall_starts_at_last_running_progress(conn):
    _silent_stall(conn)
    rows = conn.execute("SELECT start_source, injected_at, detect_s FROM data.v_incidents").fetchall()
    assert [(r[0], r[1], float(r[2])) for r in rows] == [("evidence", datetime.fromisoformat(T("00:30")), 610.0)]


def test_silent_stall_estimate_error_against_manual_injection(conn):
    """주입 시각과 비교: 멈춘 직후 주입이면 오차가 초 단위 (GPU-316의 failed 시각 기준이면 약 570초였다)."""
    _silent_stall(conn)
    from collector import injection
    injection.add(conn.cursor(), at=injection.parse_at("2026-11-17 10:00:31"), node="n1", kind="network", job_id="S")
    rows = conn.execute("SELECT start_source, est_start_at, start_estimate_err_s FROM data.v_incidents").fetchall()
    assert len(rows) == 1 and rows[0][0] == "manual"
    assert rows[0][1] == datetime.fromisoformat(T("00:30")) and float(rows[0][2]) == -1.0


def test_progress_that_ended_long_before_is_not_a_stall_start(conn):
    """마지막 진행이 30분보다 더 전이면 장애 시작으로 잡지 않고 신호 시각을 쓴다."""
    event(conn, "job.progress", T("00:00"), job="S", gen=1, payload={"status": "RUNNING", "step": 100})
    event(conn, "fault.detected", T("40:30"), job="S", gen=1, node="n1", payload={"ts": T("40:00"), "dedup_key": "s"})
    rows = conn.execute("SELECT start_source, injected_at FROM data.v_incidents").fetchall()
    assert rows == [("signal", datetime.fromisoformat(T("40:00")))]


def test_short_gap_keeps_failure_evidence_time(conn):
    """공백이 90초 안이면(바로 죽은 장애) 지금처럼 실패 증거 시각."""
    event(conn, "job.progress", T("00:00"), job="S", gen=1, payload={"status": "RUNNING", "step": 100})
    event(conn, "job.failed", T("01:05"), job="S", gen=1)
    event(conn, "fault.detected", T("01:30"), job="S", gen=1, node="n1", payload={"ts": T("01:10"), "dedup_key": "s"})
    rows = conn.execute("SELECT start_source, injected_at FROM data.v_incidents").fetchall()
    assert rows == [("evidence", datetime.fromisoformat(T("01:05")))]


# ---- 복구 구간별 시간 (GPU-267, db/015) ----

PHASES = "fence_s, submit_s, place_s, admit_s, pods_s, step_s, classify_s, mttr_s"


def _phase_events(conn, *, fenced="19:50", submitted="20:00", placed="20:20", admitted="20:25"):
    """scenario(J: 주입 10:19:00, 분류 19:30, Pod Ready · 첫 step 23:00)에 복구 구간 사건을 더한다."""
    if fenced:
        event(conn, "job.fenced", T(fenced), job="J", gen=1)
    if submitted:
        event(conn, "job.submitted", T(submitted), job="J", gen=2)
    if placed:
        event(conn, "job.placed", T(placed), job="J", gen=2)
    if admitted:
        event(conn, "job.admitted", T(admitted), job="J", gen=2)


def _phases(conn):
    return [None if x is None else float(x) for x in conn.execute(f"SELECT {PHASES} FROM data.v_incident_phases").fetchone()]


def test_phases_split_mttr_and_sum_back(scenario):
    _phase_events(scenario)
    p = _phases(scenario)
    assert p == [20.0, 10.0, 20.0, 5.0, 155.0, 0.0, 30.0, 240.0]
    assert sum(p[:6]) + p[6] == p[7]                                       # 구간을 모두 더하면 MTTR


def test_phases_without_fenced_event_measure_submit_from_classified(scenario):
    _phase_events(scenario, fenced=None)                                   # job.fenced가 안 오는 복구가 많다 (운영 24건 중 14건)
    p = _phases(scenario)
    assert p == [None, 30.0, 20.0, 5.0, 155.0, 0.0, 30.0, 240.0]           # 분류(19:30) → 제출(20:00) = 30초
    assert sum(x for x in p[:6] if x is not None) + p[6] == p[7]


def test_late_fenced_of_next_generation_is_not_used(scenario):
    _phase_events(scenario)
    event(scenario, "job.fenced", T("23:30"), job="J", gen=2)              # 제출 뒤에 나온 다음 세대의 펜싱
    assert _phases(scenario)[0] == 20.0                                    # 분류 ~ 제출 사이의 펜싱만 씀


def test_phase_missing_event_leaves_it_and_next_empty(scenario):
    _phase_events(scenario, placed=None)                                   # job.placed가 없음
    p = _phases(scenario)
    assert p == [20.0, 10.0, None, None, 155.0, 0.0, 30.0, 240.0]          # 배치 · 입장 구간만 비고 나머지는 그대로


def test_phases_ignore_old_generation_and_user_restart_submit(scenario):
    event(scenario, "job.submitted", T("00:00"), job="J", gen=1)           # 분류 전 옛 제출은 아님
    event(scenario, "job.admitted", T("00:10"), job="J", gen=1)
    event(scenario, "job.submitted", T("19:55"), job="J", gen=3, payload={"restart_reason": "user"})  # 사용자 다시 시작
    _phase_events(scenario)
    p = _phases(scenario)
    assert p[1] == 10.0 and p[3] == 5.0                                    # 제출 20:00(세대 2)을 기준으로 잡음


def test_grafana_can_read_phases(pg_dsn, scenario):
    import psycopg
    _phase_events(scenario)
    with psycopg.connect(pg_dsn["grafana"]) as g:                             # events 권한 없이 뷰만 읽는 계정
        assert float(g.execute("SELECT mttr_s FROM data.v_incident_phases").fetchone()[0]) == 240.0


# ---- 대피 판단: job.fenced 또는 다음 제출 recovery_id → spot · node 장애 (GPU-386, db/024) ----

S = "2026-12-08T10:{}+09:00".format
EVAC = "SELECT evacuated, evac_end_at, evac_end_source, fenced_at FROM data.v_incident_phases ORDER BY injected_at"


def _spot_evacuation(conn, job, gen, *, notice, detected, end_type, end_at, submitted, eid, rid=None):
    """7866b5bd처럼: 스팟 예고 → 분류(evacuate_preemptive) → 옛 세대 끝(fenced 또는 failed) → 다음 세대가 recovery_id로 제출."""
    event(conn, "job.progress", S(notice), job=job, gen=gen, payload={"status": "RUNNING", "step": 120 * gen})
    event(conn, "fault.detected", S(detected), job=job, gen=gen, node=f"n{gen}", eid=eid,
          payload={"ts": S(notice), "source": "spot", "suggested_action": "evacuate_preemptive", "dedup_key": eid})
    event(conn, end_type, S(end_at), job=job, gen=gen)
    event(conn, "job.submitted", S(submitted), job=job, gen=gen + 1, payload={"recovery_id": rid or eid})


def test_spot_evacuation_counts_with_fenced_or_failed_end(conn):
    """세대 1은 컨트롤러 삭제가 먼저(job.fenced), 세대 2는 노드그룹 비우기가 먼저(job.failed). 둘 다 대피, 장애는 1건씩."""
    ckpt(conn, "SP", 1, 100, S("05:00"))
    _spot_evacuation(conn, "SP", 1, notice="11:50", detected="12:19", end_type="job.fenced", end_at="12:45",
                     submitted="13:18", eid="spot-g1")
    _spot_evacuation(conn, "SP", 2, notice="19:59", detected="20:34", end_type="job.failed", end_at="21:02",
                     submitted="22:15", eid="spot-g2")
    assert conn.execute("SELECT count(*) FROM data.v_incidents").fetchone()[0] == 2       # job.failed로 장애가 더 생기지 않음
    rows = conn.execute(EVAC).fetchall()
    assert rows[0] == (True, datetime.fromisoformat(S("12:45")), "job.fenced", datetime.fromisoformat(S("12:45")))
    assert rows[1] == (True, datetime.fromisoformat(S("21:02")), "job.failed", None)    # fenced_at은 비고 대피 끝은 실패 시각


def test_failed_end_without_spot_recovery_id_is_not_evacuation(conn):
    """다음 제출의 recovery_id가 이 장애가 아니면(예: 앱 오류 제자리 재시작) 대피로 보지 않는다."""
    _spot_evacuation(conn, "AP", 1, notice="19:59", detected="20:34", end_type="job.failed", end_at="21:02",
                     submitted="22:15", eid="spot-x", rid="other-fault")
    assert conn.execute(EVAC).fetchall() == [(False, None, None, None)]


def test_recovery_id_of_pod_fault_is_not_evacuation(conn):
    """recovery_id가 pod 장애(restart_in_place)를 가리키면 대피가 아니다 — spot · node만."""
    event(conn, "job.progress", S("19:00"), job="PD", gen=1, payload={"status": "RUNNING", "step": 10})
    event(conn, "fault.detected", S("20:00"), job="PD", gen=1, node="n1", eid="pod-1",
          payload={"ts": S("19:50"), "source": "pod", "suggested_action": "restart_in_place", "dedup_key": "pod-1"})
    event(conn, "job.failed", S("20:10"), job="PD", gen=1)
    event(conn, "job.submitted", S("21:00"), job="PD", gen=2, payload={"recovery_id": "pod-1"})
    assert conn.execute(EVAC).fetchall() == [(False, None, None, None)]


def test_evacuation_columns_keep_existing_phases(scenario):
    _phase_events(scenario)
    assert _phases(scenario) == [20.0, 10.0, 20.0, 5.0, 155.0, 0.0, 30.0, 240.0]          # 015 구간 값 그대로
    assert scenario.execute(EVAC).fetchone()[:3] == (True, datetime.fromisoformat(T("19:50")), "job.fenced")


# ---- 주입 장애의 사건은 같은 작업의 다음 주입 전까지 (GPU-375, db/019) ----

D = "2026-12-03T{}+09:00".format
INC = ("SELECT start_source, detect_s, classify_s, recover_s, resumed_at, pods_ready_at, next_injected_at, job_id "
       "FROM data.v_incidents ORDER BY injected_at, job_id")


def _f(x):
    return None if x is None else float(x)


def _inject(conn, at, node, job):
    from collector import injection
    injection.add(conn.cursor(), at=injection.parse_at(f"2026-12-03 {at}"), node=node, kind="other", job_id=job)


def _same_job_three_injections(conn):
    """12/3 279792c7 세대 1: 첫 주입은 분류 뒤 HOLD(재개 없음), 둘째는 분류기 발행 없음, 셋째만 정상 복구."""
    ckpt(conn, "R", 1, 100, D("17:00:00"))
    event(conn, "job.progress", D("17:01:00"), job="R", gen=1, payload={"status": "RUNNING", "step": 120})
    _inject(conn, "17:02:03", "n1", "R")
    event(conn, "fault.detected", D("17:03:00"), job="R", gen=1, node="n1", payload={"ts": D("17:02:50"), "dedup_key": "r1"})
    _inject(conn, "17:21:16", "n1", "R")                                    # 분류기 발행 없음
    _inject(conn, "17:42:33", "n2", "R")
    event(conn, "fault.detected", D("17:46:50"), job="R", gen=1, node="n2", payload={"ts": D("17:46:40"), "dedup_key": "r3"})
    event(conn, "job.submitted", D("17:48:00"), job="R", gen=2)
    event(conn, "job.placed", D("17:48:30"), job="R", gen=2)
    event(conn, "job.admitted", D("17:49:00"), job="R", gen=2)
    event(conn, "job.resumed", D("17:50:00"), job="R", gen=2)
    event(conn, "job.progress", D("17:51:24"), job="R", gen=2, payload={"status": "RUNNING", "step": 101})


def test_earlier_injection_does_not_take_next_injections_events(conn):
    """상한이 없을 땐 첫째가 셋째의 재개를 가져가 MTTR이 생기고(12/3 manual:32 2,961초), 둘째가 셋째의 분류를 가져갔다(manual:33 1,534초)."""
    _same_job_three_injections(conn)
    rows = conn.execute(INC).fetchall()
    assert [r[0] for r in rows] == ["manual"] * 3                            # 자연 장애 행 없음
    first, second, third = rows
    assert (_f(first[2]), first[3], first[4], first[5]) == (57.0, None, None, None)   # HOLD: 재개 · Pod 준비 없음
    assert first[6] == datetime.fromisoformat(D("17:21:16"))
    assert (second[1], second[2], second[3]) == (None, None, None)          # 발행 없음: MTTD 비어 있음
    assert second[6] == datetime.fromisoformat(D("17:42:33"))
    assert (_f(third[2]), _f(third[3]), third[6]) == (257.0, 274.0, None)   # 마지막 주입은 상한 없음 (MTTR 531)


def test_phases_of_earlier_injection_stop_at_next_injection(conn):
    _same_job_three_injections(conn)
    rows = conn.execute("SELECT submitted_at, placed_at, admitted_at, mttr_s FROM data.v_incident_phases "
                        "ORDER BY injected_at").fetchall()
    assert rows[0] == (None, None, None, None) and rows[1] == (None, None, None, None)
    assert rows[2][0] == datetime.fromisoformat(D("17:48:00")) and _f(rows[2][3]) == 531.0   # 257 + 274


def test_simultaneous_injections_of_other_jobs_do_not_bound_each_other(conn):
    """클러스터 장애 동시 주입 (12/7 manual:49~51): 작업마다 하나씩. 다른 작업의 주입은 상한이 아니다."""
    for job, node in (("X", "nx"), ("Y", "ny")):
        ckpt(conn, job, 1, 100, D("02:00:00"))
        _inject(conn, "02:31:36", node, job)
        event(conn, "fault.detected", D("02:33:00"), job=job, gen=1, node=node, payload={"ts": D("02:32:50"), "dedup_key": job})
        event(conn, "job.resumed", D("02:35:00"), job=job, gen=2)
        event(conn, "job.progress", D("02:36:00"), job=job, gen=2, payload={"status": "RUNNING", "step": 101})
    _inject(conn, "02:32:00", "nz", "Z")                                    # 다른 작업, X · Y 분류보다 먼저
    rows = conn.execute(INC).fetchall()
    assert [(r[7], _f(r[2]), _f(r[3]), r[6]) for r in rows] == [
        ("X", 84.0, 180.0, None), ("Y", 84.0, 180.0, None), ("Z", None, None, None)]


# ---- 작업 ID 없는 주입은 같은 노드의 다음 주입 전까지 (GPU-406, db/025) ----

def test_injection_without_job_is_bounded_by_next_injection_on_same_node(conn):
    """학습 없는 노드 종료 시험처럼 --job 없이 같은 노드에 두 번 주입: 앞 주입이 뒤 주입의 감지를 가져가지 않는다."""
    _inject(conn, "13:50:46", "nq", None)
    _inject(conn, "14:10:00", "nq", None)
    event(conn, "fault.detected", D("14:11:00"), node="nq", payload={"ts": D("14:10:30"), "dedup_key": "q2"})
    rows = conn.execute(INC).fetchall()
    assert len(rows) == 2 and [r[0] for r in rows] == ["manual", "manual"]
    first, second = rows
    assert first[1] is None and first[6] == datetime.fromisoformat(D("14:10:00"))   # 감지 없음, 상한 = 둘째 주입
    assert _f(second[1]) == 60.0 and second[6] is None                               # 둘째가 감지 14:11을 가져감


def test_injection_without_job_ignores_other_nodes(conn):
    """작업 ID 없는 주입의 상한은 같은 노드만 — 다른 노드 주입은 상한이 아니다."""
    _inject(conn, "13:50:00", "na", None)
    _inject(conn, "13:51:00", "nb", None)
    event(conn, "fault.detected", D("13:52:00"), node="na", payload={"ts": D("13:51:30"), "dedup_key": "a"})
    first = conn.execute(INC).fetchall()[0]
    assert _f(first[1]) == 120.0 and first[6] is None


def test_injection_cli_warns_without_job(conn, capsys, monkeypatch):
    from collector import injection
    import psycopg

    class _Keep:                                   # main()의 with 블록이 fixture 연결을 닫지 않게
        def __enter__(self): return conn
        def __exit__(self, *exc): return False
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: _Keep())
    assert injection.main(["add", "--at", "2026-12-03 13:50:46", "--node", "nq", "--kind", "other"]) == 0
    assert "--job 없음" in capsys.readouterr().err


# ---- 주입 장애의 범위는 복구 완료(재개)에서 끝 (GPU-413, db/026) ----

K = "2026-12-10T{}+09:00".format


def _inject_k(conn, at, node, job):
    from collector import injection
    injection.add(conn.cursor(), at=injection.parse_at(f"2026-12-10 {at}"), node=node, kind="trainer_kill", job_id=job)


def _kafka002(conn, *, resume=True):
    """12/10 KAFKA-002 (e7634583): 세대 1 step 130에서 주입 → 세대 2가 100부터 재개 → 같은 노드에 실제 스팟 예고."""
    ckpt(conn, "E", 1, 100, K("16:06:46"))
    event(conn, "job.progress", K("16:07:00"), job="E", gen=1, payload={"status": "RUNNING", "step": 130})
    _inject_k(conn, "16:07:17", "nk", "E")
    event(conn, "fault.detected", K("16:08:05"), job="E", gen=1, node="nk", eid="pod-e",
          payload={"ts": K("16:07:22"), "source": "pod", "suggested_action": "restart_in_place", "dedup_key": "pod-e"})
    if resume:
        event(conn, "job.resumed", K("16:09:50"), job="E", gen=2)
        event(conn, "job.progress", K("16:10:19"), job="E", gen=2, payload={"status": "RUNNING", "step": 105})
        ckpt(conn, "E", 2, 200, K("16:12:48"))
        event(conn, "job.progress", K("16:12:50"), job="E", gen=2, payload={"status": "RUNNING", "step": 201})
    event(conn, "fault.detected", K("16:13:34"), job="E", gen=2, node="nk", eid="spot-e",
          payload={"ts": K("16:13:34"), "source": "spot", "suggested_action": "evacuate_preemptive",
                   "dedup_key": "spot-e"})
    if resume:
        event(conn, "job.resumed", K("16:16:50"), job="E", gen=3)
        event(conn, "job.progress", K("16:17:02"), job="E", gen=3, payload={"status": "RUNNING", "step": 205})


def test_real_fault_after_injection_recovered_is_its_own_incident(conn):
    """재개(16:10:19) 뒤 새 세대에 온 실제 스팟 예고는 주입에 묶이지 않고 따로 센다. 주입 장애 지표는 그대로."""
    _kafka002(conn)
    rows = conn.execute(INC).fetchall()
    assert len(rows) == 2 and rows[0][0] == "manual" and rows[1][0] in ("signal", "evidence")
    inj, spot = rows
    assert (_f(inj[1]), _f(inj[3]), inj[4]) == (48.0, 134.0, datetime.fromisoformat(K("16:10:19")))
    assert spot[4] == datetime.fromisoformat(K("16:17:02"))                 # 세대 3 재개 (승인 200 다음 step)
    assert spot[7] == "E" and _f(spot[3]) == 208.0                          # 분류(예고) → 재개 3분 28초


def test_signals_before_resume_still_belong_to_injection(conn):
    """재개 전 신호(120초 묶음 밖, 같은 세대)는 지금처럼 주입 장애에 묶인다."""
    _kafka002(conn)
    event(conn, "fault.detected", K("16:10:10"), job="E", gen=1, node="nk", eid="jf-e",
          payload={"ts": K("16:10:00"), "source": "job_failed", "suggested_action": "restart_in_place", "dedup_key": "jf-e"})
    assert [r[0] for r in conn.execute(INC).fetchall()][0] == "manual"
    assert len(conn.execute(INC).fetchall()) == 2                           # 늘지 않음 (스팟만 따로)


def test_old_generation_signal_after_resume_stays_with_injection(conn):
    """재개 뒤라도 주입 장애 세대(1)에 대한 늦은 신호는 같은 장애."""
    _kafka002(conn)
    event(conn, "fault.detected", K("16:11:00"), job="E", gen=1, node="nk", eid="late-e",
          payload={"ts": K("16:07:30"), "source": "job_failed", "suggested_action": "restart_in_place", "dedup_key": "late-e"})
    assert len(conn.execute(INC).fetchall()) == 2


def test_without_resume_window_keeps_old_bounds(conn):
    """주입 장애가 재개되지 않으면(HOLD · 거절) 15분 안 같은 노드 신호는 지금처럼 주입에 묶인다."""
    _kafka002(conn, resume=False)
    rows = conn.execute(INC).fetchall()
    assert [r[0] for r in rows] == ["manual"] and rows[0][4] is None


def test_grafana_can_read_incidents_through_function(pg_dsn, conn):
    """뷰가 SECURITY DEFINER 함수로 events를 읽으므로 뷰 권한만 있는 계정도 조회된다."""
    import psycopg
    _kafka002(conn)
    with psycopg.connect(pg_dsn["grafana"]) as g:
        assert g.execute("SELECT count(*) FROM data.v_incidents").fetchone()[0] >= 0
