"""저장 → 승인 → 장애 → 재개 전체 흐름 (규약 6 · 7 · 8절, 「흐름으로 읽기」 4~8절).

Pod 2개(rank 0 · 1)를 각자 다른 로컬 폴더로 흉내 낸다. trainer는 조각 파일 + .done만 만드는 가짜.
"""
import json
import os
from pathlib import Path

from ckpt import layout
from ckpt.config import Config
from ckpt import init_main
from ckpt.init_main import EXIT_CORRUPT, EXIT_GEN, EXIT_OK, EXIT_OWNER, termination_message
from ckpt.init_main import run as init_run
from ckpt.sidecar import Sidecar

JOB = "3f9a1c2e"
WORLD = 2


def cfg(names, tmp: Path, *, gen: int, rank: int, cluster: str, pod: str) -> Config:
    root = tmp / pod
    return Config(job_id=JOB, generation=gen, cluster=cluster, bucket=names["bucket"], table=names["table"],
                  ckpt_dir=root / "ckpt", code_dir=root / "code", data_dir=root / "data",
                  world_size=WORLD, rank=rank, checkpoint_format="fsdp-dcp",
                  config_uri=None, config_sha256="cfg-sha", dataset_uri=None, dataset_manifest_sha256=None,
                  region="us-east-2")


def fake_save(c: Config, step: int) -> None:
    """trainer 대역: DCP처럼 rank마다 자기 조각을 쓰고, 다 쓰면 .done."""
    d = layout.local_step_dir(c.ckpt_dir, step)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"__{c.rank}_0.distcp").write_bytes(os.urandom(4096) + f"rank{c.rank}-step{step}".encode())
    (d / f"rank-state-{c.rank}.pt").write_bytes(f"rng-{c.rank}-{step}".encode())
    if c.rank == 0:
        (d / ".metadata").write_bytes(b"dcp-metadata-" + str(step).encode())
    layout.done_marker(c.ckpt_dir, step).touch()


def sidecar(c, fencing, store, **kw):
    return Sidecar(c, fencing, store, rank_wait_seconds=kw.get("rank_wait", 60), keep_local=2, heartbeat_seconds=0)


def test_save_approve_fail_resume(names, fencing, store, tmp_path):
    fencing.create_job(JOB)

    # ① 세대 1 시작 (eks-a, Pod 2개)
    g1 = [cfg(names, tmp_path, gen=1, rank=r, cluster="eks-a", pod=f"g1-r{r}") for r in range(WORLD)]
    for c in g1:
        assert init_run(c, fencing, store) == EXIT_OK
        assert json.loads((c.ckpt_dir / "resume.json").read_text())["start_step"] == 1
    sc1 = [sidecar(c, fencing, store) for c in g1]

    # ② step 100 저장 → rank 1이 먼저 올리고, rank 0이 모아서 승인
    for c in g1:
        fake_save(c, 100)
    sc1[1].tick()
    sc1[0].tick()
    item = fencing.get(JOB)
    assert (item.approved_gen, item.approved_step) == (1, 100)
    manifest = store.get_json(layout.s3_manifest_key(JOB, 1, 100))
    assert {f["name"] for f in manifest["files"]} == {
        ".metadata", "__0_0.distcp", "__1_0.distcp", "rank-state-0.pt", "rank-state-1.pt"}
    assert manifest["config_sha256"] == "cfg-sha" and manifest["world_size"] == WORLD
    sc1[1].tick()                                                   # rank 1은 DynamoDB를 보고 .approved
    assert all(layout.approved_marker(c.ckpt_dir, 100).exists() for c in g1)

    # ③ 장애: 복구 컨트롤러가 세대 +1
    assert fencing.start_recovery(JOB, 1, "recovery-7c21")
    assert fencing.advance_generation(JOB, 1, "recovery-7c21")

    # ④ 옛 세대가 늦게 step 200을 저장 → 업로드 전 펜싱으로 STOP, S3에 아무것도 안 올라감
    for c in g1:
        fake_save(c, 200)
        layout.stop_file(c.ckpt_dir).unlink(missing_ok=True)
    sc1[0].tick()
    assert layout.stop_file(g1[0].ckpt_dir).exists()
    assert not store.exists(layout.s3_rank_list_key(JOB, 1, 200, 0))
    assert fencing.get(JOB).approved_step == 100

    # ⑤ 옛 세대 설정으로 init을 다시 띄우면 시작 안 함 → termination-log에 이유 · 승인본 (GPU-120)
    assert init_run(g1[0], fencing, store) == EXIT_GEN
    msg = json.loads(termination_message(g1[0], EXIT_GEN))
    assert msg["reason"] == "generation_mismatch" and (msg["generation"], msg["detail"]["ddb_gen"]) == (1, 2)
    assert (msg["checkpoint_gen"], msg["checkpoint_step"], msg["cluster"]) == (1, 100, "eks-a")

    # ⑥ 세대 2 재개 (eks-b, 새 Pod) → 승인본(gen 1, step 100) 전체 다운로드, 101부터
    g2 = [cfg(names, tmp_path, gen=2, rank=r, cluster="eks-b", pod=f"g2-r{r}") for r in range(WORLD)]
    for c in g2:
        assert init_run(c, fencing, store) == EXIT_OK
        resume = json.loads((c.ckpt_dir / "resume.json").read_text())
        assert resume == {"resume": True, "approved_gen": 1, "approved_step": 100,
                          "step_dir": "step-00000100", "start_step": 101}
        for f in manifest["files"]:                                  # 모든 Pod가 manifest 전체를 받음
            src = layout.local_step_dir(g1[0 if f["name"] in (".metadata", "__0_0.distcp", "rank-state-0.pt") else 1].ckpt_dir, 100) / f["name"]
            assert (layout.local_step_dir(c.ckpt_dir, 100) / f["name"]).read_bytes() == src.read_bytes()

    # 같은 세대를 다른 클러스터가 띄우면 owner 선점 실패
    other = cfg(names, tmp_path, gen=2, rank=0, cluster="eks-c", pod="g2-other")
    assert init_run(other, fencing, store) == EXIT_OWNER

    # ⑦ 세대 2에서 step 150 저장 → 승인 (복구 단계 RESUMING 이후)
    fencing.set_phase(JOB, "recovery-7c21", "RESUMING")
    sc2 = [sidecar(c, fencing, store) for c in g2]
    for c in g2:
        fake_save(c, 150)
    sc2[1].tick()
    sc2[0].tick()
    item = fencing.get(JOB)
    assert (item.approved_gen, item.approved_step) == (2, 150)
    assert store.exists("jobs/3f9a1c2e/gen-0002/step-00000150/manifest.json")
    # 재개용으로 받은 승인본(step 100)은 새 세대로 다시 올리지 않음
    assert not any(store.exists(layout.s3_rank_list_key(JOB, 2, 100, r)) for r in range(WORLD))
    assert not store.exists(layout.s3_step_prefix(JOB, 2, 100) + "__0_0.distcp")


def test_corrupted_checkpoint_blocks_start(names, fencing, store, tmp_path):
    fencing.create_job(JOB)
    c = cfg(names, tmp_path, gen=1, rank=0, cluster="eks-a", pod="p")
    c = Config(**{**c.__dict__, "world_size": 1})
    assert init_run(c, fencing, store) == EXIT_OK
    fake_save(c, 100)
    Sidecar(c, fencing, store, heartbeat_seconds=0).tick()
    assert fencing.get(JOB).approved_step == 100

    # S3의 조각 하나를 망가뜨림 → 재개 init이 손상(7)으로 시작 안 함
    store.s3.put_object(Bucket=store.bucket, Key=layout.s3_step_prefix(JOB, 1, 100) + "__0_0.distcp", Body=b"broken")
    fencing.start_recovery(JOB, 1, "r1")
    fencing.advance_generation(JOB, 1, "r1")
    c2 = Config(**{**c.__dict__, "generation": 2, "ckpt_dir": tmp_path / "p2" / "ckpt"})
    assert init_run(c2, fencing, store) == EXIT_CORRUPT
    msg = json.loads(termination_message(c2, EXIT_CORRUPT))
    assert (msg["exit_code"], msg["reason"], msg["checkpoint_gen"], msg["checkpoint_step"]) == (7, "corrupt", 1, 100)

    # 같은 정보가 Kafka job.init_failed로 (사건은 전부 Kafka 기준, GPU-120)
    pub = FakePublisher()
    init_main.publish_failure(c2, EXIT_CORRUPT, pub)
    [(topic, key, ev)] = pub.sent
    assert (topic, key, ev["type"], ev["source"], ev["generation"], ev["cluster"]) == (
        "job.lifecycle", JOB, "job.init_failed", "ckpt-init", 2, "eks-a")
    assert ev["event_id"] == f"init-{JOB}-g0002-r0-corrupt"
    assert {k: ev["payload"][k] for k in ("exit_code", "reason", "rank", "checkpoint_gen", "checkpoint_step")} == {
        "exit_code": 7, "reason": "corrupt", "rank": 0, "checkpoint_gen": 1, "checkpoint_step": 100}
    assert pub.flushed
    # 신원을 모르면 칸을 넣지 않는다 (추측 금지 → 복구 컨트롤러가 INIT_IDENTITY_MISSING HOLD, GPU-322)
    assert "pod_uid" not in ev["payload"] and "jobset_uid" not in ev["payload"]


def test_init_failure_carries_pod_and_jobset_identity(names, fencing, store, tmp_path, monkeypatch):
    """GPU-322: 복구로 뜬 세대의 init 실패는 pod_uid(Downward API) · jobset_uid(펜싱 표의 내 JobSet)를 싣는다."""
    from ckpt.evidence import jobset_name
    fencing.create_job(JOB)
    c = Config(**{**cfg(names, tmp_path, gen=1, rank=0, cluster="eks-a", pod="p").__dict__, "world_size": 1})
    assert init_run(c, fencing, store) == EXIT_OK
    fake_save(c, 100)
    Sidecar(c, fencing, store, heartbeat_seconds=0).tick()
    store.s3.put_object(Bucket=store.bucket, Key=layout.s3_step_prefix(JOB, 1, 100) + "__0_0.distcp", Body=b"broken")
    fencing.start_recovery(JOB, 1, "r1")
    fencing.advance_generation(JOB, 1, "r1")

    def set_jobset(name):
        fencing.ddb.update_item(TableName=fencing.table, Key={"job_id": {"S": JOB}},
                                UpdateExpression="SET new_jobset_name = :n, new_jobset_uid = :u",
                                ExpressionAttributeValues={":n": {"S": name}, ":u": {"S": "uid-mgmt-g2"}})

    c2 = Config(**{**c.__dict__, "generation": 2, "ckpt_dir": tmp_path / "p2" / "ckpt"})
    monkeypatch.setenv("POD_UID", "pod-uid-1")
    set_jobset(jobset_name(JOB, 2))
    assert init_run(c2, fencing, store) == EXIT_CORRUPT
    pub = FakePublisher()
    init_main.publish_failure(c2, EXIT_CORRUPT, pub)
    payload = pub.sent[0][2]["payload"]
    assert (payload["pod_uid"], payload["jobset_uid"]) == ("pod-uid-1", "uid-mgmt-g2")
    assert json.loads(termination_message(c2, EXIT_CORRUPT))["jobset_uid"] == "uid-mgmt-g2"

    # 펜싱 표가 다른 JobSet(옛 세대 이름)을 가리키면 jobset_uid는 넣지 않는다
    set_jobset(jobset_name(JOB, 1))
    assert init_run(c2, fencing, store) == EXIT_CORRUPT
    pub = FakePublisher()
    init_main.publish_failure(c2, EXIT_CORRUPT, pub)
    assert "jobset_uid" not in pub.sent[0][2]["payload"] and pub.sent[0][2]["payload"]["pod_uid"] == "pod-uid-1"


def test_first_run_jobset_uid_waits_for_backend_record(names, fencing, store, tmp_path, monkeypatch):
    """GPU-322: 첫 실행은 Backend가 JobSet 생성 뒤 적는 jobset_name · jobset_uid를 쓴다. 늦으면 실패 보고 전에 다시 읽는다."""
    from ckpt.evidence import jobset_name
    fencing.create_job(JOB)
    c = Config(**{**cfg(names, tmp_path, gen=1, rank=0, cluster="eks-a", pod="p").__dict__, "world_size": 1})
    assert init_run(c, fencing, store) == EXIT_OK
    fake_save(c, 100)
    Sidecar(c, fencing, store, heartbeat_seconds=0).tick()
    store.s3.put_object(Bucket=store.bucket, Key=layout.s3_step_prefix(JOB, 1, 100) + "__0_0.distcp", Body=b"broken")
    c1 = Config(**{**c.__dict__, "ckpt_dir": tmp_path / "again" / "ckpt"})

    def record(name):
        fencing.ddb.update_item(TableName=fencing.table, Key={"job_id": {"S": JOB}},
                                UpdateExpression="SET jobset_name = :n, jobset_uid = :u",
                                ExpressionAttributeValues={":n": {"S": name}, ":u": {"S": "uid-mgmt-g1"}})

    # 기록이 끝내 없으면 5번(10초) 기다린 뒤 칸 없이 보고
    waits = []
    monkeypatch.setattr(init_main.time, "sleep", waits.append)
    assert init_run(c1, fencing, store) == EXIT_CORRUPT
    init_main.await_jobset_uid(c1, fencing)
    assert waits == [2] * 5 and "jobset_uid" not in init_main.failure_info(c1, EXIT_CORRUPT)

    # 기다리는 동안 Backend가 적으면 그 값을 싣고 멈춘다
    waits.clear()

    def late(seconds):
        waits.append(seconds)
        record(jobset_name(JOB, 1))

    monkeypatch.setattr(init_main.time, "sleep", late)
    init_main.await_jobset_uid(c1, fencing)
    assert waits == [2] and init_main.failure_info(c1, EXIT_CORRUPT)["jobset_uid"] == "uid-mgmt-g1"

    # 처음부터 있으면 기다리지 않는다
    waits.clear()
    assert init_run(c1, fencing, store) == EXIT_CORRUPT
    init_main.await_jobset_uid(c1, fencing)
    assert waits == [] and init_main.failure_info(c1, EXIT_CORRUPT)["jobset_uid"] == "uid-mgmt-g1"

    # 다른 이름(옛 세대)의 기록은 쓰지 않는다
    record(jobset_name(JOB, 2))
    assert init_run(c1, fencing, store) == EXIT_CORRUPT
    assert "jobset_uid" not in init_main.failure_info(c1, EXIT_CORRUPT)


class FakePublisher:
    def __init__(self):
        self.sent, self.flushed = [], False

    def publish(self, *, topic, key, value):
        self.sent.append((topic, key, value))

    def flush(self, timeout=5.0):
        self.flushed = True


def test_termination_message_fits_kubernetes_limit(names, tmp_path, monkeypatch):
    c = cfg(names, tmp_path, gen=1, rank=0, cluster="eks-a", pod="p")
    monkeypatch.setattr(init_main, "FAILURE", {"reason": "download_failed", "detail": {"error": "x" * 10000}})
    text = termination_message(c, 4)
    assert len(text.encode()) <= 4096 and json.loads(text)["reason"] == "download_failed"


def test_main_writes_termination_log_only_on_failure(names, fencing, tmp_path, monkeypatch):
    out = tmp_path / "termination-log"
    monkeypatch.setenv("TERMINATION_LOG", str(out))
    c = cfg(names, tmp_path, gen=1, rank=0, cluster="eks-a", pod="p")       # 펜싱 항목이 없음 → 6
    monkeypatch.setattr(init_main.Config, "from_env", classmethod(lambda cls: c))
    pub = FakePublisher()
    monkeypatch.setattr(init_main.events, "from_env", lambda **kw: pub)
    try:
        init_main.main()
    except SystemExit as e:
        assert e.code == 6
    assert json.loads(out.read_text())["reason"] == "no_item"
    assert [ev["payload"]["reason"] for _, _, ev in pub.sent] == ["no_item"]


def test_event_failure_does_not_change_exit_code(names, fencing, tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINATION_LOG", str(tmp_path / "termination-log"))
    c = cfg(names, tmp_path, gen=1, rank=0, cluster="eks-a", pod="p")
    monkeypatch.setattr(init_main.Config, "from_env", classmethod(lambda cls: c))

    def boom(**kw):
        raise RuntimeError("kafka down")
    monkeypatch.setattr(init_main.events, "from_env", boom)
    try:
        init_main.main()
    except SystemExit as e:
        assert e.code == 6                                                   # 발행 실패와 상관없이 원래 코드
    assert json.loads((tmp_path / "termination-log").read_text())["reason"] == "no_item"


def test_missing_rank_is_not_approved(names, fencing, store, tmp_path):
    fencing.create_job(JOB)
    c0 = cfg(names, tmp_path, gen=1, rank=0, cluster="eks-a", pod="r0")
    assert init_run(c0, fencing, store) == EXIT_OK
    fake_save(c0, 100)
    sc = Sidecar(c0, fencing, store, rank_wait_seconds=0, heartbeat_seconds=0)
    sc.tick()                     # rank 1 목록이 없음 → 대기 시작
    sc.tick()                     # 대기 시간 0초 초과 → 포기, 승인 안 함
    assert fencing.get(JOB).approved_step is None
    assert not store.exists(layout.s3_manifest_key(JOB, 1, 100))


def test_cleanup_keeps_recent_and_approved(names, fencing, store, tmp_path):
    fencing.create_job(JOB)
    c = cfg(names, tmp_path, gen=1, rank=0, cluster="eks-a", pod="p")
    c = Config(**{**c.__dict__, "world_size": 1})
    init_run(c, fencing, store)
    sc = Sidecar(c, fencing, store, keep_local=2, heartbeat_seconds=0)
    for step in (100, 200, 300):
        fake_save(c, step)
        sc.tick()
    left = sorted(p.name for p in c.ckpt_dir.iterdir() if p.is_dir())
    assert left == ["step-00000200", "step-00000300"]
