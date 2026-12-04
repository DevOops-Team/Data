"""probe.py 판정 시험 (Kafka 없이). python -m pytest experiments/kafka_ha -q"""
import probe


def send(seq, partition, sent, acked, **extra):
    return dict(seq=seq, partition=partition, sent=sent, acked=acked, **extra)


def sample(at, leaders, isr, controller):
    return {"at": at, "controller": controller,
            "partitions": {str(i): {"leader": leader, "isr": isr} for i, leader in enumerate(leaders)}}


def test_lost_duplicate_gap_and_unconfirmed():
    sends = [send(0, 0, 100.0, 100.1), send(1, 0, 101.0, 113.0), send(2, 0, 102.0, 113.1),
             send(3, 0, 103.0, None, error="timed out"), send(4, 0, 104.0, None)]
    r = probe.analyze(sends, [], [0, 1, 1], [])
    assert r["lost_acked"] == [2]          # 성공 응답을 받았는데 다시 읽히지 않음
    assert r["duplicates"] == 1
    assert r["failed"] == 1 and r["unconfirmed"] == 1
    assert r["write_gap_s"] == {0: 13} and r["max_ack_delay_s"] == 12


def test_takeover_needs_every_partition_and_controller():
    samples = [sample(99, [1, 2, 3], [1, 2, 3], 1),
               sample(101, [1, 2, 3], [1, 2, 3], 1),        # 아직 옛 상태
               sample(109, [2, 2, 3], [2, 3], 1),           # 컨트롤러 리더가 아직 옛 브로커
               sample(110, [2, 2, 3], [2, 3], None),        # 컨트롤러 리더 모름
               sample(111, [2, 2, 3], [2, 3], 2),
               sample(405, [2, 2, 3], [2, 3], 2),
               sample(420, [2, 2, 3], [1, 2, 3], 2)]
    r = probe.analyze([], [], [], samples, broker=1, stopped_at=100, started_at=400)
    assert r["takeover_s"] == 11 and r["isr_restored_s"] == 20


def test_never_taken_over_is_none():
    r = probe.analyze([], [], [], [sample(101, [-1], [2], 2)], broker=1, stopped_at=100)
    assert r["takeover_s"] is None


def test_parse_leader_from_jmx_metrics():
    assert probe.parse_leader('x 1\nkafka_server_raft_metrics_current_leader 2.0\n') == 2
    assert probe.parse_leader("kafka_server_raft_metrics_current_leader -1.0\n") is None
    assert probe.parse_leader("nothing 1\n") is None


def test_missing_sql_quotes_and_dedupes():
    sql = probe.missing_sql(["a", "a", "o'k"])
    assert sql.count("('a')") == 1 and "('o''k')" in sql
    assert "data.events" in sql
    assert "없음" in probe.missing_sql([])


def test_real_topic_is_refused():
    try:
        probe.main(["run", "--topic", "job.lifecycle", "--out", "unused"])
    except SystemExit as e:
        assert "ha." in str(e.code)
    else:
        raise AssertionError("실제 토픽 발행은 거부해야 함")


def test_create_topic_keeps_admin_client_until_response(monkeypatch):
    """AdminClient가 응답 전에 정리되면 실제 라이브러리는 _DESTROY를 낸다 (12/4 시험)."""
    import sys
    import types
    import weakref

    clients = []

    class Future:
        def result(self, timeout):
            assert clients[0]() is not None, "AdminClient가 응답 전에 정리됨"

    class AdminClient:
        def __init__(self, conf):
            clients.append(weakref.ref(self))

        def create_topics(self, topics):
            return {"ha.probe": Future()}

    admin = types.ModuleType("confluent_kafka.admin")
    admin.AdminClient, admin.NewTopic = AdminClient, lambda *a, **k: None
    root = types.ModuleType("confluent_kafka")
    root.KafkaError = root.KafkaException = Exception
    monkeypatch.setitem(sys.modules, "confluent_kafka", root)
    monkeypatch.setitem(sys.modules, "confluent_kafka.admin", admin)
    probe.create_topic("unused:9092", "ha.probe")
