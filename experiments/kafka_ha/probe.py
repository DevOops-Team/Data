"""Kafka 브로커 장애 시험 측정 (GPU-348, KAFKA-001 · 002).

run     시험 전용 토픽에 순번 사건을 발행하면서 읽고, 1초마다 파티션 리더 · ISR · 컨트롤러 리더를 기록한다.
        끝나면 처음부터 다시 읽어 유실 · 중복을 센다. VM 정지 · 기동은 사람이 Proxmox에서 한다.
report  기록과 VM 정지 · 기동 시각으로 승계 · 발행 중단 · 복귀 시간을 낸다.
events  시험 구간의 실제 토픽 event_id를 모아, data.events에 없는 것을 찾는 SQL을 만든다.

    pip install "confluent-kafka>=2.6,<3"
    python probe.py run --create-topic --duration 600 --out run1
    python probe.py report --out run1 --broker 1 --stopped-at 2026-12-04T14:00:05 --started-at 2026-12-04T14:05:10
    python probe.py events --since 2026-12-04T13:59:00 --until 2026-12-04T14:08:00 > missing.sql
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

BOOTSTRAP = "172.30.0.40:9092,172.30.0.41:9092,172.30.0.42:9092"
METRICS = "172.30.0.40:7071,172.30.0.41:7071,172.30.0.42:7071"
TOPIC = "ha.probe"
PARTITIONS = 3
REPLICAS = 3
REAL_TOPICS = "gpu.fault,recovery.action,job.lifecycle,monitoring.log"   # 수집기가 저장하는 토픽
_LEADER = re.compile(r"^kafka_server_raft_metrics_current_leader(?:\{[^}]*\})?\s+(-?[0-9.]+)", re.M)


# ---------- 판정 (Kafka 없이 시험) ----------
def parse_time(text: str) -> float:
    """ISO 시각 → epoch 초. 시간대가 없으면 이 컴퓨터의 시간대."""
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone().timestamp()


def parse_leader(metrics: str) -> int | None:
    m = _LEADER.search(metrics)
    return int(float(m.group(1))) if m and float(m.group(1)) >= 0 else None


def max_gap(times: list[float]) -> float:
    ordered = sorted(times)
    return max((b - a for a, b in zip(ordered, ordered[1:])), default=0.0)


def took_over(sample: dict, broker: int) -> bool:
    """정지한 브로커가 어느 파티션 리더도 컨트롤러 리더도 아니고, 모두 리더가 있는 상태."""
    parts = sample.get("partitions") or {}
    return (bool(parts)
            and all(p["leader"] >= 0 and p["leader"] != broker and broker not in p["isr"] for p in parts.values())
            and sample.get("controller") not in (None, broker))


def whole_isr(sample: dict) -> bool:
    parts = sample.get("partitions") or {}
    return bool(parts) and all(len(p["isr"]) == REPLICAS for p in parts.values())


def first_after(samples: list[dict], since: float, ok) -> float | None:
    for s in samples:
        if s["at"] >= since and ok(s):
            return s["at"] - since
    return None


def analyze(sends: list[dict], live: list[dict], reread: list[int], samples: list[dict],
            broker: int | None = None, stopped_at: float | None = None, started_at: float | None = None) -> dict:
    acked = [s for s in sends if s.get("acked") is not None]
    seen = set(reread)
    parts = sorted({s["partition"] for s in sends})
    secs = lambda v: None if v is None else round(v)
    out = {
        "sent": len(sends),
        "acked": len(acked),
        "failed": sum(1 for s in sends if s.get("error")),
        "unconfirmed": sum(1 for s in sends if s.get("acked") is None and not s.get("error")),
        "lost_acked": sorted(s["seq"] for s in acked if s["seq"] not in seen),   # 합격 기준: 비어 있어야 함
        "duplicates": len(reread) - len(seen),
        "write_gap_s": {p: secs(max_gap([s["acked"] for s in acked if s["partition"] == p])) for p in parts},
        "max_ack_delay_s": secs(max((s["acked"] - s["sent"] for s in acked), default=None)),
        "read_gap_s": {p: secs(max_gap([r["at"] for r in live if r["partition"] == p])) for p in parts},
    }
    if broker is not None and stopped_at is not None:
        out["takeover_s"] = secs(first_after(samples, stopped_at, lambda s: took_over(s, broker)))
    if started_at is not None:
        out["isr_restored_s"] = secs(first_after(samples, started_at, whole_isr))
    return out


def missing_sql(ids: list[str]) -> str:
    if not ids:
        return "SELECT '시험 구간의 실제 사건 없음' AS note;\n"
    values = ",\n  ".join("('" + i.replace("'", "''") + "')" for i in sorted(set(ids)))
    return ("-- 결과가 0줄이면 실제 사건 유실 없음. 형식 오류 사건은 data.event_rejects에서 따로 확인.\n"
            f"SELECT v.id AS missing_event_id FROM (VALUES\n  {values}\n) v(id)\n"
            "WHERE NOT EXISTS (SELECT 1 FROM data.events e WHERE e.event_id::text = v.id);\n")


# ---------- Kafka ----------
def create_topic(bootstrap: str, topic: str) -> None:
    from confluent_kafka import KafkaError, KafkaException
    from confluent_kafka.admin import AdminClient, NewTopic
    new = NewTopic(topic, num_partitions=PARTITIONS, replication_factor=REPLICAS,
                   config={"min.insync.replicas": "2", "retention.ms": "86400000"})
    # 응답이 올 때까지 AdminClient를 변수에 잡아 둔다. 바로 이어 쓰면 먼저 정리돼 _DESTROY로 실패한다
    admin = AdminClient({"bootstrap.servers": bootstrap})
    try:
        admin.create_topics([new])[topic].result(30)
    except KafkaException as e:
        if e.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
            raise


def watch(bootstrap: str, topic: str, metrics: list[str], path: Path, stop: threading.Event) -> None:
    from confluent_kafka.admin import AdminClient
    admin = AdminClient({"bootstrap.servers": bootstrap})
    with path.open("w") as f:
        while not stop.is_set():
            started = time.time()
            sample: dict = {"at": started, "partitions": {}, "controller": None}
            try:
                md = admin.list_topics(topic, timeout=2)
                sample["partitions"] = {str(i): {"leader": p.leader, "isr": sorted(p.isrs)}
                                        for i, p in md.topics[topic].partitions.items()}
            except Exception as e:  # noqa: BLE001 — 장애 중 조회 실패도 기록
                sample["error"] = type(e).__name__
            # md.controller_id는 KRaft에서 임의의 브로커라 쓰지 않고, 각 브로커의 JMX 지표를 읽는다
            votes = []
            for host in metrics:
                try:
                    with urllib.request.urlopen(f"http://{host}/metrics", timeout=0.5) as r:
                        votes.append(parse_leader(r.read().decode(errors="replace")))
                except OSError:
                    pass
            votes = [v for v in votes if v is not None]
            if votes:
                sample["controller"] = max(set(votes), key=votes.count)
            f.write(json.dumps(sample) + "\n")
            f.flush()
            stop.wait(max(0.0, 1.0 - (time.time() - started)))


def consumer_at(bootstrap: str, topic: str, offsets: dict[int, int]):
    from confluent_kafka import Consumer, TopicPartition
    c = Consumer({"bootstrap.servers": bootstrap, "group.id": f"ha-probe-{uuid.uuid4().hex[:8]}",
                  "enable.auto.commit": False})
    c.assign([TopicPartition(topic, p, o) for p, o in offsets.items()])
    return c


def end_offsets(bootstrap: str, topic: str) -> dict[int, int]:
    from confluent_kafka import Consumer, TopicPartition
    c = Consumer({"bootstrap.servers": bootstrap, "group.id": "ha-probe-meta"})
    try:
        partitions = c.list_topics(topic, timeout=10).topics[topic].partitions
        return {p: c.get_watermark_offsets(TopicPartition(topic, p), timeout=10)[1] for p in partitions}
    finally:
        c.close()


def own(msg, run: str) -> int | None:
    if msg is None or msg.error():
        return None
    value = json.loads(msg.value())
    return value["seq"] if value.get("run") == run else None


def run(a: argparse.Namespace) -> int:
    from confluent_kafka import Producer
    if not a.topic.startswith("ha."):
        sys.exit("시험 토픽 이름은 ha. 으로 시작해야 합니다 (실제 토픽에 시험 사건을 넣지 않음)")
    if a.create_topic:
        create_topic(a.bootstrap, a.topic)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    run_id = uuid.uuid4().hex
    start = end_offsets(a.bootstrap, a.topic)
    stop, read_stop = threading.Event(), threading.Event()
    live: list[dict] = []

    def read() -> None:
        c = consumer_at(a.bootstrap, a.topic, start)
        while not read_stop.is_set():
            m = c.poll(0.2)
            seq = own(m, run_id)
            if seq is not None:
                live.append({"seq": seq, "partition": m.partition(), "at": time.time()})
        c.close()

    threads = [threading.Thread(target=watch, args=(a.bootstrap, a.topic, a.metrics.split(","),
                                                    out / "state.jsonl", stop), daemon=True),
               threading.Thread(target=read, daemon=True)]
    for t in threads:
        t.start()
    producer = Producer({"bootstrap.servers": a.bootstrap, "acks": "all", "enable.idempotence": True,
                         "linger.ms": 5, "message.timeout.ms": 120000})
    sends: list[dict] = []
    partitions = sorted(start)

    def delivered(record: dict):
        def callback(err, _msg) -> None:
            if err is None:
                record["acked"] = time.time()
            else:
                record["error"] = str(err)
        return callback

    began = time.time()
    print(f"발행 시작 {datetime.now().astimezone().isoformat(timespec='seconds')} — {a.duration}초, 초당 {a.rate}건. Ctrl+C로 일찍 끝냄")
    try:
        while time.time() - began < a.duration:
            seq = len(sends)
            record = {"seq": seq, "partition": partitions[seq % len(partitions)], "sent": time.time(),
                      "acked": None}
            sends.append(record)
            producer.produce(a.topic, partition=record["partition"], on_delivery=delivered(record),
                             value=json.dumps({"run": run_id, "seq": seq}))
            due = began + len(sends) / a.rate
            while True:
                producer.poll(max(0.0, min(0.05, due - time.time())))
                if time.time() >= due:
                    break
    except KeyboardInterrupt:
        print("중단 — 남은 전달을 기다립니다")
    producer.flush(130)
    time.sleep(3)
    read_stop.set()
    stop.set()
    for t in threads:
        t.join(10)

    reread: list[int] = []
    end = end_offsets(a.bootstrap, a.topic)
    c = consumer_at(a.bootstrap, a.topic, start)
    position, deadline = dict(start), time.time() + 120
    while any(position[p] < end[p] for p in end) and time.time() < deadline:
        m = c.poll(1.0)
        if m is None or m.error():
            continue
        position[m.partition()] = m.offset() + 1
        seq = own(m, run_id)
        if seq is not None:
            reread.append(seq)
    c.close()
    if any(position[p] < end[p] for p in end):
        print("경고: 다시 읽기를 120초 안에 끝내지 못해 유실 수를 믿을 수 없습니다", file=sys.stderr)
    (out / "result.json").write_text(json.dumps({"run": run_id, "sends": sends, "live": live, "reread": reread}))
    return report(argparse.Namespace(out=a.out, broker=None, stopped_at=None, started_at=None))


def report(a: argparse.Namespace) -> int:
    out = Path(a.out)
    data = json.loads((out / "result.json").read_text())
    samples = [json.loads(line) for line in (out / "state.jsonl").read_text().splitlines() if line]
    result = analyze(data["sends"], data["live"], data["reread"], samples, a.broker,
                     parse_time(a.stopped_at) if a.stopped_at else None,
                     parse_time(a.started_at) if a.started_at else None)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result["lost_acked"] else 0


def events(a: argparse.Namespace) -> int:
    from confluent_kafka import Consumer, TopicPartition
    since, until = parse_time(a.since), parse_time(a.until)
    c = Consumer({"bootstrap.servers": a.bootstrap, "group.id": f"ha-events-{uuid.uuid4().hex[:8]}",
                  "enable.auto.commit": False})
    ids: list[str] = []
    for topic in a.topics.split(","):
        partitions = c.list_topics(topic, timeout=10).topics[topic].partitions
        found = c.offsets_for_times([TopicPartition(topic, p, int(since * 1000)) for p in partitions], timeout=10)
        end = {p: c.get_watermark_offsets(TopicPartition(topic, p), timeout=10)[1] for p in partitions}
        found = [tp for tp in found if 0 <= tp.offset < end[tp.partition]]
        if not found:
            continue
        c.assign(found)
        position = {tp.partition: tp.offset for tp in found}
        deadline = time.time() + 120
        while any(position[p] < end[p] for p in position):
            if time.time() > deadline:
                sys.exit(f"{topic}: 120초 안에 다 읽지 못함")
            m = c.poll(1.0)
            if m is None or m.error():
                continue
            position[m.partition()] = m.offset() + 1
            if m.timestamp()[1] <= until * 1000:
                try:
                    ids.append(str(json.loads(m.value())["event_id"]))
                except (ValueError, KeyError, TypeError):
                    print(f"event_id 없음: {topic} {m.partition()}:{m.offset()}", file=sys.stderr)
    c.close()
    print(f"실제 사건 {len(set(ids))}건", file=sys.stderr)
    print(missing_sql(ids), end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--bootstrap", default=BOOTSTRAP)
    p.add_argument("--metrics", default=METRICS, help="브로커 JMX 지표 주소 (컨트롤러 리더 확인)")
    p.add_argument("--topic", default=TOPIC)
    p.add_argument("--create-topic", action="store_true")
    p.add_argument("--rate", type=float, default=10)
    p.add_argument("--duration", type=int, default=600)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run)
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    p.add_argument("--broker", type=int, help="정지한 브로커 번호 (kafka1 = 1)")
    p.add_argument("--stopped-at", help="VM 정지 시각 (ISO)")
    p.add_argument("--started-at", help="VM 기동 시각 (ISO)")
    p.set_defaults(func=report)
    p = sub.add_parser("events")
    p.add_argument("--bootstrap", default=BOOTSTRAP)
    p.add_argument("--topics", default=REAL_TOPICS)
    p.add_argument("--since", required=True)
    p.add_argument("--until", required=True)
    p.set_defaults(func=events)
    a = parser.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
