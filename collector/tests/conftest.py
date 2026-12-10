"""테스트용 임시 PostgreSQL 16 (initdb → 임시 폴더) + 실제 db/001_init.sql 적용.

PG_BIN 환경 변수로 PostgreSQL 바이너리 위치 지정 (기본: Homebrew postgresql@16, CI: /usr/lib/postgresql/16/bin)
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import psycopg
import pytest

ROOT = Path(__file__).resolve().parents[2]          # 레포 루트
sys.path.insert(0, str(ROOT / "collector"))

PG_BIN = Path(os.environ.get("PG_BIN") or next(
    (p for p in ("/opt/homebrew/opt/postgresql@16/bin", "/usr/lib/postgresql/16/bin") if Path(p, "initdb").exists()),
    "/usr/lib/postgresql/16/bin"))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def pg_dsn():
    external = os.environ.get("COLLECTOR_TEST_PG_DSN")
    tmp = None
    if external:
        # Use only a disposable test database; this fixture creates roles and replaces its schema.
        base = external
        with psycopg.connect(f"{base} user=postgres", autocommit=True) as c:
            c.execute("DROP SCHEMA IF EXISTS data CASCADE")
            for role in ("data_app", "grafana_ro"):
                if not c.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (role,)).fetchone():
                    c.execute(f"CREATE ROLE {role} LOGIN")
            c.execute("GRANT CREATE ON DATABASE gpuf_data TO data_app")
    else:
        if not (PG_BIN / "initdb").exists():
            pytest.skip(f"PostgreSQL 바이너리 없음: {PG_BIN}")
        tmp = Path(tempfile.mkdtemp(prefix="collector-pg-"))
        data, port = tmp / "data", _free_port()
        subprocess.run([PG_BIN / "initdb", "-D", data, "-U", "postgres", "-A", "trust", "--no-sync", "-E", "UTF8"],
                       check=True, capture_output=True)
        subprocess.run([PG_BIN / "pg_ctl", "-D", data, "-l", tmp / "log", "-w", "start",
                        "-o", f"-p {port} -k {tmp} -c listen_addresses=127.0.0.1 -c fsync=off"], check=True, capture_output=True)
        admin = f"host=127.0.0.1 port={port} user=postgres dbname=postgres"
        with psycopg.connect(admin, autocommit=True) as c:
            c.execute("CREATE ROLE data_app LOGIN")
            c.execute("CREATE DATABASE gpuf_data OWNER data_app")
            c.execute("CREATE ROLE grafana_ro LOGIN")
        base = f"host=127.0.0.1 port={port} dbname=gpuf_data"
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute("CREATE SCHEMA data")
        c.execute("GRANT USAGE ON SCHEMA data TO grafana_ro")
        c.execute((ROOT / "db" / "001_init.sql").read_text())   # 실제 적용한 스키마 그대로
    with psycopg.connect(f"{base} user=postgres", autocommit=True) as c:
        c.execute((ROOT / "db" / "002_roles.sql").read_text())
        c.execute((ROOT / "db" / "002_roles.sql").read_text())  # 두 번 실행해도 안전한지
    sql003 = (ROOT / "db" / "003_job_progress.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:   # 운영처럼 테이블 소유자로
        c.execute(sql003)
        c.execute(sql003)                                        # 다시 실행해도 안전한지
    with psycopg.connect(f"{base} user=postgres", autocommit=True) as c:
        c.execute((ROOT / "db" / "004_backend_role.sql").read_text())
        c.execute((ROOT / "db" / "004_backend_role.sql").read_text())
    sql005 = (ROOT / "db" / "005_progress_error.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:   # 004 다음, 표 주인으로
        c.execute(sql005)
        c.execute(sql005)                                        # 다시 실행해도 안전한지 (권한 유지 포함)
    sql006 = (ROOT / "db" / "006_incidents_skip_restart.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql006)
        c.execute(sql006)                                        # 다시 실행해도 안전한지
    sql007 = (ROOT / "db" / "007_incident_start.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql007)
        c.execute(sql007)                                        # 다시 실행해도 안전한지
    sql008 = (ROOT / "db" / "008_recovery_held_view.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql008)
        c.execute(sql008)                                        # 다시 실행해도 안전한지
    sql009 = (ROOT / "db" / "009_incident_window.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql009)
        c.execute(sql009)                                        # 다시 실행해도 안전한지
    sql010 = (ROOT / "db" / "010_incident_resume.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql010)
        c.execute(sql010)                                        # 다시 실행해도 안전한지
    sql011 = (ROOT / "db" / "011_incident_start_evidence.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql011)
        c.execute(sql011)                                        # 다시 실행해도 안전한지
    sql012 = (ROOT / "db" / "012_incident_job_match.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql012)
        c.execute(sql012)                                        # 다시 실행해도 안전한지
    sql013 = (ROOT / "db" / "013_incident_dedup.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql013)
        c.execute(sql013)                                        # 다시 실행해도 안전한지
    sql014 = (ROOT / "db" / "014_incident_stall_start.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql014)
        c.execute(sql014)                                        # 다시 실행해도 안전한지
    sql015 = (ROOT / "db" / "015_incident_phases.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql015)
        c.execute(sql015)                                        # 다시 실행해도 안전한지
    sql016 = (ROOT / "db" / "016_ui_incident_events.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql016)
        c.execute(sql016)
    sql017 = (ROOT / "db" / "017_job_timeline.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql017)
        c.execute(sql017)                                        # 다시 실행해도 안전한지
    sql018 = (ROOT / "db" / "018_incident_same_node_dedup.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql018)
        c.execute(sql018)                                        # 다시 실행해도 안전한지
    sql019 = (ROOT / "db" / "019_incident_next_injection_bound.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql019)
        c.execute(sql019)                                        # 다시 실행해도 안전한지
    sql020 = (ROOT / "db" / "020_ui_recovery_decision.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql020)
        c.execute(sql020)                                        # 다시 실행해도 안전한지
    sql021 = (ROOT / "db" / "021_recovery_hold_views.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql021)
        c.execute(sql021)                                        # 다시 실행해도 안전한지
    sql022 = (ROOT / "db" / "022_site_recovered_exclude.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql022)
        c.execute(sql022)                                        # 다시 실행해도 안전한지
    sql023 = (ROOT / "db" / "023_hold_contract_align.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql023)
        c.execute(sql023)                                        # 다시 실행해도 안전한지
    sql024 = (ROOT / "db" / "024_incident_evacuation_by_recovery_id.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql024)
        c.execute(sql024)                                        # 다시 실행해도 안전한지
    sql025 = (ROOT / "db" / "025_incident_injection_node_bound.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql025)
        c.execute(sql025)                                        # 다시 실행해도 안전한지
    sql026 = (ROOT / "db" / "026_incident_window_resume_end.sql").read_text()
    with psycopg.connect(f"{base} user=data_app", autocommit=True) as c:
        c.execute(sql026)
        c.execute(sql026)                                        # 다시 실행해도 안전한지
    yield {"owner": f"{base} user=data_app", "collector": f"{base} user=data_collector",
           "exporter": f"{base} user=postgres_exporter", "backend": f"{base} user=backend_ro",
           "grafana": f"{base} user=grafana_ro"}
    if tmp is not None:
        subprocess.run([PG_BIN / "pg_ctl", "-D", data, "-m", "immediate", "stop"], capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def conn(pg_dsn):
    """결과 확인용 소유자(data_app) 연결. 테이블을 비우고 시작한다."""
    c = psycopg.connect(pg_dsn["owner"], autocommit=True)
    c.execute("TRUNCATE data.events, data.event_rejects, data.results, data.checkpoints, data.job_runs, "
              "data.experiments, data.job_progress, data.injections, data.recovery_hold_state CASCADE")
    yield c
    c.close()


@pytest.fixture
def collector_conn(pg_dsn):
    """수집기가 쓰는 연결: data_collector 계정 (002_roles.sql 권한만). 권한이 빠지면 테스트가 실패한다."""
    c = psycopg.connect(pg_dsn["collector"])
    yield c
    c.close()


@dataclass
class FakeMsg:
    _value: bytes | None
    _topic: str = "job.lifecycle"
    _partition: int = 0
    _offset: int = 0
    _error: object = None

    def value(self): return self._value
    def topic(self): return self._topic
    def partition(self): return self._partition
    def offset(self): return self._offset
    def error(self): return self._error


_counter = {"off": 0}


def msg(type_: str, *, topic="job.lifecycle", event_id=None, occurred_at="2026-11-16T10:00:00.000Z",
        payload=None, raw: bytes | None = None, **env) -> FakeMsg:
    _counter["off"] += 1
    if raw is not None:
        return FakeMsg(raw, topic, 0, _counter["off"])
    body = {"event_id": event_id or f"ev-{_counter['off']}", "schema_version": 1, "type": type_,
            "occurred_at": occurred_at, "payload": payload or {}, **env}
    return FakeMsg(json.dumps(body).encode(), topic, 0, _counter["off"])


class FakeConsumer:
    def __init__(self, batches):
        self.batches = list(batches)
        self.commits = 0
        self.seeks = []

    def consume(self, num_messages, timeout):
        return self.batches.pop(0) if self.batches else []

    def commit(self, asynchronous=False):
        self.commits += 1

    def seek(self, tp):
        self.seeks.append((tp.topic, tp.partition, tp.offset))

    def close(self):
        pass
