"""ckpt-init 시작 진단 (GPU-433): 오류 종류 · 클라이언트 제한 · DNS 측정 · 시도별 로그."""
import json
import socket

import pytest
from botocore.exceptions import ClientError, ConnectTimeoutError, EndpointConnectionError, ReadTimeoutError

from ckpt import init_diag
from ckpt.retry import no_wait


def _logs(capsys) -> list[dict]:
    return [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]


def _client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "x"}, "ResponseMetadata": {"HTTPStatusCode": 400}}, "GetItem")


@pytest.mark.parametrize("err, kind", [
    (ConnectTimeoutError(endpoint_url="https://dynamodb.us-east-2.amazonaws.com"), "connect_timeout"),
    (ReadTimeoutError(endpoint_url="https://dynamodb.us-east-2.amazonaws.com"), "read_timeout"),
    (EndpointConnectionError(endpoint_url="https://dynamodb.us-east-2.amazonaws.com"), "endpoint_connection"),
    (_client_error("AccessDeniedException"), "access_denied"),
    (_client_error("ThrottlingException"), "other"),
    (ValueError("x"), "other"),
])
def test_classify(err, kind):
    assert init_diag.classify_error(err) == kind


def test_classify_dns_in_cause_chain():
    try:
        try:
            raise socket.gaierror(-2, "Name or service not known")
        except socket.gaierror as g:
            raise EndpointConnectionError(endpoint_url="https://dynamodb.us-east-2.amazonaws.com") from g
    except EndpointConnectionError as e:
        assert init_diag.classify_error(e) == "dns"


def test_client_config_defaults(monkeypatch):
    for k in ("CKPT_INIT_DDB_CONNECT_TIMEOUT", "CKPT_INIT_DDB_READ_TIMEOUT", "CKPT_INIT_DDB_MAX_ATTEMPTS"):
        monkeypatch.delenv(k, raising=False)
    c = init_diag.ddb_client_config()
    assert (c.connect_timeout, c.read_timeout) == (5.0, 10.0)
    assert c.retries == {"max_attempts": 3, "mode": "standard"}


def test_client_config_env_override(monkeypatch):
    monkeypatch.setenv("CKPT_INIT_DDB_CONNECT_TIMEOUT", "2.5")
    monkeypatch.setenv("CKPT_INIT_DDB_READ_TIMEOUT", "20")
    monkeypatch.setenv("CKPT_INIT_DDB_MAX_ATTEMPTS", "5")
    c = init_diag.ddb_client_config()
    assert (c.connect_timeout, c.read_timeout, c.retries["max_attempts"]) == (2.5, 20.0, 5)


def test_client_config_bad_env_falls_back(monkeypatch, capsys):
    monkeypatch.setenv("CKPT_INIT_DDB_CONNECT_TIMEOUT", "abc")
    monkeypatch.setenv("CKPT_INIT_DDB_READ_TIMEOUT", "-1")
    c = init_diag.ddb_client_config()
    assert (c.connect_timeout, c.read_timeout) == (5.0, 10.0)
    assert any(r["event"] == "init.bad_env" for r in _logs(capsys))


def test_probe_dns_ok(capsys):
    out = init_diag.probe_dns("dynamodb.example", resolver=lambda *a, **k: [("a",), ("b",)])
    assert out["ok"] is True and out["addrs"] == 2 and out["duration_ms"] >= 0
    assert [r for r in _logs(capsys) if r["event"] == "init.dns"][0]["host"] == "dynamodb.example"


def test_probe_dns_never_raises(capsys):
    def boom(*a, **k):
        raise socket.gaierror(-3, "Temporary failure in name resolution")
    out = init_diag.probe_dns("dynamodb.example", resolver=boom)
    assert out["ok"] is False and out["error"] == "gaierror"
    assert init_diag.probe_dns(None)["error"] == "no_host"



def test_start_dns_probe_bad_client_does_not_raise(capsys):
    th = init_diag.start_dns_probe(object())   # meta 없음 → host None
    th.join(2)
    assert [r for r in _logs(capsys) if r["event"] == "init.dns"][0]["error"] == "no_host"


def test_ddb_call_logs_attempts_and_retry(capsys):
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectTimeoutError(endpoint_url="https://dynamodb.us-east-2.amazonaws.com")
        return "item"

    assert init_diag.ddb_call("get_item", fn, no_wait(attempts=3)) == "item"
    logs = _logs(capsys)
    call_logs = [r for r in logs if r["event"] == "init.ddb_call"]
    assert [(r["attempt"], r["ok"]) for r in call_logs] == [(1, False), (2, False), (3, True)]
    assert call_logs[0]["error_class"] == "connect_timeout" and call_logs[0]["op"] == "get_item"
    retries = [r for r in logs if r["event"] == "init.ddb_retry"]
    assert [r["attempt"] for r in retries] == [1, 2]
    assert all(r["error_class"] == "connect_timeout" and "elapsed_s" in r and "next_backoff_s" in r for r in retries)


def test_ddb_call_non_transient_raises_once(capsys):
    def fn():
        raise _client_error("AccessDeniedException")
    with pytest.raises(ClientError):
        init_diag.ddb_call("claim_owner", fn, no_wait(attempts=3))
    logs = _logs(capsys)
    assert [r["error_class"] for r in logs if r["event"] == "init.ddb_call"] == ["access_denied"]
    assert not [r for r in logs if r["event"] == "init.ddb_retry"]


def test_boto_retry_log(capsys):
    import logging
    init_diag.enable_boto_retry_log()
    init_diag.enable_boto_retry_log()   # 두 번 불러도 한 줄만
    logging.getLogger("botocore.retries.standard").debug("Retry needed, retrying request after delay of: %s", 0.5)
    logging.getLogger("botocore.retries.standard").debug("Not retrying request.")
    logs = [r for r in _logs(capsys) if r["event"] == "init.boto_retry"]
    assert len(logs) == 2 and "0.5" in logs[0]["message"]
