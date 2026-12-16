"""ckpt-init 시작 진단 (GPU-433).

12/15 시험에서 새 세대 Pod의 ckpt-init이 첫 로그(init.owner_claimed) 전에 52~60초 아무 기록 없이 멈췄다.
그 사이에 하는 일은 DynamoDB 요청 2번(get_item · claim_owner)뿐인데, 성공 전에는 로그가 없어 DNS · 첫 연결 · 조용한
재시도 중 어디서 시간이 쓰였는지 가를 수 없었다. 여기서 남기는 것:

- init.started: 컨테이너 시작 직후 (job · 세대 · rank · 노드 · Pod)
- init.dns: DynamoDB 주소 이름 풀이 시간 (별도 스레드, init을 막거나 실패시키지 않음)
- init.ddb_call: DynamoDB 요청 한 번마다 요청 이름 · 걸린 시간 · 시도 번호 · 성공 여부 · 오류 종류
- init.ddb_retry: 우리 재시도(RetryPolicy) 직전 오류 종류 · 시도 번호 · 시작부터 경과 · 다음 대기
- init.boto_retry: boto 자체 재시도 (botocore.retries 로그를 한 줄 JSON으로)

DynamoDB 클라이언트 제한 (기본 연결 · 응답 60초 → 5초 · 10초, boto 재시도 standard 3회). 환경 변수로 바꿀 수 있다:
CKPT_INIT_DDB_CONNECT_TIMEOUT · CKPT_INIT_DDB_READ_TIMEOUT · CKPT_INIT_DDB_MAX_ATTEMPTS.
우리 재시도(3회, 5 → 10 → 20초)는 그대로라 최악에도 약 3 × (5 + 10) × 3 + 15 ≈ 150초로 다운로드 제한(600초) 안이다.
"""
from __future__ import annotations

import logging
import os
import socket
import threading
import time
from typing import Callable, TypeVar
from urllib.parse import urlparse

from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError
from botocore.exceptions import ConnectTimeoutError, EndpointConnectionError, ReadTimeoutError

from .log import log
from .retry import RetryPolicy

T = TypeVar("T")

DEFAULT_CONNECT_TIMEOUT, DEFAULT_READ_TIMEOUT, DEFAULT_MAX_ATTEMPTS = 5.0, 10.0, 3
ACCESS_DENIED_CODES = {"AccessDenied", "AccessDeniedException", "UnrecognizedClientException",
                       "ExpiredTokenException", "InvalidSignatureException"}


def _env_num(name: str, default, cast):
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        v = cast(raw)
    except ValueError:
        log("init.bad_env", name=name, value=raw, default=default)
        return default
    return v if v > 0 else default


def ddb_client_config() -> BotoConfig:
    """ckpt-init의 DynamoDB 클라이언트 설정 (기본 60초 제한 대신 짧게)."""
    return BotoConfig(
        connect_timeout=_env_num("CKPT_INIT_DDB_CONNECT_TIMEOUT", DEFAULT_CONNECT_TIMEOUT, float),
        read_timeout=_env_num("CKPT_INIT_DDB_READ_TIMEOUT", DEFAULT_READ_TIMEOUT, float),
        retries={"max_attempts": _env_num("CKPT_INIT_DDB_MAX_ATTEMPTS", DEFAULT_MAX_ATTEMPTS, int), "mode": "standard"},
    )


def classify_error(e: BaseException) -> str:
    """오류 종류: dns · endpoint_connection · connect_timeout · read_timeout · access_denied · other."""
    seen: set[int] = set()
    cur: BaseException | None = e
    while cur is not None and id(cur) not in seen:   # 원인 사슬에 이름 풀이 실패가 숨어 있을 수 있다
        seen.add(id(cur))
        if isinstance(cur, socket.gaierror):
            return "dns"
        cur = cur.__cause__ or cur.__context__
    if isinstance(e, ConnectTimeoutError):
        return "connect_timeout"
    if isinstance(e, ReadTimeoutError):
        return "read_timeout"
    if isinstance(e, EndpointConnectionError):
        text = str(e).lower()
        if "name or service not known" in text or "nodename nor servname" in text or "temporary failure in name" in text:
            return "dns"
        return "endpoint_connection"
    if isinstance(e, ClientError) and e.response.get("Error", {}).get("Code") in ACCESS_DENIED_CODES:
        return "access_denied"
    if isinstance(e, socket.timeout):
        return "connect_timeout"
    return "other"


def log_started(cfg) -> None:
    log("init.started", job_id=cfg.job_id, gen=cfg.generation, rank=cfg.rank, cluster=cfg.cluster,
        node=os.environ.get("NODE_NAME") or None, pod=os.environ.get("POD_NAME") or os.environ.get("HOSTNAME") or None)


def probe_dns(host: str | None, port: int = 443, *, resolver=socket.getaddrinfo) -> dict:
    """이름 풀이 시간을 재서 init.dns로 남긴다. 어떤 경우에도 예외를 내지 않는다."""
    out: dict = {"host": host}
    try:
        if not host:
            out.update(ok=False, error="no_host")
        else:
            t = time.monotonic()
            try:
                addrs = resolver(host, port, proto=socket.IPPROTO_TCP)
                out.update(ok=True, addrs=len(addrs))
            except Exception as e:  # noqa: BLE001
                out.update(ok=False, error=type(e).__name__, detail=str(e)[:200])
            out["duration_ms"] = round((time.monotonic() - t) * 1000)
        log("init.dns", **out)
    except Exception:  # noqa: BLE001 — 진단이 init을 실패시키면 안 된다
        pass
    return out


def endpoint_host(client) -> str | None:
    try:
        return urlparse(client.meta.endpoint_url).hostname
    except Exception:  # noqa: BLE001
        return None


def start_dns_probe(client) -> threading.Thread | None:
    """별도 스레드에서 probe_dns. 이름 풀이가 오래 걸려도 init을 기다리게 하지 않는다."""
    try:
        th = threading.Thread(target=probe_dns, args=(endpoint_host(client),), name="init-dns", daemon=True)
        th.start()
        return th
    except Exception:  # noqa: BLE001
        return None


class _BotoRetryHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            if "retry" in msg.lower():
                log("init.boto_retry", message=msg[:300])
        except Exception:  # noqa: BLE001
            pass


def enable_boto_retry_log() -> None:
    """boto 자체 재시도도 한 줄 JSON으로 (재시도가 날 때만 찍힘)."""
    h = _BotoRetryHandler()
    for name in ("botocore.retries.standard", "botocore.retryhandler"):
        lg = logging.getLogger(name)
        if not any(isinstance(x, _BotoRetryHandler) for x in lg.handlers):
            lg.addHandler(h)
        lg.setLevel(logging.DEBUG)
        lg.propagate = False


def ddb_call(op: str, fn: Callable[[], T], policy: RetryPolicy, t0: float | None = None) -> T:
    """policy.call(fn)과 같되, 시도마다 init.ddb_call, 우리 재시도 직전 init.ddb_retry를 남긴다."""
    t0 = time.monotonic() if t0 is None else t0
    attempt = {"n": 0}

    def once() -> T:
        attempt["n"] += 1
        t = time.monotonic()
        try:
            r = fn()
        except BaseException as e:
            log("init.ddb_call", op=op, attempt=attempt["n"], ok=False, error_class=classify_error(e),
                error=type(e).__name__, duration_ms=round((time.monotonic() - t) * 1000))
            raise
        log("init.ddb_call", op=op, attempt=attempt["n"], ok=True, duration_ms=round((time.monotonic() - t) * 1000))
        return r

    def on_retry(n: int, e: BaseException) -> None:
        backoff = policy.backoff[min(n - 1, len(policy.backoff) - 1)] if policy.backoff else 0
        log("init.ddb_retry", op=op, attempt=n, error_class=classify_error(e), error=repr(e)[:300],
            elapsed_s=round(time.monotonic() - t0, 1), next_backoff_s=backoff)

    return policy.call(once, on_retry=on_retry)
