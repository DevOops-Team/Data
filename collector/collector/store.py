"""데이터 DB 쓰기 (db/001_init.sql, 스키마 data).

파생 테이블에 필요한 필드가 없으면 파생만 건너뛴다(사건 원본은 events에 남아 나중에 SQL로 다시 뽑을 수 있음).
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from psycopg import Cursor
from psycopg.types.json import Jsonb

from .envelope import Event, RejectError, parse_ts

HOLD_STATE_TYPE = "recovery.state"      # GPU-379: events에 안 넣고 recovery_hold_state에 덮어씀 (db/021)

END_REASONS = {
    "job.completed": "completed", "job.failed": "failed", "job.fenced": "fenced",
    "job.stopped": "stopped", "job.cancelled": "cancelled",
}
JOB_TYPES = {"job.submitted", "job.started", "job.resumed", *END_REASONS}


class DeriveSkip(Exception):
    """파생에 필요한 필드가 없음. 사건은 저장하고 파생만 건너뜀."""


def insert_event(cur: Cursor, e: Event) -> bool:
    """새로 들어갔으면 True, 이미 있던 event_id면 False."""
    cur.execute(
        """INSERT INTO data.events (event_id, schema_version, type, topic, occurred_at, source, cluster, node,
                                    job_id, generation, payload, kafka_partition, kafka_offset)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
           ON CONFLICT (event_id) DO NOTHING RETURNING 1""",
        (e.event_id, e.schema_version, e.type, e.topic, e.occurred_at, e.source, e.cluster, e.node,
         e.job_id, e.generation, Jsonb(e.payload), e.kafka_partition, e.kafka_offset),
    )
    return cur.fetchone() is not None


def upsert_hold_state(cur: Cursor, e: Event) -> bool:
    """recovery.state (컨트롤러 HOLD 상태 스냅샷, 30초마다) → data.recovery_hold_state 1행 (GPU-379, db/021).

    Backend hold-kafka-contract.md: 큰 stateVersion이 이긴다. 같은 버전이면 observedAt이 더 새로울 때 그 칸만 바꾸고
    스냅샷 내용은 그대로 둔다. 옛 버전 · 재전송은 아무것도 안 바뀐다. 반영했으면 True.
    필수 칸이 없거나 틀리면 RejectError (→ event_rejects)."""
    p = e.payload
    sid, ver = p.get("sourceEventId"), p.get("stateVersion")
    if not isinstance(sid, str) or not sid:
        raise RejectError("recovery.state: sourceEventId 없음")
    if type(ver) is not int or ver < 1:
        raise RejectError("recovery.state: stateVersion이 양의 정수가 아님")
    observed = parse_ts(p.get("observedAt"), "recovery.state observedAt")
    cur.execute(
        """INSERT INTO data.recovery_hold_state AS t (source_event_id, state_version, observed_at, snapshot, event_id)
           VALUES (%(sid)s, %(ver)s, %(obs)s, %(snap)s, %(eid)s)
           ON CONFLICT (source_event_id) DO UPDATE SET
             snapshot      = CASE WHEN EXCLUDED.state_version > t.state_version THEN EXCLUDED.snapshot
                                  ELSE jsonb_set(t.snapshot, '{observedAt}', EXCLUDED.snapshot->'observedAt') END,
             state_version = EXCLUDED.state_version,
             observed_at   = EXCLUDED.observed_at,
             event_id      = EXCLUDED.event_id,
             updated_at    = now()
           WHERE EXCLUDED.state_version > t.state_version
              OR (EXCLUDED.state_version = t.state_version AND EXCLUDED.observed_at > t.observed_at)
           RETURNING 1""",
        {"sid": sid, "ver": ver, "obs": observed, "snap": Jsonb(p), "eid": e.event_id},
    )
    return cur.fetchone() is not None


def insert_reject(cur: Cursor, topic: str, partition: int, offset: int, error: str, raw: bytes | None) -> None:
    cur.execute(
        """INSERT INTO data.event_rejects (topic, kafka_partition, kafka_offset, error, raw)
           VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
        (topic, partition, offset, error[:1000], raw or b""),
    )


def derive(cur: Cursor, e: Event) -> str | None:
    """파생 테이블 갱신. 갱신한 테이블 이름(없으면 None)."""
    t = e.type
    if (e.topic == "gpu.fault" and t == "fault.detected"
            and e.payload.get("category") == "app" and e.payload.get("suggested_action") == "refuse"):
        if not e.job_id or e.generation is None or e.generation < 1:
            raise DeriveSkip("app/refuse 사건에 job_id · 양수 generation 없음")
        p = e.payload
        raw = p.get("raw") if isinstance(p.get("raw"), dict) else {}
        cur.execute("""INSERT INTO data.training_refusals
            (event_id,job_id,generation,occurred_at,reason_code,message,recovery_id)
            VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(event_id) DO NOTHING""",
            (e.event_id,e.job_id,e.generation,e.occurred_at,
             str(p.get("reason_code") or p.get("reason") or "app/refuse"),
             str(p.get("message") or raw.get("log_line") or p.get("reason") or "자동 복구가 거절되었습니다.")[:2000],
             str(p.get("recovery_id") or p.get("request_id") or "")))
        return "training_refusals"
    if t == "experiment.started":
        _experiment_started(cur, e)
        return "experiments"
    if t == "experiment.ended":
        _experiment_ended(cur, e)
        return "experiments"
    if t == "checkpoint.approved":
        _checkpoint_approved(cur, e)
        return "checkpoints"
    if t in JOB_TYPES:
        _job_run(cur, e)
        # 학습 화면 타임라인 (GPU-368): 보여 줄 사건인지와 저장은 db/017의 data.job_timeline_add 한 곳에서 정한다
        cur.execute("SELECT data.job_timeline_add(%s)", (e.event_id,))
        return "job_runs"
    if t == "job.progress":
        _job_progress(cur, e)
        return "job_progress"
    return None


def _req(p: dict[str, Any], *keys: str) -> None:
    missing = [k for k in keys if p.get(k) in (None, "")]
    if missing:
        raise DeriveSkip(f"payload에 {', '.join(missing)} 없음")


# ---------- experiments ----------
def _experiment_started(cur: Cursor, e: Event) -> None:
    p = e.payload
    _req(p, "exp_id", "scenario", "policy", "spare_enabled")
    cur.execute(
        """INSERT INTO data.experiments (exp_id, name, scenario, policy, fault_type, spare_enabled,
                                         checkpoint_every_steps, conditions, started_at, note)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
           ON CONFLICT (exp_id) DO UPDATE SET
             name = EXCLUDED.name, scenario = EXCLUDED.scenario, policy = EXCLUDED.policy,
             fault_type = EXCLUDED.fault_type, spare_enabled = EXCLUDED.spare_enabled,
             checkpoint_every_steps = EXCLUDED.checkpoint_every_steps, conditions = EXCLUDED.conditions,
             started_at = COALESCE(data.experiments.started_at, EXCLUDED.started_at)""",
        (p["exp_id"], p.get("name") or p["exp_id"], p["scenario"], p["policy"], p.get("fault_type"),
         bool(p["spare_enabled"]), p.get("checkpoint_every_steps"), Jsonb(p.get("conditions") or {}),
         e.occurred_at, p.get("note")),
    )
    # 실험보다 먼저 도착한 job.submitted가 있으면 exp_id 연결 (토픽이 달라 순서 보장 없음).
    # 실험은 작업 전체에 걸리므로 그 작업의 모든 세대(복구로 생긴 세대 포함)에 연결한다.
    cur.execute(
        """UPDATE data.job_runs jr SET exp_id = %s
           FROM data.events ev
           WHERE ev.type = 'job.submitted' AND ev.payload->>'exp_id' = %s
             AND jr.job_id = ev.job_id AND jr.exp_id IS NULL""",
        (p["exp_id"], p["exp_id"]),
    )


def _experiment_ended(cur: Cursor, e: Event) -> None:
    _req(e.payload, "exp_id")
    cur.execute("UPDATE data.experiments SET ended_at = %s WHERE exp_id = %s",
                (e.occurred_at, e.payload["exp_id"]))
    if cur.rowcount == 0:
        raise DeriveSkip(f"experiments에 {e.payload['exp_id']} 없음 (experiment.started 먼저 필요)")


# ---------- job_progress (GPU-141) ----------
def _job_progress(cur: Cursor, e: Event) -> None:
    """작업당 최신 1행. 순서가 뒤바뀌어 도착해도 (세대, 시각)이 더 새로울 때만 덮어쓴다."""
    p = e.payload
    _req(p, "step")
    if not e.job_id or e.generation is None:
        raise DeriveSkip("job_id · generation 없음")
    cur.execute(
        """INSERT INTO data.job_progress (job_id, generation, status, step, total_steps, loss, last_checkpoint_step,
                                          checkpoint_every_steps, step_seconds, cluster, event_id, updated_at, error)
           VALUES (%(job)s, %(gen)s, %(status)s, %(step)s, %(total)s, %(loss)s, %(lck)s, %(every)s, %(sec)s,
                   %(cluster)s, %(eid)s, %(at)s, %(err)s)
           ON CONFLICT (job_id) DO UPDATE SET
             generation = EXCLUDED.generation, status = EXCLUDED.status, step = EXCLUDED.step,
             total_steps = COALESCE(EXCLUDED.total_steps, data.job_progress.total_steps),
             loss = EXCLUDED.loss,
             last_checkpoint_step = COALESCE(EXCLUDED.last_checkpoint_step, data.job_progress.last_checkpoint_step),
             checkpoint_every_steps = COALESCE(EXCLUDED.checkpoint_every_steps, data.job_progress.checkpoint_every_steps),
             step_seconds = COALESCE(EXCLUDED.step_seconds, data.job_progress.step_seconds),
             cluster = COALESCE(EXCLUDED.cluster, data.job_progress.cluster),
             event_id = EXCLUDED.event_id, updated_at = EXCLUDED.updated_at,
             error = EXCLUDED.error                       -- 최신 사건 기준 (새 세대 · 정상 진행이면 비워짐)
           WHERE (EXCLUDED.generation, EXCLUDED.updated_at, EXCLUDED.step)
                 >= (data.job_progress.generation, data.job_progress.updated_at, data.job_progress.step)""",
        {"job": e.job_id, "gen": e.generation, "status": p.get("status"), "step": int(p["step"]),
         "total": p.get("total_steps"), "loss": p.get("loss"), "lck": p.get("last_checkpoint_step"),
         "every": p.get("checkpoint_every_steps"), "sec": p.get("step_seconds"),
         "cluster": e.cluster or p.get("cluster"), "eid": e.event_id, "at": e.occurred_at,
         "err": (str(p["error"])[:500] if p.get("error") else None)},
    )


# ---------- checkpoints ----------
def _ts(p: dict[str, Any], key: str, default: datetime) -> datetime:
    return parse_ts(p[key], key) if p.get(key) else default


def _checkpoint_approved(cur: Cursor, e: Event) -> None:
    p = e.payload
    _req(p, "step", "format", "world_size", "manifest_key", "file_count", "size_bytes", "config_sha256")
    gen = e.generation if e.generation is not None else p.get("generation")
    if not e.job_id or gen is None:
        raise DeriveSkip("job_id · generation 없음")
    cur.execute(
        """INSERT INTO data.checkpoints (job_id, generation, step, format, world_size, manifest_key, file_count,
                                         size_bytes, config_sha256, image_digest, save_ms, upload_ms, saved_at, approved_at)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
           ON CONFLICT (job_id, generation, step) DO NOTHING""",
        (e.job_id, int(gen), int(p["step"]), p["format"], int(p["world_size"]), p["manifest_key"],
         int(p["file_count"]), int(p["size_bytes"]), p["config_sha256"], p.get("image_digest"),
         p.get("save_ms"), p.get("upload_ms"), _ts(p, "saved_at", e.occurred_at), _ts(p, "approved_at", e.occurred_at)),
    )


# ---------- job_runs ----------
def _job_run(cur: Cursor, e: Event) -> None:
    if not e.job_id or e.generation is None:
        raise DeriveSkip("job_id · generation 없음")
    p, t = e.payload, e.type
    submitted = t == "job.submitted"
    started = t in ("job.started", "job.resumed")
    end_reason = END_REASONS.get(t)
    # 새 세대 줄은 같은 작업의 바로 이전 세대에서 exp_id · gpus · strategy · config · image를 이어받는다.
    # 복구 재제출은 JobSet 템플릿 6절의 값(이름 · 큐 · 세대 · 클러스터 등)만 바뀌고 나머지는 같기 때문.
    # queue · cluster는 복구 때 바뀌므로 이어받지 않는다.
    cur.execute(
        """INSERT INTO data.job_runs (job_id, generation, exp_id, jobset_name, cluster, queue, gpus, strategy,
                                      config_sha256, image_digest, submitted_at, started_at, ended_at, end_reason)
           SELECT %(job_id)s, %(gen)s,
                  COALESCE((SELECT exp_id FROM data.experiments WHERE exp_id = %(exp_id)s), prev.exp_id),
                  COALESCE(%(jobset)s, %(jobset_default)s), %(cluster)s, %(queue)s,
                  COALESCE(%(gpus)s, prev.gpus, 0), COALESCE(%(strategy)s, prev.strategy, 'unknown'),
                  COALESCE(%(cfg)s, prev.config_sha256), COALESCE(%(img)s, prev.image_digest),
                  %(submitted_at)s, %(started_at)s, %(ended_at)s, %(end_reason)s
           FROM (SELECT 1) AS one
           LEFT JOIN LATERAL (
             SELECT exp_id, gpus, strategy, config_sha256, image_digest FROM data.job_runs
             WHERE job_id = %(job_id)s AND generation < %(gen)s
             ORDER BY generation DESC LIMIT 1) AS prev ON true
           ON CONFLICT (job_id, generation) DO UPDATE SET
             exp_id        = COALESCE(data.job_runs.exp_id, EXCLUDED.exp_id),
             jobset_name   = COALESCE(%(jobset)s, data.job_runs.jobset_name),
             cluster       = COALESCE(%(cluster)s, data.job_runs.cluster),
             queue         = COALESCE(%(queue)s, data.job_runs.queue),
             gpus          = COALESCE(%(gpus)s, data.job_runs.gpus),
             strategy      = COALESCE(%(strategy)s, data.job_runs.strategy),
             config_sha256 = COALESCE(%(cfg)s, data.job_runs.config_sha256),
             image_digest  = COALESCE(%(img)s, data.job_runs.image_digest),
             submitted_at  = COALESCE(data.job_runs.submitted_at, %(submitted_at)s),
             started_at    = COALESCE(data.job_runs.started_at, %(started_at)s),
             ended_at      = COALESCE(%(ended_at)s, data.job_runs.ended_at),
             end_reason    = COALESCE(%(end_reason)s, data.job_runs.end_reason)""",
        {
            "job_id": e.job_id, "gen": e.generation, "exp_id": p.get("exp_id"),
            "jobset": p.get("jobset_name"), "jobset_default": f"job-{e.job_id}-g{e.generation:04d}",
            "cluster": e.cluster or p.get("cluster"), "queue": p.get("queue"),
            "gpus": p.get("gpus"), "strategy": p.get("strategy"),
            "cfg": p.get("config_sha256"), "img": p.get("image_digest"),
            "submitted_at": e.occurred_at if submitted else None,
            "started_at": e.occurred_at if started else None,
            "ended_at": e.occurred_at if end_reason else None,
            "end_reason": end_reason,
        },
    )
