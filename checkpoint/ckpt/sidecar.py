"""ckpt-sidecar: 학습 컨테이너 옆에서 계속 도는 보조 컨테이너 (규약 6 · 9 · 10절).

한 번의 tick()에서 하는 일
1. CKPT_DIR의 step-XXXXXXXX.done 중 아직 안 올린 것 처리
   - DynamoDB 세대 · owner 확인 → 다르면 STOP
   - 내 rank 파일 업로드 + ranks/rank-NNNN.json
   - rank 0: rank 목록이 WORLD_SIZE개 모이면 manifest 작성 → 조건부 승인
   - 승인되면 Kafka job.lifecycle에 checkpoint.approved 발행 (최선 노력, events.py)
2. 승인된 step은 로컬에 .approved 생성 (rank 0 외에는 DynamoDB를 보고 확인)
3. 오래된 로컬 step 정리 (최근 KEEP_LOCAL개 + 현재 승인본은 유지)
4. rank 0: 하트비트 (HEARTBEAT_SECONDS 간격)
5. rank 0: 학습 진행률(PROGRESS_FILE)이 바뀌었으면 Kafka job.progress 발행 (progress.py, GPU-141)
"""
from __future__ import annotations

import os
import signal
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import events, layout
from .config import Config
from .evidence import RecoveryEvidence
from .fencing import ApproveResult, FencingTable, now_iso
from .log import log
from .progress import ProgressReporter
from .retry import is_transient
from .storage import Store



class Sidecar:
    def __init__(self, cfg: Config, fencing: FencingTable, store: Store, *,
                 rank_wait_seconds: float | None = None, keep_local: int | None = None,
                 heartbeat_seconds: float | None = None, image_digest: str | None = None,
                 publisher: events.Publisher | None = None, progress: ProgressReporter | None = None,
                 approve_blocked_warn_seconds: float | None = None, evidence: RecoveryEvidence | None = None):
        self.cfg, self.fencing, self.store = cfg, fencing, store
        self.evidence = evidence   # 복구 재개 증거 (rank 0, GPU-254)
        self.publisher = publisher or events.NullPublisher()
        self.progress = progress
        self.lifecycle_topic = os.environ.get("KAFKA_TOPIC_LIFECYCLE", "job.lifecycle")
        self._upload_ms: dict[int, int] = {}
        self.rank_wait = rank_wait_seconds if rank_wait_seconds is not None else float(os.environ.get("RANK_WAIT_SECONDS", "300"))
        self.keep_local = keep_local if keep_local is not None else int(os.environ.get("KEEP_LOCAL", "2"))
        self.hb_every = heartbeat_seconds if heartbeat_seconds is not None else float(os.environ.get("HEARTBEAT_SECONDS", "10"))
        self.image_digest = image_digest or os.environ.get("IMAGE_DIGEST")
        self._last_hb = 0.0
        self._waiting_since: dict[int, float] = {}
        # 복구 중(RECOVERING)으로 승인이 막힌 시간 (GPU-228). 복구가 중간 단계에서 HOLD로 멈추면 계속 막힌다
        self.blocked_warn = (approve_blocked_warn_seconds if approve_blocked_warn_seconds is not None
                             else float(os.environ.get("APPROVE_BLOCKED_WARN_SECONDS", "600")))
        self._recovering_since: float | None = None
        self._blocked_warned_at: float | None = None
        self.stopped = False
        self.stop_reason: str | None = None

    # ---------- 공통 ----------
    def _uploaded_marker(self, step: int) -> Path:
        return self.cfg.ckpt_dir / f"{layout.step_name(step)}.uploaded"

    @property
    def fence_stopped(self) -> bool:
        """세대 · owner 불일치로 STOP (사용자 중단 · 항목 없음은 아님) → 자기 펜싱 기록 대상 (GPU-257)"""
        return self.stop_reason in FENCE_STOP_REASONS

    def record_self_fence(self, tries: int = 3, wait: float = 1.0) -> str | None:
        """trainer가 끝난 뒤(SIGTERM) 모든 Pod가 호출. 내 STOP 이유와 상관없이 시도한다 — rank 0이 아닌 사이드카는
        하트비트를 안 해서 펜싱을 모른 채 trainer(all_reduce로 같이 멈춤)만 끝날 수 있다 (11/23 EKS 시험).
        진짜 펜싱인지는 DynamoDB 조건 generation > 내 세대가 판단: 정상 완료 · 사용자 중단 · 항목 없음은 skipped.
        연결 오류는 짧게 재시도."""
        index = pod_index(self.cfg)
        pod = pod_identity()
        for i in range(tries):
            try:
                res = self.fencing.record_self_fence(self.cfg.job_id, self.cfg.generation, self.cfg.cluster,
                                                     self.cfg.world_size, index, pod)
                log("sidecar.self_fence", result=res, generation=self.cfg.generation, pod_index=index,
                    reason=self.stop_reason, **{f"pod_{k}": v for k, v in pod.items()})
                return res
            except Exception as e:  # noqa: BLE001
                log("sidecar.self_fence_error", error=repr(e), attempt=i + 1)
                if i + 1 < tries:
                    time.sleep(wait)
        return None

    def stop(self, reason: str, **fields) -> None:
        if not self.stopped:
            self.stop_reason = reason
            self.cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)
            layout.stop_file(self.cfg.ckpt_dir).write_text(reason + "\n")
            log("sidecar.stop", reason=reason, **fields)
        self.stopped = True

    def _fenced(self) -> bool:
        item = self.fencing.get(self.cfg.job_id)
        if item is None:
            self.stop("no_item")
            return True
        if item.generation != self.cfg.generation or item.owner != self.cfg.cluster:
            self.stop("generation_or_owner_mismatch", ddb_gen=item.generation, my_gen=self.cfg.generation,
                      owner=item.owner, me=self.cfg.cluster)
            return True
        return False

    def done_steps(self) -> list[int]:
        if not self.cfg.ckpt_dir.exists():
            return []
        steps = [s for p in self.cfg.ckpt_dir.iterdir() if (s := layout.parse_done(p.name)) is not None]
        return sorted(steps)

    # ---------- 1. 업로드 · 승인 ----------
    def process_step(self, step: int) -> None:
        cfg = self.cfg
        # 이미 승인된 step은 올리지 않음. init이 재개용으로 받은 승인본(.done · .approved)을
        # 새 세대 경로로 다시 올리지 않게 함 (11/10 실제 AWS 1단계에서 rank당 134MB 재업로드 확인)
        if layout.approved_marker(cfg.ckpt_dir, step).exists():
            return
        if not self._uploaded_marker(step).exists():
            if self._fenced():  # 업로드 전 펜싱 (규약 9절)
                return
            step_dir = layout.local_step_dir(cfg.ckpt_dir, step)
            t0 = time.monotonic()
            try:
                entries = self.store.upload_rank(cfg.job_id, cfg.generation, step, cfg.rank, step_dir)
            except Exception as e:  # noqa: BLE001
                if not is_transient(e):
                    raise
                # 파일 단위 재시도(3회)까지 실패 → 이 step은 승인하지 않음. 이전 승인본 유지, 다음 저장 때 다시
                self._uploaded_marker(step).with_suffix(".abandoned").touch()
                log("sidecar.upload_failed", step=step, rank=cfg.rank, error=repr(e))
                return
            self._uploaded_marker(step).touch()
            self._upload_ms[step] = int((time.monotonic() - t0) * 1000)
            log("sidecar.uploaded", step=step, rank=cfg.rank, files=len(entries),
                bytes=sum(e.size_bytes for e in entries), upload_ms=self._upload_ms[step])

        if layout.approved_marker(cfg.ckpt_dir, step).exists():
            return
        if cfg.rank == 0:
            self._approve_as_rank0(step)
        else:
            self._mark_if_approved(step)

    def _approve_as_rank0(self, step: int) -> None:
        cfg = self.cfg
        lists = self.store.rank_lists(cfg.job_id, cfg.generation, step, cfg.world_size)
        if lists is None:
            first = self._waiting_since.setdefault(step, time.monotonic())
            if time.monotonic() - first > self.rank_wait:
                log("sidecar.rank_wait_timeout", step=step, waited_s=int(time.monotonic() - first))  # 승인 안 함
                self._uploaded_marker(step).with_suffix(".abandoned").touch()
            return
        self._waiting_since.pop(step, None)
        try:
            manifest = self.store.build_and_put_manifest(cfg.job_id, cfg.generation, step, cfg.world_size,
                                                         cfg.checkpoint_format, cfg.config_sha256, self.image_digest,
                                                         lists)
        except ValueError as e:
            log("sidecar.verify_failed", step=step, error=str(e))  # 승인 안 함, 이전 승인본 유지
            return
        res = self.fencing.approve(cfg.job_id, cfg.generation, cfg.cluster, step)
        log("sidecar.approve", step=step, result=res.value)
        if res in (ApproveResult.OK, ApproveResult.ALREADY):
            self._clear_recovering(step)
            layout.approved_marker(cfg.ckpt_dir, step).touch()
            self._publish_approved(step, manifest)
        elif res in (ApproveResult.FENCED, ApproveResult.NO_ITEM):
            self.stop("approve_" + res.value, step=step)
        elif res is ApproveResult.RECOVERING:
            self._note_recovering(step)   # 다음 tick에 다시 시도, 오래 막히면 로그
        # STALE: 늦은 요청이라 건너뜀

    def _note_recovering(self, step: int, now: float | None = None) -> None:
        """RECOVERING이 이어진 시간이 기준을 넘으면 sidecar.approve_blocked (이후 같은 간격마다 반복).
        Loki에서 이 로그로 알림을 걸 수 있다. 원인(HOLD 사유)은 복구 컨트롤러 기록과 job_id · generation으로 묶는다."""
        now = time.monotonic() if now is None else now
        if self._recovering_since is None:
            self._recovering_since = now
        blocked = now - self._recovering_since
        if blocked < self.blocked_warn:
            return
        if self._blocked_warned_at is not None and now - self._blocked_warned_at < self.blocked_warn:
            return
        self._blocked_warned_at = now
        try:
            item = self.fencing.get(self.cfg.job_id)
        except Exception as e:  # noqa: BLE001 — 알림용 조회 실패는 로그만
            item = None
            log("sidecar.approve_blocked_lookup_failed", error=repr(e))
        log("sidecar.approve_blocked", job_id=self.cfg.job_id, generation=self.cfg.generation, step=step,
            blocked_s=int(blocked), recovery_phase=item.recovery_phase if item else None,
            recovery_id=item.recovery_id if item else None)

    def _clear_recovering(self, step: int, now: float | None = None) -> None:
        if self._recovering_since is None:
            return
        now = time.monotonic() if now is None else now
        if self._blocked_warned_at is not None:
            log("sidecar.approve_unblocked", job_id=self.cfg.job_id, generation=self.cfg.generation, step=step,
                blocked_s=int(now - self._recovering_since))
        self._recovering_since = self._blocked_warned_at = None

    def _publish_approved(self, step: int, manifest: dict) -> None:
        """checkpoint.approved → 수집기가 data.checkpoints에 저장. 실패해도 승인 흐름에는 영향 없음."""
        cfg = self.cfg
        try:
            approved_at = now_iso()
            done = layout.done_marker(cfg.ckpt_dir, step)
            saved_at = (datetime.fromtimestamp(done.stat().st_mtime, timezone.utc)
                        .isoformat(timespec="milliseconds").replace("+00:00", "Z")) if done.exists() else approved_at
            files = manifest["files"]
            timing = layout.read_save_timing(done)              # rank 0 trainer의 저장 시간 (GPU-376)
            payload = {
                "step": step, "format": manifest["format"], "world_size": manifest["world_size"],
                "manifest_key": layout.s3_manifest_key(cfg.job_id, cfg.generation, step),
                "file_count": len(files), "size_bytes": sum(int(f["size_bytes"]) for f in files),
                "config_sha256": manifest.get("config_sha256") or "unknown",
                "image_digest": manifest.get("image_digest"),
                # save_ms: 저장 시작 → 모든 조각을 다 씀 (→ data.checkpoints.save_ms)
                # save_blocking_ms: 그중 학습이 멈춘 시간 (동기 저장이면 save_ms와 같음, DB 칸 없음 → data.events payload)
                "save_ms": timing["save_ms"],
                "save_blocking_ms": timing["save_blocking_ms"],
                "upload_ms": self._upload_ms.get(step),     # rank 0 업로드 시간 (재시작 뒤면 없음)
                "saved_at": saved_at,                         # .done 파일 시각 = trainer 저장 완료
                "approved_at": approved_at,
            }
            ev = events.envelope(type_="checkpoint.approved",
                                 event_id=events.checkpoint_approved_id(cfg.job_id, cfg.generation, step),
                                 cluster=cfg.cluster, job_id=cfg.job_id, generation=cfg.generation,
                                 payload=payload, occurred_at=approved_at)
            self.publisher.publish(topic=self.lifecycle_topic, key=cfg.job_id, value=ev)
        except Exception as e:  # noqa: BLE001
            log("sidecar.publish_failed", step=step, error=repr(e))

    def _mark_if_approved(self, step: int) -> None:
        item = self.fencing.get(self.cfg.job_id)
        if item and item.approved_gen == self.cfg.generation and (item.approved_step or -1) >= step:
            layout.approved_marker(self.cfg.ckpt_dir, step).touch()

    # ---------- 2. 정리 ----------
    def cleanup(self) -> None:
        item = self.fencing.get(self.cfg.job_id)
        protected = {item.approved_step} if item and item.approved_step is not None else set()
        approved = sorted(s for s in self.done_steps() if layout.approved_marker(self.cfg.ckpt_dir, s).exists())
        for s in approved[:-self.keep_local] if self.keep_local > 0 else approved:
            if s in protected:
                continue
            shutil.rmtree(layout.local_step_dir(self.cfg.ckpt_dir, s), ignore_errors=True)
            for m in (layout.done_marker, layout.approved_marker):
                m(self.cfg.ckpt_dir, s).unlink(missing_ok=True)
            self._uploaded_marker(s).unlink(missing_ok=True)
            log("sidecar.cleanup", step=s)

    # ---------- 3. 하트비트 ----------
    def heartbeat(self, now: float | None = None) -> None:
        if self.cfg.rank != 0:
            return
        now = time.monotonic() if now is None else now
        if now - self._last_hb < self.hb_every:
            return
        self._last_hb = now
        if not self.fencing.heartbeat(self.cfg.job_id, self.cfg.generation, self.cfg.cluster):
            self.stop("heartbeat_fenced")

    # ---------- 한 사이클 ----------
    def tick(self) -> None:
        """DynamoDB · S3 연결 오류는 STOP이 아니다. 이번 사이클만 건너뛰고 다음 사이클에 다시 한다.
        STOP은 조건부 갱신이 '거부'됐을 때(세대 · owner 불일치)만."""
        if self.stopped:
            return
        try:
            self.heartbeat()
            if self.evidence is not None and not self.stopped:
                self.evidence.tick()
            for step in self.done_steps():
                if self.stopped:
                    return
                if self._uploaded_marker(step).with_suffix(".abandoned").exists():
                    continue
                self.process_step(step)
            if not self.stopped:
                self.cleanup()
        except Exception as e:  # noqa: BLE001
            if not is_transient(e):
                raise
            log("sidecar.transient_skip", error=repr(e))
        self.report_progress()

    def report_progress(self, *, force: bool = False, final: bool = False) -> None:
        """진행률 발행은 업로드 · 승인 결과와 무관하게 매 tick 시도 (실패해도 사이드카는 계속).
        final=True: SIGTERM 종료 때. 아직 RUNNING이면 STOPPED (GPU-231)."""
        if self.progress is None:
            return
        try:
            if final:
                self.progress.final()
            else:
                self.progress.tick(force=force)
        except Exception as e:  # noqa: BLE001
            log("progress.error", error=repr(e))


# 세대 · owner 불일치 STOP 이유 (heartbeat · 처리 전 확인 · 승인). no_item · 사용자 STOP 요청은 제외
FENCE_STOP_REASONS = frozenset({"heartbeat_fenced", "generation_or_owner_mismatch", "approve_fenced"})


def pod_index(cfg: Config) -> int:
    """Pod 번호 0~N-1 (Indexed Job completion index). torch rank는 재시작 때 Pod끼리 바뀔 수 있어 쓰지 않음.
    jobspec RANK도 같은 값(job-completion-index 어노테이션)이지만 쿠버네티스가 넣는 JOB_COMPLETION_INDEX를 먼저 본다."""
    v = os.environ.get("JOB_COMPLETION_INDEX")
    return int(v) if v not in (None, "") else cfg.rank


def pod_identity() -> dict:
    """내 Pod 이름 · UID · 노드 (Downward API env POD_NAME · POD_UID · NODE_NAME, GPU-285). 없는 칸은 뺀다"""
    env = {"name": "POD_NAME", "uid": "POD_UID", "node": "NODE_NAME"}
    return {k: v for k, e in env.items() if (v := (os.environ.get(e) or "").strip())}


ALIVE_FILE = "/tmp/sidecar-alive"  # ADR-44: jobspec exec liveness probe가 이 파일의 시각을 본다


def touch_alive(path: str) -> None:
    """메인 루프가 한 바퀴 돌 때마다 시각 갱신. 별도 스레드로 하지 않는다 — 루프가 멈추면 시각도 멈춰야
    kubelet이 멈춤(hang)을 알아채고 사이드카만 재시작한다. 빈 경로면 끔. 실패해도 사이드카는 계속."""
    if not path:
        return
    try:
        Path(path).touch()
    except OSError as e:
        log("sidecar.alive_failed", path=path, error=repr(e))


def main() -> None:
    cfg = Config.from_env()
    publisher = events.from_env(cfg.bucket, cfg.region) if cfg.rank == 0 else events.NullPublisher()   # 발행은 rank 0만
    progress = None
    if cfg.rank == 0 and os.environ.get("PROGRESS_FILE"):
        progress = ProgressReporter(os.environ["PROGRESS_FILE"], job_id=cfg.job_id, generation=cfg.generation,
                                    cluster=cfg.cluster, publisher=publisher,
                                    topic=os.environ.get("KAFKA_TOPIC_LIFECYCLE", "job.lifecycle"))
    fencing = FencingTable(cfg.table, region=cfg.region)
    evidence = None
    if cfg.rank == 0 and os.environ.get("PROGRESS_FILE"):
        evidence = RecoveryEvidence(cfg, fencing, os.environ["PROGRESS_FILE"])
    sc = Sidecar(cfg, fencing, Store(cfg.bucket, region=cfg.region),
                 publisher=publisher, progress=progress, evidence=evidence)
    poll = float(os.environ.get("POLL_SECONDS", "2"))
    alive = os.environ.get("ALIVE_FILE", ALIVE_FILE)
    touch_alive(alive)
    log("sidecar.start",job_id=cfg.job_id, gen=cfg.generation, rank=cfg.rank, world_size=cfg.world_size)
    once = "--once" in sys.argv
    stopping = False

    def _term(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, _term)
    while not stopping:
        try:
            sc.tick()
        except Exception as e:  # noqa: BLE001 — 예상 못 한 오류도 사이드카를 죽이지 않음 (학습은 계속, 이 step만 미승인)
            log("sidecar.error", error=repr(e))
        touch_alive(alive)   # 예외로 끝난 tick도 루프는 살아 있음
        if once or sc.stopped:
            break
        time.sleep(poll)
    # 펜싱 STOP이면 바로 끝내지 않고 SIGTERM을 기다린다. kubelet은 trainer가 끝난 뒤에야 네이티브 사이드카에
    # SIGTERM을 보내므로, 그때 남기는 기록 = 이 Pod의 trainer는 끝났다 (GPU-257, relocator 종료 증거)
    if sc.fence_stopped and not once:
        log("sidecar.wait_trainer_exit", reason=sc.stop_reason)
        while not stopping:
            touch_alive(alive)   # 기다리는 동안 liveness probe에 죽지 않게
            time.sleep(poll)
    if stopping:
        # SIGTERM = Pod 종료 중(trainer 끝남). STOP 이유와 상관없이 모든 Pod가 시도, 펜싱 여부는 DynamoDB 조건이 판단
        sc.record_self_fence()
    # 마지막 진행률(COMPLETED 등)을 간격과 상관없이 한 번 더. SIGTERM이면 trainer는 이미 끝났으므로 RUNNING → STOPPED.
    # 펜싱 STOP으로 끝날 때는 trainer가 아직 돌 수 있어 그대로 보낸다 (GPU-231)
    sc.report_progress(force=True, final=stopping)
    publisher.flush(5.0)   # 보내지 못한 사건이 있으면 최대 5초 기다림
    # STOP 후에도 Pod가 끝날 때까지 남아 있으면 되지만, 여기서는 그대로 종료한다.


if __name__ == "__main__":
    main()
