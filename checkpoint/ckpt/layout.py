"""경로 규칙 (규약 3 · 4절)."""
from __future__ import annotations

from pathlib import Path


def step_name(step: int) -> str:
    return f"step-{step:08d}"


def gen_name(gen: int) -> str:
    return f"gen-{gen:04d}"


def s3_step_prefix(job_id: str, gen: int, step: int) -> str:
    """jobs/{job_id}/gen-0002/step-00001200/"""
    return f"jobs/{job_id}/{gen_name(gen)}/{step_name(step)}/"


def s3_manifest_key(job_id: str, gen: int, step: int) -> str:
    return s3_step_prefix(job_id, gen, step) + "manifest.json"


def s3_rank_list_key(job_id: str, gen: int, step: int, rank: int) -> str:
    return s3_step_prefix(job_id, gen, step) + f"ranks/rank-{rank:04d}.json"


def local_step_dir(ckpt_dir: Path, step: int) -> Path:
    return ckpt_dir / step_name(step)


def done_marker(ckpt_dir: Path, step: int) -> Path:
    return ckpt_dir / f"{step_name(step)}.done"


def approved_marker(ckpt_dir: Path, step: int) -> Path:
    return ckpt_dir / f"{step_name(step)}.approved"


def stop_file(ckpt_dir: Path) -> Path:
    return ckpt_dir / "STOP"


def read_save_timing(done: Path) -> dict:
    """trainer가 .done에 남긴 저장 시간 (GPU-376) → {"save_ms", "save_blocking_ms"} (없는 칸은 None).

    .done은 빈 파일이어도 된다 (예전 trainer · ckpt-init 재개 표시 · 라이브러리 없이 짠 train.py). 못 읽으면 None."""
    import json

    out: dict = {"save_ms": None, "save_blocking_ms": None}
    try:
        body = json.loads(done.read_text() or "{}")
    except (OSError, ValueError):
        return out
    if isinstance(body, dict):
        for k in out:
            v = body.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
                out[k] = int(v)
    return out


def parse_done(name: str) -> int | None:
    """'step-00001200.done' -> 1200"""
    if name.startswith("step-") and name.endswith(".done"):
        core = name[len("step-") : -len(".done")]
        if core.isdigit():
            return int(core)
    return None
