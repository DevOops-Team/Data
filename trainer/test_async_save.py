"""비동기 체크포인트 저장 (GPU-376). torch만 있으면 된다 (GPU 불필요, CPU · gloo 1 프로세스).

    cd trainer && python3 -m unittest -v test_async_save.py

torch가 없으면 건너뛴다. 확인하는 것
  - 비동기면 저장 future가 끝나기 전에는 .done이 없다 · 끝난 뒤 report()에서 .done (저장 시간 JSON)
  - 다음 저장은 이전 저장이 끝나고 .done까지 쓴 뒤 시작한다 (겹침 금지)
  - with 종료 · finish()는 기다려서 .done, 예외 · STOP은 기다리되 .done을 안 쓴다
  - CPU 복사(staging) 뒤 모델을 바꿔도 저장본은 저장 시점 값 · 기존 불러오기(load_fsdp · load_ddp)로 읽힌다
  - 플래그 끔(기본)이면 예전처럼 동기 저장 + 바로 .done
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
import devoops_ckpt as ckpt  # noqa: E402

try:
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

_PG_DIR = None


def setUpModule():
    global _PG_DIR
    if not HAVE_TORCH:
        return
    _PG_DIR = tempfile.TemporaryDirectory()
    dist.init_process_group("gloo", init_method=f"file://{_PG_DIR.name}/store", rank=0, world_size=1)


def tearDownModule():
    if HAVE_TORCH and dist.is_initialized():
        dist.destroy_process_group()
    if _PG_DIR is not None:
        _PG_DIR.cleanup()


def done_path(root, step):
    return os.path.join(root, ckpt.step_name(step) + ".done")


def read_done(root, step):
    with open(done_path(root, step)) as f:
        return json.load(f)


class Gate:
    """dcp.async_save 대역: 실제 dcp.save를 뒤 스레드에서 하되 open() 전까지 쓰기를 막는다."""

    def __init__(self, ckpt_dir=None):
        self.event = threading.Event()
        self.calls = []            # (step_dir, 그때 이전 step의 .done이 있었나)
        self.ckpt_dir = ckpt_dir

    def __call__(self, state, *, checkpoint_id, process_group=None):
        from concurrent.futures import ThreadPoolExecutor

        done_before = sorted(n for n in os.listdir(self.ckpt_dir) if n.endswith(".done")) if self.ckpt_dir else []
        self.calls.append((checkpoint_id, done_before))
        pool = ThreadPoolExecutor(max_workers=1)

        def work():
            assert self.event.wait(30), "gate never opened"
            return dcp.save(state, checkpoint_id=checkpoint_id, process_group=process_group)
        f = pool.submit(work)
        f.add_done_callback(lambda _: pool.shutdown(wait=False))
        return f

    def open(self, after: float = 0.0):
        if after:
            threading.Timer(after, self.event.set).start()
        else:
            self.event.set()


def fsdp_model():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    model = ckpt.wrap_model("fsdp", net, torch.device("cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    train_step(model, opt)
    return model, opt


def ddp_model():
    from torch.nn.parallel import DistributedDataParallel as DDP

    torch.manual_seed(0)
    model = DDP(nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1)))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    train_step(model, opt)
    return model, opt


def train_step(model, opt):
    opt.zero_grad(set_to_none=True)
    model(torch.ones(2, 4)).pow(2).mean().backward()
    opt.step()


def full_params(model):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    with FSDP.summon_full_params(model):
        return [p.detach().clone() for p in model.parameters()]


def session(root, mode="fsdp", async_save=True, total=10, **kw):
    return ckpt.Session(mode=mode, total_steps=total, cfg_hash="cfg", ckpt_dir=root, progress_file="",
                        generation=1, metrics_port=0, env={}, async_save=async_save, **kw)


@unittest.skipUnless(HAVE_TORCH, "torch 없음 (trainer 이미지에는 있음)")
class AsyncSave(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_done_only_after_the_save_future_finishes(self):
        model, opt = fsdp_model()
        gate = Gate(self.root)
        with mock.patch.object(dcp, "async_save", gate), session(self.root) as s:
            paused = s.save(model, opt, 3)
            self.assertFalse(os.path.exists(done_path(self.root, 3)))   # 쓰기 전: .done 없음
            s.report(4, 0.5)                                             # 아직 안 끝남 → 그대로
            self.assertFalse(os.path.exists(done_path(self.root, 3)))
            self.assertEqual((s.last_saved, s._pending.step), (0, 3))
            gate.open()
            s._pending.future.result(timeout=30)
            s.report(5, 0.5)                                             # 끝남 → 이번 report에서 .done
            self.assertIsNone(s._pending)
            self.assertEqual(s.last_saved, 3)
        timing = read_done(self.root, 3)
        self.assertTrue(timing["async"])
        self.assertEqual(timing["save_blocking_ms"], round(paused * 1000))
        self.assertGreaterEqual(timing["save_ms"], timing["save_blocking_ms"])
        self.assertTrue(os.path.exists(os.path.join(self.root, ckpt.step_name(3), ".metadata")))

    def test_staged_copy_keeps_the_saved_values_and_loads_with_the_old_loader(self):
        model, opt = fsdp_model()
        want = full_params(model)
        gate = Gate(self.root)
        with mock.patch.object(dcp, "async_save", gate), session(self.root) as s:
            s.save(model, opt, 3)
            train_step(model, opt)                                       # 저장 중에 학습이 값을 바꿔도
            gate.open()
        changed = full_params(model)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(want, changed)))
        fresh, fresh_opt = fsdp_model()
        train_step(fresh, fresh_opt)
        ckpt.load_checkpoint("fsdp", fresh, fresh_opt, os.path.join(self.root, ckpt.step_name(3)),
                             torch.device("cpu"), 3, "cfg")                # 불러오기 경로 · 형식 그대로
        for a, b in zip(want, full_params(fresh)):
            self.assertTrue(torch.equal(a, b))

    def test_next_save_waits_for_the_previous_one(self):
        model, opt = fsdp_model()
        gate = Gate(self.root)
        with mock.patch.object(dcp, "async_save", gate), session(self.root) as s:
            s.save(model, opt, 3)
            gate.open(after=0.3)                                         # 0.3초 뒤에야 이전 저장이 끝남
            t0 = time.perf_counter()
            paused = s.save(model, opt, 6)
            self.assertGreaterEqual(time.perf_counter() - t0, 0.25)      # 기다렸다
            self.assertGreaterEqual(paused, 0.25)                        # 기다린 시간도 학습 정지에 든다
        self.assertEqual(gate.calls[1][1], [ckpt.step_name(3) + ".done"])  # 6 쓰기 시작 때 3은 이미 .done
        self.assertTrue(os.path.exists(done_path(self.root, 6)))         # with 종료에서 마무리

    def test_finish_waits_then_waits_for_approval(self):
        model, opt = fsdp_model()
        gate = Gate(self.root)
        open(os.path.join(self.root, ckpt.step_name(10) + ".approved"), "w").close()  # 사이드카 대신 승인
        with mock.patch.object(dcp, "async_save", gate), session(self.root) as s:
            s.save(model, opt, 10)
            gate.open(after=0.2)
            s.finish(timeout=10)
            self.assertEqual(s.last_saved, 10)
        self.assertTrue(read_done(self.root, 10)["async"])

    def test_exception_waits_but_leaves_no_done(self):
        model, opt = fsdp_model()
        gate = Gate(self.root)
        with mock.patch.object(dcp, "async_save", gate):
            with self.assertRaises(ValueError), session(self.root) as s:
                s.save(model, opt, 3)
                future = s._pending.future
                gate.open(after=0.2)
                raise ValueError("boom")
        self.assertTrue(future.done())                                   # 저장 스레드는 끝까지 기다림
        self.assertFalse(os.path.exists(done_path(self.root, 3)))        # 그래도 완료 표시는 안 함

    def test_stop_leaves_no_done(self):
        model, opt = fsdp_model()
        gate = Gate(self.root)
        with mock.patch.object(dcp, "async_save", gate):
            with self.assertRaises(ckpt.Stopped), session(self.root) as s:
                s.save(model, opt, 3)
                open(os.path.join(self.root, "STOP"), "w").close()
                gate.open(after=0.1)
                s.report(4, 0.5)
        self.assertFalse(os.path.exists(done_path(self.root, 3)))

    def test_failed_background_save_fails_without_done(self):
        model, opt = fsdp_model()

        def broken(state, *, checkpoint_id, process_group=None):
            from concurrent.futures import Future
            f = Future()
            f.set_exception(OSError("disk full"))
            return f
        with mock.patch.object(dcp, "async_save", broken):
            with self.assertRaises(SystemExit) as caught, session(self.root) as s:
                s.save(model, opt, 3)
                s.report(4, 0.5)
        self.assertIn("disk full", str(caught.exception.code))
        self.assertFalse(os.path.exists(done_path(self.root, 3)))

    def test_ddp_async_writes_the_same_file(self):
        model, opt = ddp_model()
        want = [p.detach().clone() for p in model.module.parameters()]
        gate, real_save = threading.Event(), torch.save

        def gated_save(*a, **kw):                                        # 쓰기를 학습 step 뒤로 미룸
            assert gate.wait(30)
            return real_save(*a, **kw)
        with mock.patch.object(torch, "save", gated_save), session(self.root, mode="ddp") as s:
            s.save(model, opt, 2)
            self.assertFalse(os.path.exists(done_path(self.root, 2)))
            train_step(model, opt)                                       # DDP state_dict는 파라미터와 같은 메모리
            gate.set()
        self.assertTrue(read_done(self.root, 2)["async"])
        fresh, fresh_opt = ddp_model()
        train_step(fresh, fresh_opt)
        ckpt.load_checkpoint("ddp", fresh, fresh_opt, os.path.join(self.root, ckpt.step_name(2)),
                             torch.device("cpu"), 2, "cfg")
        for a, b in zip(want, fresh.module.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_real_async_save_end_to_end(self):
        model, opt = fsdp_model()                                        # dcp.async_save 그대로 (torch 2.5.1 API)
        with session(self.root) as s:
            s.save(model, opt, 3)
            s._pending.future.result(timeout=30)
            s.report(4, 0.5)
        self.assertTrue(read_done(self.root, 3)["async"])


@unittest.skipUnless(HAVE_TORCH, "torch 없음 (trainer 이미지에는 있음)")
class FlagOff(unittest.TestCase):
    def test_default_is_sync_and_marks_done_at_once(self):
        with tempfile.TemporaryDirectory() as root:
            model, opt = fsdp_model()
            with mock.patch.object(dcp, "async_save", side_effect=AssertionError("async used")), \
                    session(root, async_save=None) as s:              # None → env (비어 있음) → 끔
                self.assertFalse(s.async_save)
                took = s.save(model, opt, 3)
                self.assertIsNone(s._pending)
                self.assertEqual(s.last_saved, 3)
                timing = read_done(root, 3)
            self.assertEqual(timing, {"save_ms": round(took * 1000), "save_blocking_ms": round(took * 1000),
                                      "async": False})

    def test_env_flag(self):
        for value, want in (("1", True), ("true", True), ("0", False), ("", False)):
            self.assertEqual(ckpt.async_save_enabled({ckpt.ASYNC_SAVE_ENV: value}), want, value)
        self.assertFalse(ckpt.async_save_enabled({}))


@unittest.skipUnless(HAVE_TORCH, "torch 없음 (trainer 이미지에는 있음)")
class Helpers(unittest.TestCase):
    def test_stage_copies_even_cpu_tensors(self):
        t = torch.ones(3)
        staged = ckpt.stage_to_cpu({"a": t, "b": [t], "step": 3, "sha": "x"})
        t.add_(1)
        self.assertTrue(torch.equal(staged["a"], torch.ones(3)))
        self.assertTrue(torch.equal(staged["b"][0], torch.ones(3)))
        self.assertEqual((staged["step"], staged["sha"]), (3, "x"))

    def test_cpu_group_reuses_a_gloo_default_and_adds_gloo_for_nccl(self):
        self.assertIsNone(ckpt.cpu_group(dist))                         # 테스트 기본 그룹은 gloo
        fake = types.SimpleNamespace(group=types.SimpleNamespace(WORLD=types.SimpleNamespace(
            _device_types=[torch.device("cuda")])), new_group=mock.Mock(return_value="gloo-group"))
        self.assertEqual(ckpt.cpu_group(fake), "gloo-group")
        self.assertEqual(fake.new_group.call_args.kwargs["backend"], "gloo")


if __name__ == "__main__":
    unittest.main()
