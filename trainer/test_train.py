"""train.py의 순수 함수 테스트 (torch · GPU 불필요): cd trainer && python3 -m unittest test_train.py"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import devoops_ckpt as ckpt  # noqa: E402
import train  # noqa: E402

CONFIG = {
    "schema_version": 2,
    "model": "gpt2",
    "training_mode": "fsdp",
    "checkpoint_format": "fsdp-dcp",
    "dataset": {"uri": "s3://b/datasets/3f9a1c2e/v1/", "format": "text-jsonl", "manifest_sha256": "aa"},
    "epochs": 10,
    "max_steps": None,
    "batch_size_per_gpu": 4,
    "learning_rate": 3e-05,
    "warmup_steps": 100,
    "seed": 42,
    "world_size": 2,
    "checkpoint_policy": {"interval_seconds": 844, "estimated_save_seconds": 16.5, "mtbf_seconds": 21600,
                          "warmup_measure_steps": 20},
}


def raw(cfg=None) -> bytes:
    return json.dumps(cfg or CONFIG).encode()


class ParseConfig(unittest.TestCase):
    def test_reads_the_backend_config_and_its_hash(self):
        cfg, digest = ckpt.parse_config(raw(), hashlib.sha256(raw()).hexdigest())
        self.assertEqual(cfg.checkpoint_policy.interval_seconds, 844)
        self.assertEqual(cfg.dataset.format, "text-jsonl")
        self.assertEqual(digest, hashlib.sha256(raw()).hexdigest())

    def test_rejects_a_changed_config(self):
        with self.assertRaises(SystemExit):
            ckpt.parse_config(raw(), "0" * 64)

    def test_rejects_missing_or_unknown_keys(self):
        for change in ({"checkpoint_every_steps": 250}, {"checkpoint_policy": None}):
            cfg = dict(CONFIG)
            for k, v in change.items():
                if v is None:
                    cfg.pop(k)
                else:
                    cfg[k] = v
            with self.subTest(change=change), self.assertRaises(SystemExit):
                ckpt.parse_config(raw(cfg), None)

    def test_rejects_the_old_schema_and_mismatched_formats(self):
        for change in ({"schema_version": 1}, {"checkpoint_format": "ddp-pt"}, {"training_mode": "zero3"}):
            with self.subTest(change=change), self.assertRaises(SystemExit):
                ckpt.parse_config(raw({**CONFIG, **change}), None)


LORA = {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": ["q_proj", "v_proj"]}


class Finetune(unittest.TestCase):
    """config schema 3의 학습 방식 (GPU-262). schema 2는 full로 읽는다 (Backend보다 하네스가 먼저 배포)."""

    def v3(self, finetune):
        return raw({**CONFIG, "schema_version": 3, "finetune": finetune})

    def test_schema_2_is_full(self):
        cfg, _ = ckpt.parse_config(raw(), None)
        self.assertEqual(cfg.finetune, ckpt.FULL)

    def test_schema_3_reads_full_and_qlora(self):
        cfg, _ = ckpt.parse_config(self.v3({"method": "full", "lora": None}), None)
        self.assertEqual(cfg.finetune.method, "full")
        cfg, _ = ckpt.parse_config(self.v3({"method": "qlora", "lora": LORA}), None)
        self.assertEqual(cfg.finetune.method, "qlora")
        self.assertEqual(cfg.finetune.lora.r, 16)
        self.assertEqual(cfg.finetune.lora.target_modules, ("q_proj", "v_proj"))

    def test_rejects_bad_finetune(self):
        for finetune in (None, {"method": "lora", "lora": LORA}, {"method": "qlora", "lora": None},
                         {"method": "full", "lora": LORA}, {"method": "qlora", "lora": {**LORA, "rank": 8}},
                         {"method": "qlora", "lora": {**LORA, "target_modules": []}}):
            with self.subTest(finetune=finetune), self.assertRaises(SystemExit):
                ckpt.parse_config(self.v3(finetune), None)

    def test_schema_3_needs_finetune_and_schema_2_must_not_have_it(self):
        with self.assertRaises(SystemExit):
            ckpt.parse_config(raw({**CONFIG, "schema_version": 3}), None)
        with self.assertRaises(SystemExit):
            ckpt.parse_config(raw({**CONFIG, "finetune": {"method": "full", "lora": None}}), None)


class FixedEvery(unittest.TestCase):
    """schema 4: checkpoint_policy.every_steps 고정 저장 간격 (GPU-298)."""

    def v4(self, **policy):
        return {**CONFIG, "schema_version": 4, "finetune": {"method": "full", "lora": None},
                "checkpoint_policy": {**CONFIG["checkpoint_policy"], **policy}}

    def test_reads_every_steps(self):
        cfg, _ = ckpt.parse_config(raw(self.v4(every_steps=100)), None)
        self.assertEqual(cfg.checkpoint_policy.every_steps, 100)

    def test_old_schema_means_young_daly(self):
        cfg, _ = ckpt.parse_config(raw(), None)
        self.assertEqual(cfg.checkpoint_policy.every_steps, 0)

    def test_every_steps_only_in_schema_4(self):
        bad = ({**CONFIG, "checkpoint_policy": {**CONFIG["checkpoint_policy"], "every_steps": 100}},
               {**self.v4(), "checkpoint_policy": CONFIG["checkpoint_policy"]},
               self.v4(every_steps=-1))
        for cfg in bad:
            with self.subTest(cfg=cfg["checkpoint_policy"]), self.assertRaises(SystemExit):
                ckpt.parse_config(raw(cfg), None)


class CheckpointEvery(unittest.TestCase):
    def test_long_runs_save_more_often_than_short_runs(self):
        # 10000 step × 0.5 s = 5000 s, τ 844 s → 5번, 2000 step마다
        self.assertEqual(ckpt.checkpoint_every(10000, 0.5, 844), (2000, 5))
        # 1000 step × 0.5 s = 500 s < τ → 1번 (마지막 step)
        self.assertEqual(ckpt.checkpoint_every(1000, 0.5, 844), (1000, 1))

    def test_validation_settings_give_several_saves_in_minutes(self):
        # 검증용 τ 141 s, 15분 학습(1800 step × 0.5 s) → 6번
        every, count = ckpt.checkpoint_every(1800, 0.5, 141)
        self.assertEqual(count, 6)
        self.assertEqual(every, 300)


class Helpers(unittest.TestCase):
    def test_total_steps_respects_max_steps(self):
        self.assertEqual(ckpt.total_steps(100, 10, None), 1000)
        self.assertEqual(ckpt.total_steps(100, 10, 250), 250)

    def test_lr_warms_up_then_decays(self):
        self.assertAlmostEqual(ckpt.lr_at(50, 1.0, 100, 1000), 0.5)
        self.assertAlmostEqual(ckpt.lr_at(1000, 1.0, 100, 1000), 0.1)
        self.assertAlmostEqual(ckpt.lr_at(1, 1.0, 0, 10), 1.0, places=1)

    def test_split_blocks_drops_the_tail_and_needs_one_block(self):
        self.assertEqual(train.split_blocks(list(range(7)), 3), [[0, 1, 2], [3, 4, 5]])
        with self.assertRaises(SystemExit):
            train.split_blocks([1, 2], 3)

    def test_data_files_are_sorted_jsonl_only(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("b.jsonl", "a.jsonl", "note.txt"):
                open(os.path.join(d, name), "w").close()
            self.assertEqual([os.path.basename(p) for p in train.data_files(d)], ["a.jsonl", "b.jsonl"])

    def test_stopped_is_not_a_failure_and_not_exit_zero(self):
        # GPU-244 · ADR-43: 75 대신 Stopped. 종료 코드는 뜻 없는 1 (0이면 JobSet이 Completed로 봄)
        e = ckpt.Stopped(513)
        self.assertIsInstance(e, SystemExit)
        self.assertEqual((e.code, e.step), (1, 513))
        self.assertFalse(hasattr(ckpt, "STOP_EXIT"))

    def test_wait_approved_sees_the_sidecar_marker(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "step-00000010.approved"), "w").close()
            self.assertTrue(ckpt.wait_approved(d, 10, 1))
            self.assertFalse(ckpt.wait_approved(d, 20, 0))


class Resume(unittest.TestCase):
    """ckpt-init이 남기는 resume.json (checkpoint/ckpt/init_main.py _write_resume) 읽기."""

    def write(self, d, body):
        with open(os.path.join(d, "resume.json"), "w") as f:
            json.dump(body, f)

    def test_no_resume_file_means_start_from_zero(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(ckpt.read_resume(d), (0, None))

    def test_fresh_start_written_by_init(self):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, {"resume": False, "approved_gen": None, "approved_step": None, "step_dir": None, "start_step": 1})
            self.assertEqual(ckpt.read_resume(d), (0, None))

    def test_resume_returns_the_approved_step_and_folder(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "step-00001200"))
            self.write(d, {"resume": True, "approved_gen": 1, "approved_step": 1200, "step_dir": "step-00001200", "start_step": 1201})
            self.assertEqual(ckpt.read_resume(d), (1200, os.path.join(d, "step-00001200")))

    def test_resume_without_the_folder_fails_instead_of_starting_over(self):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, {"resume": True, "approved_gen": 1, "approved_step": 1200, "step_dir": "step-00001200", "start_step": 1201})
            with self.assertRaises(SystemExit):
                ckpt.read_resume(d)

    def test_resume_position_skips_batches_already_done_in_that_epoch(self):
        self.assertEqual(ckpt.resume_position(0, 100), (0, 0))
        self.assertEqual(ckpt.resume_position(250, 100), (2, 50))
        self.assertEqual(ckpt.resume_position(300, 100), (3, 0))


class PickKeys(unittest.TestCase):
    """Session(model_keys=...): QLoRA는 어댑터만 저장 · 재개한다 (GPU-160)."""

    def test_none_keeps_the_whole_state(self):
        state = {"a": 1, "b": 2}
        self.assertIs(ckpt.pick_keys(state, None), state)

    def test_keeps_only_the_given_keys(self):
        state = {"base.weight": 0, "q.lora_A.weight": 1, "q.lora_B.weight": 2}
        self.assertEqual(ckpt.pick_keys(state, {"q.lora_B.weight", "q.lora_A.weight"}),
                         {"q.lora_A.weight": 1, "q.lora_B.weight": 2})

    def test_a_key_missing_from_the_state_fails(self):
        with self.assertRaises(SystemExit) as e:
            ckpt.pick_keys({"a": 1}, {"a", "lora_A"})
        self.assertIn("lora_A", str(e.exception.code))


class ErrorLine(unittest.TestCase):
    """GPU-188: 실패 이유 한 줄."""

    def test_exception_type_and_message_on_one_line(self):
        self.assertEqual(ckpt.error_line(ValueError("bad\n  batch")), "ValueError: bad batch")
        self.assertEqual(ckpt.error_line(KeyError()), "KeyError")

    def test_system_exit_message_or_code(self):
        self.assertEqual(ckpt.error_line(SystemExit("WORLD_SIZE 2 != config.world_size 4")), "WORLD_SIZE 2 != config.world_size 4")
        self.assertEqual(ckpt.error_line(SystemExit(3)), "exit code 3")

    def test_long_reason_is_cut(self):
        self.assertEqual(len(ckpt.error_line(RuntimeError("x" * 900))), 500)


class MetricsHelpers(unittest.TestCase):
    """학습 지표 (GPU-96, Monitoring docs/training-metrics.md)."""

    def test_labels_come_from_job_env(self):
        env = {"JOB_ID": "3f9a1c2e", "GENERATION": "2", "JOB_COMPLETION_INDEX": "3", "RANK": "3"}
        self.assertEqual(ckpt.metric_labels(env), {"job_id": "3f9a1c2e", "generation": "2", "rank": "3"})

    def test_phase_is_warmup_until_warmup_steps(self):
        self.assertEqual(ckpt.phase_of(100, 100), "warmup")
        self.assertEqual(ckpt.phase_of(101, 100), "steady")

    def test_nccl_kernels_count_as_comm(self):
        class E:
            def __init__(self, name, us):
                self.name, self.self_device_time_total = name, us
        events = [E("ampere_sgemm_128x64", 600_000), E("ncclDevKernel_AllGather_RING_LL", 300_000), E("elementwise", 20_000)]
        self.assertEqual(ckpt.split_kernel_seconds(events), (0.62, 0.3))

    def test_metrics_off_is_a_no_op(self):
        m = ckpt.Metrics({"job_id": "j", "generation": "1", "rank": "0"}, port=0)
        self.assertFalse(m.on)
        m.stage("train"); m.step(1, 2.0, 0.5, 0.01, "warmup", loss_avg=2.0); m.checkpoint(1); m.kernels([])  # noqa: E702


class BusyStage(unittest.TestCase):
    """GPU-418: busy()로 감싼 동안 train_stage가 바쁨 단계 → 학습 멈춤 알림이 안 뜸. 끝나면 이전 단계로."""

    def session(self, stage="train"):
        s = ckpt.Session.__new__(ckpt.Session)              # torch 없이 busy()에 필요한 것만
        s.metrics = ckpt.Metrics({"job_id": "j", "generation": "1", "rank": "0"}, port=0)
        s.metrics.stage(stage)
        s._mark, s._measure_start, s.every = None, None, 10
        return s

    def test_known_reasons_keep_their_name_and_others_are_busy(self):
        self.assertEqual(ckpt.busy_stage("eval"), "eval")
        self.assertEqual(ckpt.busy_stage(" Export "), "export")
        for r in ("validate", "", None, "train", "checkpoint"):
            self.assertEqual(ckpt.busy_stage(r), "busy")

    def test_block_sets_busy_stage_and_restores(self):
        s = self.session()
        with s.busy("eval"):
            self.assertEqual(s.metrics.current, "eval")
        self.assertEqual(s.metrics.current, "train")

    def test_nested_blocks_restore_each_previous_stage(self):
        s = self.session()
        with s.busy("eval"):
            with s.busy("export"):
                self.assertEqual(s.metrics.current, "export")
            self.assertEqual(s.metrics.current, "eval")
        self.assertEqual(s.metrics.current, "train")

    def test_exception_still_restores(self):
        s = self.session("init")
        with self.assertRaises(RuntimeError):
            with s.busy("eval"):
                raise RuntimeError("boom")
        self.assertEqual(s.metrics.current, "init")

    def test_busy_time_is_not_step_time(self):
        s = self.session()
        s._mark = 100.0
        s._measure_start, s.every = 50.0, None              # 저장 간격 측정 중
        with s.busy("eval"):
            time.sleep(0.05)
        self.assertGreaterEqual(s._mark, 100.05)
        self.assertGreaterEqual(s._measure_start, 50.05)

    def test_since_changes_only_when_stage_changes(self):
        m = ckpt.Metrics({"job_id": "j", "generation": "1", "rank": "0"}, port=0)
        m.stage("train")
        first = m.since
        time.sleep(0.01)
        m.stage("train")
        self.assertEqual(m.since, first)
        m.stage("eval")
        self.assertGreater(m.since, first)

    def test_unknown_stage_name_is_rejected(self):
        m = ckpt.Metrics({"job_id": "j", "generation": "1", "rank": "0"}, port=0)
        with self.assertRaises(ValueError):
            m.stage("validate")

    def test_module_busy_without_session_does_nothing(self):
        self.assertIsNone(ckpt._ACTIVE)
        with ckpt.busy("eval") as s:
            self.assertIsNone(s)

    def test_module_busy_uses_active_session(self):
        s = self.session()
        ckpt._ACTIVE = s
        try:
            with ckpt.busy("eval"):
                self.assertEqual(s.metrics.current, "eval")
            self.assertEqual(s.metrics.current, "train")
        finally:
            ckpt._ACTIVE = None


class LossAverageTest(unittest.TestCase):
    """GPU-367: 화면 그래프용 최근 N step loss 이동평균 (단일 step loss는 배치마다 크게 튄다)."""

    def test_mean_of_steps_seen_until_window_fills(self):
        avg = ckpt.LossAverage(3)
        self.assertEqual(avg.add(10.0), 10.0)
        self.assertEqual(avg.add(12.0), 11.0)
        self.assertEqual(avg.add(14.0), 12.0)

    def test_oldest_step_leaves_the_window(self):
        avg = ckpt.LossAverage(3)
        for v in (10.0, 12.0, 14.0):
            avg.add(v)
        self.assertEqual(avg.add(20.0), (12.0 + 14.0 + 20.0) / 3)

    def test_non_finite_loss_is_skipped(self):
        avg = ckpt.LossAverage(3)
        avg.add(10.0)
        self.assertEqual(avg.add(float("nan")), 10.0)
        self.assertEqual(avg.add(float("inf")), 10.0)

    def test_nothing_seen_is_none(self):
        avg = ckpt.LossAverage(3)
        self.assertIsNone(avg.add(float("nan")))

    def test_default_window_is_100_steps(self):
        self.assertEqual(ckpt.LOSS_AVG_STEPS, 100)


try:
    import prometheus_client  # noqa: F401
    HAVE_PROM = True
except ImportError:
    HAVE_PROM = False


@unittest.skipUnless(HAVE_PROM, "prometheus_client 없음 (trainer 이미지에는 있음)")
class MetricsExport(unittest.TestCase):
    def test_all_eight_metrics_are_exposed(self):
        import socket
        import urllib.request

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        m = ckpt.Metrics({"job_id": "3f9a1c2e", "generation": "1", "rank": "0"}, port=port)
        m.stage("checkpoint")
        m.step(5, 2.5, 0.8, 0.02, "steady", loss_avg=2.25)
        m.checkpoint(5)

        class E:
            name, self_device_time_total = "ncclKernel", 1000
        m.kernels([E()])
        body = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).read().decode()
        for name in ("train_step_seconds_bucket", "train_data_wait_seconds_bucket", "train_rank_compute_seconds",
                     "train_rank_comm_seconds", "train_current_step", "train_loss", "train_stage",
                     "train_last_checkpoint_step", "train_loss_avg"):
            self.assertIn(name, body)
        self.assertIn('train_loss_avg{generation="1",job_id="3f9a1c2e",rank="0"} 2.25', body)
        self.assertIn('train_stage{generation="1",job_id="3f9a1c2e",rank="0",stage="checkpoint"} 1.0', body)
        self.assertIn('train_step_seconds_bucket{generation="1",job_id="3f9a1c2e",le="1.0",phase="steady",rank="0"} 1.0', body)
        # 데이터 대기는 ms 단위 칸 (WAIT_BUCKETS): 0.02초 → 0.01 칸엔 없고 0.025 칸부터 들어감
        self.assertIn('train_data_wait_seconds_bucket{generation="1",job_id="3f9a1c2e",le="0.01",phase="steady",rank="0"} 0.0', body)
        self.assertIn('train_data_wait_seconds_bucket{generation="1",job_id="3f9a1c2e",le="0.025",phase="steady",rank="0"} 1.0', body)
        self.assertIn("train_stage_since_seconds", body)

    def test_busy_stage_is_one_hot_and_since_is_set_on_change(self):
        import socket
        import urllib.request

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        m = ckpt.Metrics({"job_id": "j", "generation": "1", "rank": "0"}, port=port)
        before = time.time()
        m.stage("train")
        m.stage("eval")
        body = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).read().decode()
        ones = [ln for ln in body.splitlines() if ln.startswith("train_stage{") and ln.endswith(" 1.0")]
        self.assertEqual(ones, ['train_stage{generation="1",job_id="j",rank="0",stage="eval"} 1.0'])
        since = next(ln for ln in body.splitlines() if ln.startswith("train_stage_since_seconds{"))
        self.assertGreaterEqual(float(since.split()[-1]), before)

class CheckpointArtifacts(unittest.TestCase):
    def test_artifacts_exist_before_done_and_only_rank_zero_writes(self):
        import types
        from unittest.mock import patch
        fake_dist = types.ModuleType('torch.distributed')
        fake_dist.barrier = lambda: None
        fake_torch = types.ModuleType('torch')
        fake_torch.distributed = fake_dist
        with tempfile.TemporaryDirectory() as directory:
            def artifacts(model, path, step, total):
                self.assertFalse(os.path.exists(path + '.done'))
                self.assertEqual((step, total), (2, 2))
                with open(os.path.join(path, 'comparison.json'), 'w') as stream:
                    stream.write('{}')
            with patch.dict(sys.modules, {'torch': fake_torch, 'torch.distributed': fake_dist}), patch.object(ckpt, 'save_ddp'):
                ckpt.save_checkpoint('ddp', 2, object(), object(), 'hash', 0, directory,
                                     artifacts=artifacts, total=2)
            self.assertTrue(os.path.exists(os.path.join(directory, 'step-00000002', 'comparison.json')))
            self.assertTrue(os.path.exists(os.path.join(directory, 'step-00000002.done')))
            with patch.dict(sys.modules, {'torch': fake_torch, 'torch.distributed': fake_dist}), patch.object(ckpt, 'save_ddp'):
                ckpt.save_checkpoint('ddp', 3, object(), object(), 'hash', 1, directory,
                                     artifacts=artifacts, total=3)
            self.assertFalse(os.path.exists(os.path.join(directory, 'step-00000003', 'comparison.json')))


if __name__ == "__main__":
    unittest.main()
