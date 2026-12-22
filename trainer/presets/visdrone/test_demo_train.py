import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('visdrone_demo', Path(__file__).with_name('demo_train.py'))
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now


class FaultTests(unittest.TestCase):
    def test_fires_once_on_rank_one_of_first_generation_after_delay(self):
        clock = Clock()
        fault = d.Fault(generation='1', rank=1, after=900, clock=clock)
        self.assertFalse(fault.due())          # 첫 step: 시작 시각만 잰다
        clock.now += 899
        self.assertFalse(fault.due())
        clock.now += 1
        self.assertTrue(fault.due())
        clock.now += 60
        self.assertFalse(fault.due())          # 한 번만

    def test_other_ranks_and_later_generations_never_fire(self):
        for generation, rank in [('1', 0), ('2', 1), (None, 1), ('1', 2)]:
            clock = Clock()
            fault = d.Fault(generation=generation, rank=rank, after=0, clock=clock)
            fault.due()
            clock.now += 10_000
            self.assertFalse(fault.due(), (generation, rank))

    def test_rank_prefers_job_completion_index(self):
        self.assertEqual(d.fault_rank({'JOB_COMPLETION_INDEX': '1', 'RANK': '0'}), 1)
        self.assertEqual(d.fault_rank({'RANK': '1'}), 1)
        self.assertEqual(d.fault_rank({}), 0)


class ScopeTests(unittest.TestCase):
    def test_demo_has_no_before_after_evaluation(self):
        source = Path(d.__file__).read_text()
        for name in ('def evaluate', 'checkpoint_artifacts', 'examples.json'):
            self.assertNotIn(name, source)


if __name__ == '__main__':
    unittest.main()
