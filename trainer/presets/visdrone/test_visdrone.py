import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('visdrone', Path(__file__).with_name('train.py'))
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)

class DetectionTests(unittest.TestCase):
    def test_annotations_preserve_ignore_regions_and_remap_ten_classes(self):
        boxes, ignored = v.parse_annotations('1,2,10,20,1,4,0,0\n0,0,5,5,0,0,0,0\n1,1,2,2,1,11,0,0')
        self.assertEqual(boxes, [[3, 1., 2., 11., 22.]])
        self.assertEqual(len(ignored), 2)

    def test_duplicate_wrong_class_and_ignored_predictions(self):
        truth = [[3, 0, 0, 10, 10]]
        predictions = [[3, .9, 0, 0, 10, 10], [3, .8, 0, 0, 10, 10],
                       [2, .7, 0, 0, 10, 10], [3, .9, 20, 20, 30, 30]]
        result = v.match_counts(predictions, truth, [[20, 20, 30, 30]])
        self.assertEqual(result, {'tp': 1, 'fp': 2, 'fn': 0})

    def test_five_examples_are_selected_by_density_before_training(self):
        records = [{'image': str(i), 'boxes': [0] * i} for i in range(20)]
        self.assertEqual([x['image'] for x in v.select_examples(records)], ['0','4','9','14','19'])
        self.assertEqual(v.select_examples(records), v.select_examples(list(reversed(records))))

class ReadOnlyDatasetStartupTests(unittest.TestCase):
    def test_main_uses_scratch_for_baseline_and_keeps_artifacts_after_cleanup(self):
        import json
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        import sys
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace) / 'readonly-data'
            root.mkdir()
            checkpoint = Path(workspace) / 'checkpoint'
            checkpoint.mkdir()
            scratch = []
            inside_fit = []
            model = object()
            cfg = SimpleNamespace(training_mode='ddp', finetune=SimpleNamespace(method='full'), seed=42)
            def evaluate(net, data, destination, prefix=''):
                self.assertTrue(inside_fit, 'model initialization/baseline must run inside fit failure reporting')
                self.assertFalse(destination.is_relative_to(root), 'DATA_DIR is a read-only mount')
                destination.mkdir(parents=True, exist_ok=True)
                report = {'totals': {'tp': 1, 'fp': 0, 'fn': 0}}
                (destination / f'{prefix}metrics.json').write_text(json.dumps(report))
                for i in range(1, 6):
                    (destination / f'{prefix}{i:02d}.jpg').write_bytes(b'image')
                if not prefix:
                    scratch.append(destination)
                return report
            def fit(**kwargs):
                inside_fit.append(True)
                self.assertTrue(callable(kwargs['model']))
                built = kwargs['model']()
                kwargs['checkpoint_artifacts'](SimpleNamespace(module=built), checkpoint, 1, 1)
            torch = SimpleNamespace(manual_seed=lambda seed: None, cuda=SimpleNamespace(is_available=lambda:False))
            ckpt = SimpleNamespace(load_config=lambda:(cfg,'hash'), fit=fit)
            with patch.dict(sys.modules, {'torch':torch,'devoops_ckpt':ckpt}), patch.dict('os.environ',{'DATA_DIR':str(root),'RANK':'0'}), patch.object(v,'build_model',return_value=model), patch.object(v,'evaluate',side_effect=evaluate):
                v.main()
            self.assertEqual(len(list(root.iterdir())), 0)
            self.assertEqual(len(scratch), 1)
            self.assertFalse(scratch[0].exists())
            for prefix in ('yolo-before-', 'yolo-after-'):
                for i in range(1,6):
                    self.assertTrue((checkpoint/f'{prefix}{i:02d}.jpg').exists())
                self.assertTrue((checkpoint/f'{prefix}metrics.json').exists())
            self.assertTrue((checkpoint/'yolo-comparison.json').exists())
