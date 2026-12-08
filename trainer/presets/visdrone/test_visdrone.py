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

class TrainingShapedInferenceTests(unittest.TestCase):
    """GPU-377: 학습은 비율을 무시한 640×640 입력이므로 비교 추론도 같은 입력을 쓴다."""

    def test_square_input_boxes_map_back_to_source_coordinates(self):
        self.assertEqual(v.to_original([[64, 32, 320, 640]], 1280, 720), [[128., 36., 640., 720.]])

    def test_evaluate_predicts_on_square_input_and_scores_in_source_coordinates(self):
        import json
        import sys
        import tempfile
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        import torch

        class FakeImage:
            def __init__(self, size):
                self.size = size
            def convert(self, mode):
                return self
            def resize(self, size):
                return FakeImage(size)
            def __array__(self, dtype=None, copy=None):
                return np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)

        predicted_sizes, saved = [], []

        class FakeYOLO:
            def __init__(self, path):
                self.model = None
            def predict(self, image, **kwargs):
                predicted_sizes.append(image.size)
                # 정답 [100, 72, 300, 216] (1280×720)을 640×640 입력 좌표로 표현한 박스
                boxes = SimpleNamespace(xyxy=torch.tensor([[50., 64., 150., 192.]]),
                                        cls=torch.tensor([3.]), conf=torch.tensor([.9]))
                return [SimpleNamespace(boxes=boxes, names=dict(enumerate(v.CLASSES)))]

        class FakeResults:
            def __init__(self, orig_img, path, names, boxes):
                saved.append((orig_img.shape, [[round(x, 3) for x in b] for b in boxes.tolist()]))
            def save(self, filename):
                Path(filename).write_bytes(b'jpg')

        pil, pil_image = ModuleType('PIL'), ModuleType('PIL.Image')
        pil_image.open = lambda stream: FakeImage((1280, 720))
        pil.Image = pil_image
        ultra, results = ModuleType('ultralytics'), ModuleType('ultralytics.engine.results')
        ultra.YOLO, results.Results = FakeYOLO, FakeResults
        modules = {'PIL': pil, 'PIL.Image': pil_image, 'ultralytics': ultra,
                   'ultralytics.engine': ModuleType('ultralytics.engine'), 'ultralytics.engine.results': results}
        model = torch.nn.Linear(1, 1)
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            (root / 'model').mkdir()
            rows = [{'image': 'a.jpg', 'boxes': [[3, 100, 72, 300, 216]], 'ignored': []}]
            (root / 'model' / 'examples.json').write_text(json.dumps(rows))
            with patch.dict(sys.modules, modules), patch.object(v, 'image_bytes', return_value=b''):
                report = v.evaluate(model, root, root / 'out')
            self.assertTrue((root / 'out' / '01.jpg').exists())
        self.assertEqual(predicted_sizes, [(640, 640)])
        self.assertEqual(report['totals']['tp'], 1)
        self.assertEqual(report['totals']['fp'], 0)
        self.assertEqual(saved, [((720, 1280, 3), [[100., 72., 300., 216., .9, 3.]])])
        self.assertEqual(report['input'], '640x640 stretch (same as training)')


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
