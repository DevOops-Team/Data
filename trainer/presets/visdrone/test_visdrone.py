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

def hyp(**overrides):
    from types import SimpleNamespace
    values = dict(lrf=.01, warmup_bias_lr=.1, warmup_momentum=.8, momentum=.937, close_mosaic=10, mosaic=1.,
                  weight_decay=5e-4)
    return SimpleNamespace(**{**values, **overrides})


class RecipeTests(unittest.TestCase):
    def test_labels_are_clipped_to_the_image_and_empty_boxes_dropped(self):
        self.assertEqual(v.yolo_label([3, -10, 0, 50, 100], 100, 200), '3 0.250000 0.250000 0.500000 0.500000')
        self.assertIsNone(v.yolo_label([3, 120, 0, 150, 10], 100, 200))

    def test_loss_is_scaled_to_the_nominal_batch(self):
        self.assertEqual(v.accumulation(8), 8)
        self.assertEqual(v.accumulation(24), 3)
        self.assertEqual(v.accumulation(128), 1)

    def test_warmup_moves_bias_down_and_weights_up_then_cosine_ends_at_lrf(self):
        groups = [{'param_group': 'weight'}, {'param_group': 'norm'}, {'param_group': 'bias'}]
        optimizer = type('O', (), {'param_groups': groups})()
        s = v.Schedule(hyp(), .01, 100, 50, 500)
        s.apply(optimizer, 1)
        self.assertAlmostEqual(groups[2]['lr'], .1 + (.01 - .1) / 100, places=6)
        self.assertAlmostEqual(groups[0]['lr'], .01 / 100, places=6)
        self.assertAlmostEqual(groups[0]['momentum'], .8 + .137 / 100)
        s.apply(optimizer, 100)
        target = .01 * s.factor(100)
        self.assertTrue(all(abs(g['lr'] - target) < 1e-12 and g['momentum'] == .937 for g in groups))
        s.apply(optimizer, 500)
        self.assertAlmostEqual(groups[1]['lr'], .01 * (.01 + .99 * (1 + __import__('math').cos(__import__('math').pi * 499 / 50 / 10)) / 2))
        self.assertGreater(s.factor(1), s.factor(250))
        self.assertGreater(s.factor(250), s.factor(500))

    def test_schedule_without_warmup_uses_the_target_from_the_first_step(self):
        groups = [{'param_group': 'bias'}]
        v.Schedule(hyp(), .01, 0, 50, 500).apply(type('O', (), {'param_groups': groups})(), 1)
        self.assertEqual(groups[0]['lr'], .01)

    def test_mosaic_closes_for_the_last_epochs_counting_max_steps(self):
        s = v.Schedule(hyp(), .01, 0, 50, 500)      # 10 epochs, close_mosaic 10 → mosaic never on
        self.assertTrue(s.mosaic_off(1))
        s = v.Schedule(hyp(close_mosaic=2), .01, 0, 50, 520)   # max_steps가 11번째 epoch 중간에서 끊는다
        self.assertEqual(s.epochs, 11)
        self.assertFalse(s.mosaic_off(449))
        self.assertTrue(s.mosaic_off(450))           # epoch 8의 마지막 step: 다음 epoch 9부터 끈다
        self.assertTrue(s.mosaic_off(451))
        self.assertFalse(v.Schedule(hyp(close_mosaic=0), .01, 0, 50, 500).mosaic_off(499))

    def test_one_to_many_weight_follows_the_epoch(self):
        criterion = type('C', (), {'decay': lambda self, epoch: epoch})()
        s = v.Schedule(hyp(), .01, 0, 50, 500)
        self.assertEqual([s.one2many(criterion, step) for step in (1, 50, 51, 500, 600)], [0, 0, 1, 9, 9])

    def test_optimizer_groups_cover_every_parameter_without_decay_on_norm_and_bias(self):
        import torch.nn as nn
        model = nn.Sequential(nn.Conv2d(3, 4, 3, bias=False), nn.BatchNorm2d(4), nn.Conv2d(4, 2, 1))
        groups = v.parameter_groups(model, 5e-4)
        self.assertEqual(sum(len(g['params']) for g in groups), len(list(model.parameters())))
        self.assertEqual([len(g['params']) for g in groups], [2, 1, 2])
        self.assertEqual([g['weight_decay'] for g in groups], [5e-4, 0., 0.])
        self.assertEqual(groups[2]['param_group'], 'bias')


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
            model = SimpleNamespace(init_criterion=lambda: 'criterion')
            cfg = SimpleNamespace(training_mode='ddp', finetune=SimpleNamespace(method='full'), seed=42, world_size=1,
                                  batch_size_per_gpu=8, epochs=3, max_steps=None, learning_rate=.01, warmup_steps=10)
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
            def build_dataset(data, directory, hyperparameters, batch):
                self.assertFalse(directory.is_relative_to(root), 'images are unpacked outside the read-only mount')
                return list(range(100))
            def fit(**kwargs):
                inside_fit.append(True)
                self.assertTrue(callable(kwargs['model']) and callable(kwargs['dataset']))
                self.assertEqual(kwargs['max_grad_norm'], 10.)
                kwargs['dataset']()
                built = kwargs['model']()
                self.assertEqual(built.criterion, 'criterion')
                self.assertIs(built.args, hyperparameters)
                kwargs['checkpoint_artifacts'](SimpleNamespace(module=built), checkpoint, 1, 1)
            hyperparameters = hyp()
            torch = SimpleNamespace(manual_seed=lambda seed: None, cuda=SimpleNamespace(is_available=lambda:False))
            ckpt = SimpleNamespace(load_config=lambda:(cfg,'hash'), fit=fit, total_steps=lambda per, epochs, cap: per * epochs)
            yolo = SimpleNamespace(YOLODataset=SimpleNamespace(collate_fn=None))
            with patch.dict(sys.modules, {'torch':torch,'devoops_ckpt':ckpt,'ultralytics':SimpleNamespace(),
                                          'ultralytics.data':SimpleNamespace(),'ultralytics.data.dataset':yolo}), \
                    patch.dict('os.environ',{'DATA_DIR':str(root),'RANK':'0'}), patch.object(v,'build_model',return_value=model), \
                    patch.object(v,'evaluate',side_effect=evaluate), patch.object(v,'build_dataset',side_effect=build_dataset), \
                    patch.object(v,'hyperparameters',return_value=hyperparameters):
                v.main()
            self.assertEqual(hyperparameters.epochs, 3)   # 100장 / 배치 8 = 12 step x 3 epoch
            self.assertEqual(len(list(root.iterdir())), 0)
            self.assertEqual(len(scratch), 1)
            self.assertFalse(scratch[0].exists())
            for prefix in ('yolo-before-', 'yolo-after-'):
                for i in range(1,6):
                    self.assertTrue((checkpoint/f'{prefix}{i:02d}.jpg').exists())
                self.assertTrue((checkpoint/f'{prefix}metrics.json').exists())
            self.assertTrue((checkpoint/'yolo-comparison.json').exists())
