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
