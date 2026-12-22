from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).parent))
import prepare as p  # noqa: E402


def fake_zip(directory, split, names):
    path = Path(directory) / f'VisDrone2019-DET-{split}.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        for name in names:
            archive.writestr(f'VisDrone2019-DET-{split}/images/{name}.jpg', b'jpg')
            archive.writestr(f'VisDrone2019-DET-{split}/annotations/{name}.txt', '1,2,10,20,1,4,0,0\n0,0,5,5,0,0,0,0\n')
    return path


class LayoutTests(unittest.TestCase):
    def test_v3_layout_is_unchanged(self):
        layout = p.LAYOUTS['v3']
        self.assertEqual(layout.splits, (('train', 'train', 6471), ('val', 'val', 548)))
        self.assertEqual((layout.code, layout.examples), ('train.py', 'val'))
        self.assertEqual(layout.local, ())

    def test_demo_layout_splits_train_valid_test_and_ships_demo_code(self):
        layout = p.LAYOUTS['demo']
        self.assertEqual(layout.splits, (('train', 'train', 6471), ('valid', 'val', 548), ('test', 'test-dev', 1610)))
        self.assertEqual((layout.code, layout.examples), ('demo_train.py', 'valid'))
        self.assertTrue((Path(p.__file__).parent / layout.code).is_file())

    def test_demo_keeps_valid_and_test_local_and_publishes_only_train(self):
        layout = p.LAYOUTS['demo']
        self.assertEqual(layout.local, ('valid', 'test'))
        output = Path('/w/v4')
        self.assertEqual(p.split_dir(layout, 'train', output), Path('/w/v4/data'))
        self.assertEqual(p.split_dir(layout, 'valid', output), Path('/w/v4-local/data'))
        self.assertEqual(p.split_dir(layout, 'test', output), Path('/w/v4-local/data'))
        self.assertEqual(p.split_dir(p.LAYOUTS['v3'], 'val', Path('/w/v3')), Path('/w/v3/data'))


class SplitTests(unittest.TestCase):
    def test_rows_read_images_and_their_annotations(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = p.split_rows(fake_zip(tmp, 'val', ['b', 'a']))
        self.assertEqual([r['image'] for r in rows], ['VisDrone2019-DET-val/images/a.jpg', 'VisDrone2019-DET-val/images/b.jpg'])
        self.assertEqual(rows[0]['archive'], 'VisDrone2019-DET-val.zip')
        self.assertEqual(rows[0]['boxes'], [[3, 1., 2., 11., 22.]])
        self.assertEqual(len(rows[0]['ignored']), 1)

    def test_overlap_is_checked_across_every_pair_of_splits(self):
        splits = {'train': [{'image': 'x/images/a.jpg'}], 'valid': [{'image': 'y/images/b.jpg'}],
                  'test': [{'image': 'z/images/a.jpg'}]}
        self.assertEqual(p.overlapping(splits), {'a.jpg'})
        splits['test'] = [{'image': 'z/images/c.jpg'}]
        self.assertEqual(p.overlapping(splits), set())


if __name__ == '__main__':
    unittest.main()
