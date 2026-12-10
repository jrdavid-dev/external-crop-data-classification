import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from crop_pipeline import folder_rename


class FolderRenameTests(unittest.TestCase):
    def test_nested_rename_rebases_checksums_and_preserves_assignments_and_imagery(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            work = root/'data/pipeline_work'
            archive = work/'annual_archive/adaptive_training'
            archive.mkdir(parents=True)
            image = work/'annual_tifs/source/image.tif'
            image.parent.mkdir(parents=True)
            image.write_bytes(b'original imagery')
            child = archive/'handoff.json'
            child.write_text(json.dumps({'image': str(image)}))
            parent = work/'adaptive_training/policy/completed.json'
            parent.parent.mkdir(parents=True)
            parent.write_text(json.dumps({'path': str(child),
                'sha256': hashlib.sha256(child.read_bytes()).hexdigest(),
                'bytes': child.stat().st_size, 'assignments': {'parcel-1': 'validation'}}))
            (root/'settings.local.json').write_text(json.dumps({'analysis_collection': 'adaptive_training'}))
            run = folder_rename.rename(root)
            migrated = json.loads((run/'manifest.json').read_text())
            new_child = root/folder_rename.destination(child.relative_to(root).as_posix())
            new_parent = root/folder_rename.destination(parent.relative_to(root).as_posix())
            data = json.loads(new_parent.read_text())
            self.assertEqual(data['path'], str(new_child))
            self.assertEqual(data['sha256'], hashlib.sha256(new_child.read_bytes()).hexdigest())
            self.assertEqual(data['bytes'], new_child.stat().st_size)
            self.assertEqual(data['assignments'], {'parcel-1': 'validation'})
            folder_rename.finalize(run)
            self.assertEqual(json.loads((root/'settings.local.json').read_text())['analysis_collection'],
                             'collection_campaigns')
            self.assertFalse(work.exists())
            new_image = Path(json.loads(new_child.read_text())['image'])
            self.assertEqual(new_image.read_bytes(), b'original imagery')
            self.assertFalse(any(p.is_symlink() for p in (root/'data/pipeline_workspace').rglob('*')))

    def test_collision_is_rejected_before_any_move(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'data/external').mkdir(parents=True)
            (root/'data/source_datasets').mkdir()
            with self.assertRaises(FileExistsError):
                folder_rename.rename(root)
            self.assertTrue((root/'data/external').is_dir())
            self.assertFalse((root/'data/external').is_symlink())
