import json
import shutil
import tempfile
import unittest
from pathlib import Path

from crop_pipeline.sources.portable_workspace import relocate
from crop_pipeline.windows.seasons import file_sha256


class PortableWorkspaceTests(unittest.TestCase):
    def test_move_updates_paths_receipts_and_preserves_tiffs_and_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            old, new = Path(temp)/"sender", Path(temp)/"receiver"
            folder = old/"data/pipeline_workspace/batch"
            folder.mkdir(parents=True)
            image = folder/"annual.tif"
            image.write_bytes(b"unchanged imagery")
            manifest = folder/"handoff.json"
            manifest.write_text(json.dumps({"image": str(image), "partition_group": "netherlands_brp|NL|2025|1"}))
            receipt = folder/"completed.json"
            receipt.write_text(json.dumps({"path": str(manifest), "sha256": file_sha256(manifest)}))
            relocate(old)
            shutil.copytree(old,new)
            relocate(new)
            moved = new.resolve()/"data/pipeline_workspace/batch"
            record = json.loads((moved/"completed.json").read_text())
            self.assertEqual(record["path"], str(moved/"handoff.json"))
            self.assertEqual(record["sha256"], file_sha256(moved/"handoff.json"))
            self.assertEqual((moved/"annual.tif").read_bytes(), b"unchanged imagery")
            before = (moved/"completed.json").read_bytes()
            relocate(new)
            self.assertEqual(before,(moved/"completed.json").read_bytes())
