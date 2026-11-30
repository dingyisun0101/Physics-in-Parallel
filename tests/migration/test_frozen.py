"""Integrity checks for the stored numerical oracle and its diagnostics."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import downstream
import frozen


class FrozenOracleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.addCleanup(patch.stopall)
        patch.object(frozen, "BASELINES", self.folder).start()
        patch.object(frozen, "MANIFEST", self.folder / "manifest.json").start()
        self.value = {"states": [{"position": [-0.0, 1.0], "count": 3}]}
        self.data = downstream.canonical(self.value)
        self.spec = {"file": "result.json.gz", "sha256": downstream.digest(self.data)}
        self.manifest = {"assets": {}, "core": {"result": self.spec}, "downstream": {}}

    def test_recovered_output_must_match_existing_hash(self):
        with self.assertRaisesRegex(RuntimeError, "qualified hash"):
            frozen.recover_payload({"states": []}, self.spec, self.manifest)
        self.assertFalse((self.folder / self.spec["file"]).exists())
        self.assertEqual(self.manifest["assets"], {})

    def test_recovery_preserves_expected_hash_and_existing_bytes(self):
        frozen.recover_payload(self.value, self.spec, self.manifest)
        first = (self.folder / self.spec["file"]).read_bytes()
        expected_hash = self.spec["sha256"]
        frozen.recover_payload(self.value, self.spec, self.manifest)
        self.assertEqual((self.folder / self.spec["file"]).read_bytes(), first)
        self.assertEqual(self.spec["sha256"], expected_hash)
        frozen.verify_assets(self.manifest)

    def test_comparison_preserves_signed_zero_and_reports_element(self):
        frozen.recover_payload(self.value, self.spec, self.manifest)
        changed = {"states": [{"position": [0.0, 1.0], "count": 3}]}
        with self.assertRaisesRegex(RuntimeError, r"states\[0\].position\[0\].ieee754_binary64"):
            frozen.check_result(changed, self.spec, "changed zero")

    def test_detects_compressed_asset_corruption(self):
        frozen.recover_payload(self.value, self.spec, self.manifest)
        (self.folder / self.spec["file"]).write_bytes(gzip.compress(b"{}", mtime=0))
        with self.assertRaisesRegex(RuntimeError, "asset changed"):
            frozen.verify_assets(self.manifest)

    def test_recovery_never_replaces_an_existing_corrupted_payload(self):
        frozen.recover_payload(self.value, self.spec, self.manifest)
        corrupt = gzip.compress(b"{}", mtime=0)
        (self.folder / self.spec["file"]).write_bytes(corrupt)
        with self.assertRaisesRegex(RuntimeError, "payload changed"):
            frozen.recover_payload(self.value, self.spec, self.manifest)
        self.assertEqual((self.folder / self.spec["file"]).read_bytes(), corrupt)

    def test_detects_payload_change_even_with_updated_container_hash(self):
        frozen.recover_payload(self.value, self.spec, self.manifest)
        data = gzip.compress(b"{}", mtime=0)
        (self.folder / self.spec["file"]).write_bytes(data)
        self.manifest["assets"][self.spec["file"]]["sha256"] = downstream.digest(data)
        with self.assertRaisesRegex(RuntimeError, "payload changed"):
            frozen.verify_assets(self.manifest)

    def test_reports_structure_and_integer_changes(self):
        self.assertIn("length", frozen.first_difference([1], []))
        self.assertIn("missing", frozen.first_difference({"a": 1}, {}))
        self.assertIn("expected int, got bool", frozen.first_difference(1, True))
        self.assertEqual(frozen.first_difference({"n": 3}, {"n": 4}), "$.n: expected 3, got 4")
        self.assertIsNone(frozen.first_difference(json.loads(self.data), json.loads(self.data)))

    def test_internal_crate_extraction_preserves_external_dependency_contract(self):
        dependency = ('[[package]]\nname="external"\nversion="1.0.0"\n'
                      'source="registry+https://example.invalid/index"\nchecksum="abc"\n')
        old = self.folder / "old.lock"
        new = self.folder / "new.lock"
        old.write_text('[[package]]\nname="physics_in_parallel"\nversion="1.0.0"\n' + dependency)
        new.write_text('[[package]]\nname="pip-math"\nversion="0.1.0"\n' + dependency)
        self.assertEqual(downstream.dependencies(old), downstream.dependencies(new))
        new.write_text(new.read_text().replace('checksum="abc"', 'checksum="changed"'))
        self.assertNotEqual(downstream.dependencies(old), downstream.dependencies(new))


if __name__ == "__main__":
    unittest.main()
