"""Small offline regression checks for the Git checkout's data restoration path."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.prepare_workspace import assets, restore


class WorkspaceTests(unittest.TestCase):
    def test_data_lock(self):
        rows = list(assets('data'))
        self.assertEqual(len(set(r[0] for r in rows)), 653)
        self.assertEqual(sum(r[0].suffix == '.png' for r in rows), 12)
        self.assertEqual(sum(r[0].suffix == '.jpg' for r in rows), 640)

    def test_offline_copy_resume_and_conflict(self):
        with TemporaryDirectory() as d, patch('subprocess.run', side_effect=AssertionError):
            src = Path(d).resolve()
            rel = Path('example')
            job = rel, sha256(b'input').hexdigest(), [], 5, None
            dest = src / 'work'
            with self.assertRaises(FileNotFoundError):
                restore(job, dest, src, True)
            (src/rel).write_bytes(b'input')
            self.assertEqual(restore(job, dest, src, True), 'copied')
            self.assertEqual(restore(job, dest, None, True), 'verified')
            (dest/rel).write_bytes(b'other')
            with self.assertRaises(ValueError):
                restore(job, dest, src, True)
            self.assertEqual((dest/rel).read_bytes(), b'other')

    def test_corrupt_source_never_installed(self):
        with TemporaryDirectory() as d:
            src = Path(d).resolve()
            rel = Path('example')
            (src/rel).write_bytes(b'wrong')
            job = rel, sha256(b'right').hexdigest(), [], 5, None
            with self.assertRaises(ValueError):
                restore(job, src/'work', src, True)
            self.assertFalse((src/'work'/rel).exists())
