import struct
import tempfile
import unittest
from pathlib import Path

from neurips23.ood.hms.learn_io import normalize_cropped_xbin


class CroppedLearnQueriesTest(unittest.TestCase):
    def test_rewrites_source_header_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "learn.fbin"
            path.write_bytes(struct.pack("<II", 50, 2) + bytes(3 * 2 * 4))
            normalize_cropped_xbin(path, 3, 2, 50)
            self.assertEqual(struct.unpack("<II", path.read_bytes()[:8]), (3, 2))
            normalize_cropped_xbin(path, 3, 2, 50)
            self.assertEqual(path.stat().st_size, 32)

    def test_rejects_truncated_and_oversized_files(self):
        for size in (31, 33):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "learn.fbin"
                path.write_bytes(struct.pack("<II", 50, 2) + bytes(size - 8))
                with self.assertRaisesRegex(ValueError, "bytes"):
                    normalize_cropped_xbin(path, 3, 2, 50)

    def test_rejects_unexpected_header(self):
        for count, dimensions in ((49, 2), (50, 3)):
            with self.subTest(header=(count, dimensions)), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "learn.fbin"
                path.write_bytes(struct.pack("<II", count, dimensions) + bytes(3 * 2 * 4))
                with self.assertRaisesRegex(ValueError, "header"):
                    normalize_cropped_xbin(path, 3, 2, 50)
