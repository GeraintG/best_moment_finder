"""Unit tests for Live Photo and motion photo inputs."""
from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from live_photo import describe, extract_motion_video, find_embedded_mp4, is_motion_photo, prepare_source


def box(kind: bytes, payload: bytes = b"") -> bytes:
    return struct.pack(">I", 8 + len(payload)) + kind + payload


JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64 + b"\xff\xd9"
MP4 = box(b"ftyp", b"isom\x00\x00\x02\x00isommp41") + box(b"moov", b"\x01" * 32) + box(b"mdat", b"\x02" * 64)
HEIC = box(b"ftyp", b"heic\x00\x00\x00\x00mif1heic") + box(b"meta", b"\x03" * 40) + box(b"mdat", b"\x04" * 80)


class LivePhotoTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def write(self, name: str, data: bytes) -> Path:
        path = self.folder / name
        path.write_bytes(data)
        return path

    def test_finds_google_style_video_at_end(self):
        start, end = find_embedded_mp4(JPEG + MP4)
        self.assertEqual((JPEG + MP4)[start:end], MP4)

    def test_drops_samsung_marker_and_trailer(self):
        data = JPEG + b"MotionPhoto_Data" + MP4 + b"SEFH\xff\xff\xff\xffjunk"
        start, end = find_embedded_mp4(data)
        self.assertEqual(data[start:end], MP4)

    def test_plain_jpeg_is_not_a_motion_photo(self):
        self.assertIsNone(find_embedded_mp4(JPEG))
        self.assertFalse(is_motion_photo(self.write("plain.jpg", JPEG)))
        with self.assertRaises(ValueError):
            prepare_source(self.folder / "plain.jpg", self.folder / "cache")

    def test_extracted_video_keeps_photo_name_and_is_reused(self):
        photo = self.write("PXL_1.MP.jpg", JPEG + MP4)
        first = extract_motion_video(photo, self.folder / "cache")
        second = extract_motion_video(photo, self.folder / "cache")
        self.assertEqual(first, second)
        self.assertEqual(first.name, "PXL_1.MP.mp4")
        self.assertEqual(first.read_bytes(), MP4)

    def test_samsung_heic_motion_photo(self):
        photo = self.write("20261204_220653.heic", HEIC + b"MotionPhoto_Data" + MP4)
        self.assertTrue(is_motion_photo(photo))
        self.assertEqual(prepare_source(photo, self.folder / "cache").read_bytes(), MP4)

    def test_google_heic_motion_photo_in_mpvd_box(self):
        photo = self.write("PXL_1.MP.heic", HEIC + box(b"mpvd", MP4))
        self.assertEqual(prepare_source(photo, self.folder / "cache").read_bytes(), MP4)

    def test_plain_heic_explains_both_phones(self):
        with self.assertRaisesRegex(ValueError, "IMG_3.MOV.*Motion photo"):
            prepare_source(self.write("IMG_3.HEIC", HEIC), self.folder / "cache")
        self.assertFalse(is_motion_photo(self.folder / "IMG_3.HEIC"))

    def test_describe_reports_what_the_photo_holds(self):
        info = describe(JPEG + b"MotionPhoto_Data" + MP4)
        self.assertEqual(info["container"], "jpeg")
        self.assertTrue(info["samsung_marker"])
        self.assertEqual(info["video_bytes"], len(MP4))
        self.assertEqual(describe(HEIC)["video_bytes"], 0)
        self.assertEqual(describe(HEIC)["container"], "isobmff:heic")

    def test_heic_uses_mov_with_same_name(self):
        still = self.write("IMG_1.HEIC", b"heic")
        video = self.write("IMG_1.MOV", MP4)
        self.assertEqual(prepare_source(still), video.resolve())

    def test_heic_without_mov_explains_what_to_upload(self):
        with self.assertRaisesRegex(ValueError, "IMG_2.MOV"):
            prepare_source(self.write("IMG_2.HEIC", b"heic"))

    def test_ordinary_video_is_unchanged(self):
        video = self.write("clip.mov", MP4)
        self.assertEqual(prepare_source(video), video)


if __name__ == "__main__":
    unittest.main()
