"""Unit tests for offline tracklet stitching."""
from __future__ import annotations

import unittest

import numpy as np

from tracklet_stitching import colour_histogram, colour_similarity, stitch

FRAME = (720, 1280)  # height, width
FPS = 30.0


def person_crop(top_bgr, bottom_bgr, height=200, width=80):
    crop = np.zeros((height, width, 3), np.uint8)
    crop[: height // 2] = top_bgr
    crop[height // 2:] = bottom_bgr
    return crop


RED_BLUE = colour_histogram(person_crop((0, 0, 220), (200, 60, 0)))
GREEN_GREY = colour_histogram(person_crop((0, 200, 0), (128, 128, 128)))


def walk(first, last, x_start, speed=0.0, y=300, width=80, height=200):
    """Frames of a box moving horizontally at speed pixels per frame."""
    frames = {}
    for i in range(first, last + 1):
        x = x_start + speed * (i - first)
        frames[i] = {'x1': x, 'y1': y, 'x2': x + width, 'y2': y + height}
    return frames


def track(frames, colour, class_id=0, reid=None):
    return {'frames': frames, 'class_id': class_id, 'colour': colour, 'reid': reid}


class ColourTests(unittest.TestCase):
    def test_same_clothes_are_similar(self):
        again = colour_histogram(person_crop((10, 10, 210), (190, 70, 10)))
        self.assertGreater(colour_similarity(RED_BLUE, again), 0.85)

    def test_different_clothes_are_not(self):
        self.assertLess(colour_similarity(RED_BLUE, GREEN_GREY), 0.3)

    def test_swapped_halves_are_not(self):
        swapped = colour_histogram(person_crop((200, 60, 0), (0, 0, 220)))
        self.assertLess(colour_similarity(RED_BLUE, swapped), 0.3)


class StitchTests(unittest.TestCase):
    def test_walks_behind_obstacle(self):
        # Left to right at 5 px/frame, hidden for 2 s, comes out where it was heading.
        tracks = {
            1: track(walk(0, 59, 100, 5), RED_BLUE),
            7: track(walk(120, 180, 100 + 5 * 120, 5), RED_BLUE),
        }
        self.assertEqual(stitch(tracks, FPS, FRAME), {7: 1})

    def test_different_clothes_not_joined(self):
        tracks = {
            1: track(walk(0, 59, 100, 5), RED_BLUE),
            7: track(walk(120, 180, 700, 5), GREEN_GREY),
        }
        self.assertEqual(stitch(tracks, FPS, FRAME), {})

    def test_on_screen_together_not_joined(self):
        tracks = {
            1: track(walk(0, 100, 100), RED_BLUE),
            2: track(walk(50, 150, 600), RED_BLUE),
        }
        self.assertEqual(stitch(tracks, FPS, FRAME), {})

    def test_gap_too_long(self):
        tracks = {
            1: track(walk(0, 59, 100), RED_BLUE),
            2: track(walk(60 + int(6 * FPS), 300 + int(6 * FPS), 100), RED_BLUE),
        }
        self.assertEqual(stitch(tracks, FPS, FRAME), {})

    def test_other_class_not_joined(self):
        tracks = {
            1: track(walk(0, 59, 100), RED_BLUE, class_id=0),
            2: track(walk(90, 150, 100), RED_BLUE, class_id=2),
        }
        self.assertEqual(stitch(tracks, FPS, FRAME), {})

    def test_size_too_different(self):
        tracks = {
            1: track(walk(0, 59, 100, height=100), RED_BLUE),
            2: track(walk(90, 150, 100, height=300), RED_BLUE),
        }
        self.assertEqual(stitch(tracks, FPS, FRAME), {})

    def test_reid_veto(self):
        tracks = {
            1: track(walk(0, 59, 100), RED_BLUE, reid=[1.0, 0.0]),
            2: track(walk(90, 150, 100), RED_BLUE, reid=[0.0, 1.0]),
        }
        self.assertEqual(stitch(tracks, FPS, FRAME), {})

    def test_too_short_not_joined(self):
        tracks = {
            1: track(walk(0, 59, 100), RED_BLUE),
            2: track(walk(90, 92, 100), RED_BLUE),
        }
        self.assertEqual(stitch(tracks, FPS, FRAME), {})

    def test_similar_colour_needs_position(self):
        # Colour between COLOUR_WITH_POSITION and COLOUR_ALONE: joined only nearby.
        crop = person_crop((0, 0, 220), (200, 60, 0))
        crop[:60] = (0, 200, 0)  # different jacket over the same shirt
        similar = colour_histogram(crop)
        score = colour_similarity(RED_BLUE, similar)
        self.assertTrue(0.7 <= score < 0.85, score)
        near = {1: track(walk(0, 59, 100), RED_BLUE), 2: track(walk(90, 150, 110), similar)}
        far = {1: track(walk(0, 59, 100), RED_BLUE), 2: track(walk(90, 150, 1000, y=50), similar)}
        self.assertEqual(stitch(near, FPS, FRAME), {2: 1})
        self.assertEqual(stitch(far, FPS, FRAME), {})

    def test_chain_takes_first_id(self):
        tracks = {
            4: track(walk(0, 40, 100), RED_BLUE),
            9: track(walk(70, 110, 100), RED_BLUE),
            12: track(walk(140, 200, 100), RED_BLUE),
        }
        self.assertEqual(stitch(tracks, FPS, FRAME), {9: 4, 12: 4})

    def test_one_successor_each(self):
        # Two people in the same clothes leave; the one who comes back is joined to the
        # nearer of them only.
        tracks = {
            1: track(walk(0, 59, 100), RED_BLUE),
            2: track(walk(0, 59, 1000), RED_BLUE),
            3: track(walk(90, 150, 110), RED_BLUE),
        }
        self.assertEqual(stitch(tracks, FPS, FRAME), {3: 1})

    def test_left_and_came_back_at_edge(self):
        # Walks out on the right, camera pans away and back, re-enters on the left.
        tracks = {
            1: track(walk(0, 59, 1190, 1.5), RED_BLUE),
            2: track(walk(120, 180, 0, 1.5), RED_BLUE),
        }
        self.assertEqual(stitch(tracks, FPS, FRAME), {2: 1})


if __name__ == '__main__':
    unittest.main()
