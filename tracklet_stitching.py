"""Join track IDs that are the same subject seen again after a gap.

BoT-SORT gives a subject a new ID when it reappears too far from where its lost track
is waiting (hidden behind an obstacle for a few seconds, the camera turned away and
back). After the scan, stitch() links such pieces ("tracklets") offline, where the whole
video is known:

1. Hard rules for a link A -> B (B starts after A ends):
   - same class; never on screen at the same time (B starts after A's last frame);
   - gap of at most MAX_GAP_SECONDS;
   - similar height (ratio within MAX_HEIGHT_RATIO);
   - both have at least MIN_FRAMES frames;
   - ReID features, when the tracker has them, at least REID_MIN_SIMILARITY alike.
2. Score: clothing colour (colour_histogram, upper and lower half of the box) is the
   main evidence; position is a bonus: B appears near where A was last seen, or
   where A was heading at its last speed, or both touch an edge of the frame
   (left and came back). Accepted when colour >= COLOUR_ALONE, or colour >=
   COLOUR_WITH_POSITION and position >= POSITION_MIN.
3. Links are taken best score first, one successor and one predecessor per tracklet,
   so chains A -> B -> C form; every chain takes the ID of its first tracklet.

A wrong link mixes two subjects, a missed link only splits one, so the rules are
strict. Uses numpy and OpenCV only.
"""

from __future__ import annotations

import cv2
import numpy as np

MAX_GAP_SECONDS = 5.0
MIN_FRAMES = 5
MAX_HEIGHT_RATIO = 2.0
# botsort_reid.yaml: appearance_thresh 0.8 on (1 - cosine) / 2, i.e. cosine >= 0.6.
REID_MIN_SIMILARITY = 0.6
COLOUR_ALONE = 0.85
COLOUR_WITH_POSITION = 0.7
POSITION_MIN = 0.3
POSITION_SCALE = 0.15  # share of the frame diagonal where the position score is 1/e
EDGE_MARGIN = 0.02  # share of the frame width or height that counts as touching an edge
EDGE_POSITION = 0.5  # position score when A leaves at an edge and B enters at one
END_FRAMES = 10  # frames at each end used for the last speed and the height
GAP_PENALTY = 0.02  # per second of gap, so the nearer of two equal candidates wins

_SATURATION_MIN = 40  # below this a pixel counts as grey/black/white, binned by value
_CHROMA_BINS = (8, 2, 3)  # hue, saturation, value
_GREY_BINS = 4


def colour_histogram(
    crop_bgr: np.ndarray, visible: np.ndarray | None = None,
) -> np.ndarray | None:
    """Colour histogram of a subject crop: upper and lower half, each summing to 1.

    The sides (15 % each) are cut off to keep less background. Coloured pixels are
    binned by hue, saturation and value, grey ones by value only.
    A visibility mask excludes overlapping subjects. Each half must retain
    at least 25% of its pixels after trimming the sides.
    """
    height, width = crop_bgr.shape[:2]
    side = int(width * 0.15)
    crop = crop_bgr[:, side:width - side]
    if crop.shape[0] < 4 or crop.shape[1] < 2:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    masks = (None, None)
    if visible is not None:
        masks = np.split(visible[:, side:width - side], [hsv.shape[0] // 2])
    halves = []
    for part, mask in zip(np.split(hsv, [hsv.shape[0] // 2]), masks):
        if mask is not None:
            if np.count_nonzero(mask) < 0.25 * mask.size:
                return None
            part = part[mask]
        h, s, v = part.reshape(-1, 3).astype(np.int32).T
        chroma = s >= _SATURATION_MIN
        nh, ns, nv = _CHROMA_BINS
        hb = h[chroma] * nh // 180
        sb = (s[chroma] - _SATURATION_MIN) * ns // (256 - _SATURATION_MIN)
        vb = v[chroma] * nv // 256
        coloured = np.bincount((hb * ns + sb) * nv + vb, minlength=nh * ns * nv)
        grey = np.bincount(v[~chroma] * _GREY_BINS // 256, minlength=_GREY_BINS)
        hist = np.concatenate([coloured, grey]).astype(np.float64)
        halves.append(hist / max(hist.sum(), 1.0))
    return np.concatenate(halves)


def colour_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Bhattacharyya coefficient per half, averaged: 1 = same colours, 0 = none shared."""
    a_halves = np.split(a, 2)
    b_halves = np.split(b, 2)
    return float(np.mean([np.sqrt(p * q).sum() for p, q in zip(a_halves, b_halves)]))


def _unit(vector) -> np.ndarray | None:
    if vector is None:
        return None
    vector = np.asarray(vector, dtype=np.float64).ravel()
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else None


class _Tracklet:
    def __init__(self, track_id, frames, class_id, reid, colour, frame_size):
        self.id = track_id
        self.class_id = class_id
        self.reid = _unit(reid)
        self.colour = None if colour is None else np.asarray(colour, dtype=np.float64)
        indices = sorted(frames)
        self.count = len(indices)
        self.first, self.last = indices[0], indices[-1]
        boxes = np.array([[frames[i][k] for k in ('x1', 'y1', 'x2', 'y2')] for i in indices], dtype=np.float64)
        centres = (boxes[:, :2] + boxes[:, 2:]) / 2
        heights = boxes[:, 3] - boxes[:, 1]
        head, tail = slice(0, END_FRAMES), slice(-END_FRAMES, None)
        self.start_height = float(np.median(heights[head]))
        self.end_height = float(np.median(heights[tail]))
        self.start_centre, self.end_centre = centres[0], centres[-1]
        tail_index = np.array(indices[tail], dtype=np.float64)
        if len(tail_index) >= 2 and tail_index[-1] > tail_index[0]:
            self.velocity = np.array([np.polyfit(tail_index, centres[tail, k], 1)[0] for k in (0, 1)])
        else:
            self.velocity = np.zeros(2)
        height, width = frame_size
        mx, my = EDGE_MARGIN * width, EDGE_MARGIN * height

        def at_edge(box):
            return box[0] <= mx or box[1] <= my or box[2] >= width - mx or box[3] >= height - my

        self.starts_at_edge = at_edge(boxes[0])
        self.ends_at_edge = at_edge(boxes[-1])


def _link_score(a: _Tracklet, b: _Tracklet, max_gap: float, fps: float, diagonal: float):
    """Score of linking a -> b, or None when a hard rule or the threshold fails."""
    gap = b.first - a.last
    if gap <= 0 or gap > max_gap or a.class_id != b.class_id:
        return None
    if min(a.count, b.count) < MIN_FRAMES or a.colour is None or b.colour is None:
        return None
    ratio = max(a.end_height, b.start_height) / max(1.0, min(a.end_height, b.start_height))
    if ratio > MAX_HEIGHT_RATIO:
        return None
    if a.reid is not None and b.reid is not None and len(a.reid) == len(b.reid):
        if float(a.reid @ b.reid) < REID_MIN_SIMILARITY:
            return None
    colour = colour_similarity(a.colour, b.colour)
    # Speed is capped so a jittery end does not throw the prediction across the frame.
    speed = np.linalg.norm(a.velocity)
    velocity = a.velocity * min(1.0, 0.02 * diagonal / speed) if speed > 0 else a.velocity
    predicted = a.end_centre + velocity * gap
    distance = min(np.linalg.norm(b.start_centre - predicted), np.linalg.norm(b.start_centre - a.end_centre))
    position = float(np.exp(-(distance / diagonal / POSITION_SCALE) ** 2))
    if a.ends_at_edge and b.starts_at_edge:
        position = max(position, EDGE_POSITION)
    if colour < COLOUR_ALONE and not (colour >= COLOUR_WITH_POSITION and position >= POSITION_MIN):
        return None
    return colour + 0.2 * position - GAP_PENALTY * gap / fps


def stitch(tracks: dict, fps: float, frame_size: tuple[int, int]) -> dict[int, int]:
    """Link tracklets of the same subject.

    tracks: {track_id: {'frames': {frame_index: {'x1', 'y1', 'x2', 'y2', ...}},
             'class_id': int, 'reid': vector or None, 'colour': colour_histogram or None}}
    frame_size: (height, width).
    Returns {track_id: head_id} for every track that joins an earlier one.
    """
    fps = fps if fps and fps > 0 else 30.0
    tracklets = [_Tracklet(track_id, t['frames'], t['class_id'], t.get('reid'), t.get('colour'), frame_size)
                 for track_id, t in tracks.items() if t['frames']]
    diagonal = float(np.hypot(*frame_size))
    max_gap = MAX_GAP_SECONDS * fps
    candidates = []
    for a in tracklets:
        for b in tracklets:
            score = _link_score(a, b, max_gap, fps, diagonal)
            if score is not None:
                candidates.append((score, a.id, b.id))
    candidates.sort(key=lambda c: -c[0])
    successor, predecessor = {}, {}
    for _, a, b in candidates:
        if a not in successor and b not in predecessor:
            successor[a], predecessor[b] = b, a
    heads = {}
    for start in successor:
        if start in predecessor:
            continue
        current = start
        while current in successor:
            current = successor[current]
            heads[current] = start
    return heads
