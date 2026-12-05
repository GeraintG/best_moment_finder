"""Subject detection and tracking for Video Moment Finder.

Algorithm
---------
1. Detect   YOLO26 finds the subject classes in each frame (SUBJECT_CLASS_NAMES:
            people, 10 animals, 8 vehicles).
2. Track    BoT-SORT (botsort_reid.yaml) gives each subject an ID across frames:
              a. predict every track's next box (Kalman filter);
              b. shift the boxes by the estimated camera motion (GMC);
              c. match tracks to new boxes by overlap (IoU), ReID only when boxes
                 already overlap;
              d. an unmatched track is "lost" and can be matched again for
                 track_buffer frames (90, ~3 s); an unmatched box starts a new ID.
3. Fixes    Patches to Ultralytics 8.4.158, applied when this module is imported:
              A. Re-entry (_freeze_lost_tracks): a lost track keeps the last box it
                 was seen in, without motion or GMC (camera turns away and back).
                 For MOVED_BOX_FRAMES it also keeps a copy that the Kalman filter
                 keeps moving and GMC follows (someone briefly hidden while walking
                 or while the camera moves); either box can match.
              B. Fast GMC (_scale_gmc_to_frame): GMC works on a frame whose short
                 side is at most GMC_SHORT_SIDE (4K is shrunk 4x instead of 2x).
              C. Same class (_match_same_class_only): a track never continues as a
                 box of another class (a person in front of a car).
              D. Crossings (_guard_person_crossings): while people are close, a
                 person track only takes a box whose clothing colour (parts not
                 covered by the other boxes) matches its reference (>= 0.80); a lost
                 track waits until the box's colour can be measured.
4. Stitch   After the scan, tracklet_stitching.py joins IDs that are the same
            subject seen again after a longer gap (behind an obstacle for a few
            seconds), by appearance, size and position.
5. Use      subject_preview.py scans a video and lists the IDs; moment_finder.py
            ranks the frames of the chosen IDs.

Why each fix is needed, with measurements: README.md, sections "Subjects" and
"Re-entry compensation".
"""

from __future__ import annotations

from copy import copy
from pathlib import Path

import numpy as np
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "input"
OUTPUT_DIR = PROJECT_DIR / "output"

SUBJECT_CLASS_NAMES = (
    "person",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
)
# Detection confidence for every scan; matches track_high_thresh and new_track_thresh
# in botsort_reid.yaml.
DETECTION_CONFIDENCE = 0.25
MOVED_BOX_FRAMES = 15  # fix A: how long a lost track keeps its moving copy (0.5 s)
GMC_SHORT_SIDE = 540  # fix B


def _freeze_lost_tracks() -> None:
    """Fix A: keep a lost track where it was last seen, plus a short-lived moving copy."""
    from ultralytics.trackers import byte_tracker
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.bot_sort import BOTrack
    from ultralytics.trackers.utils import matching

    if getattr(byte_tracker.multi_gmc, "_vmf_frozen", False):
        return

    for track_class in (byte_tracker.STrack, BOTrack):
        original = track_class.multi_predict

        def multi_predict(stracks, _original=original):
            predictions = []
            for track in stracks:
                if track.mean is None:
                    continue
                if track.state == TrackState.Tracked:
                    track._vmf_seen = (track.mean.copy(), track.covariance.copy())
                    track.__dict__.pop("_vmf_moved", None)
                    continue
                track.mean = track.mean.copy()
                seen = track.__dict__.pop("_vmf_seen", None)
                if seen is not None:  # first lost frame
                    moved = copy(track)
                    moved.mean, moved.covariance = seen
                    track._vmf_moved = moved
                    track.mean[:4] = moved.mean[:4]
                    track._vmf_lost_frames = 0
                moved = getattr(track, "_vmf_moved", None)
                if moved is not None:
                    if track._vmf_lost_frames < MOVED_BOX_FRAMES:
                        predictions.append(moved)
                        track._vmf_lost_frames += 1
                    else:
                        track._vmf_moved = None
                track.mean[4:] = 0  # no velocity
            _original([*stracks, *predictions])

        track_class.multi_predict = staticmethod(multi_predict)

    original_gmc = byte_tracker.multi_gmc

    def multi_gmc(stracks, H):
        original_gmc([track for track in stracks if track.state != TrackState.Lost], H)
        moved = [track._vmf_moved for track in stracks
                 if track.state == TrackState.Lost and getattr(track, "_vmf_moved", None) is not None]
        if moved:
            original_gmc(moved, H)

    multi_gmc._vmf_frozen = True
    byte_tracker.multi_gmc = multi_gmc

    original_iou = matching.iou_distance

    def iou_distance(atracks, btracks):
        cost = original_iou(atracks, btracks)
        rows = [i for i, track in enumerate(atracks) if getattr(track, "_vmf_moved", None) is not None]
        if rows and len(btracks):
            moved = [np.asarray(atracks[i]._vmf_moved.xyxy) for i in rows]
            boxes = [np.asarray(track.xyxy) for track in btracks]
            cost[rows] = np.minimum(cost[rows], original_iou(moved, boxes))
        return cost

    matching.iou_distance = iou_distance


def _scale_gmc_to_frame() -> None:
    """Fix B: shrink large frames more before GMC."""
    from ultralytics.trackers.utils.gmc import GMC

    original = GMC.apply
    if getattr(original, "_vmf_scaled", False):
        return

    def apply(self, raw_frame, detections=None):
        self.downscale = max(2, min(raw_frame.shape[:2]) // GMC_SHORT_SIDE)
        return original(self, raw_frame, detections)

    apply._vmf_scaled = True
    GMC.apply = apply


def _match_same_class_only() -> None:
    """Fix C: never match a track to a box of another class."""
    from ultralytics.trackers.utils import matching

    original = matching.iou_distance
    if getattr(original, "_vmf_same_class", False):
        return

    def iou_distance(atracks, btracks):
        cost = original(atracks, btracks)
        if len(atracks) and len(btracks) and hasattr(atracks[0], "cls") and hasattr(btracks[0], "cls"):
            a = np.array([float(track.cls) for track in atracks])
            b = np.array([float(track.cls) for track in btracks])
            cost[a[:, None] != b[None, :]] = 1.0
        return cost

    iou_distance._vmf_same_class = True
    matching.iou_distance = iou_distance


def _guard_person_crossings() -> None:
    """Keep a clean clothing reference and reject mismatched people during crossings."""
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.utils import matching
    from tracklet_stitching import colour_histogram, colour_similarity

    original_update = BOTSORT.update
    original_iou = matching.iou_distance
    if getattr(original_update, "_vmf_crossings", False):
        return

    def update(self, results, img=None, *args, **kwargs):
        people = np.flatnonzero(results.cls == 0)
        boxes = results.xyxy[people]
        descriptors = {}
        for slot, (index, (left, top, right, bottom)) in enumerate(zip(people, boxes)):
            if img is None:
                continue
            x1, x2 = np.clip([int(left), int(right)], 0, img.shape[1])
            y1, y2 = np.clip([int(top), int(bottom)], 0, img.shape[0])
            # Include approaching people before their detection boxes actually overlap.
            margin = (right - left) * 0.5
            nearby = ((boxes[:, 0] < right + margin) & (boxes[:, 2] > left - margin)
                      & (boxes[:, 1] < bottom) & (boxes[:, 3] > top))
            nearby[slot] = False
            crop = img[y1:y2, x1:x2]
            visible = None
            if nearby.any():
                visible = np.ones(crop.shape[:2], dtype=bool)
                # Exclude the intersections with the other person detections.
                for x_left, y_top, x_right, y_bottom in boxes[nearby].astype(int):
                    mx1, mx2 = np.clip([x_left - x1, x_right - x1], 0, crop.shape[1])
                    my1, my2 = np.clip([y_top - y1, y_bottom - y1], 0, crop.shape[0])
                    visible[my1:my2, mx1:mx2] = False
            descriptors[int(index)] = (colour_histogram(crop, visible), bool(nearby.any()))
        self._vmf_descriptors = descriptors
        try:
            output = original_update(self, results, img, *args, **kwargs)
            for track in self.tracked_stracks:
                colour, crowded = descriptors.get(track.idx, (None, False))
                if track.frame_id != self.frame_id:
                    continue
                if crowded:
                    track._vmf_guard_until = self.frame_id + 15
                if colour is None:
                    continue
                old = getattr(track, "_vmf_clean_colour", None)
                # A usable masked crop can initialize a reference during a crossing.
                # Preserve an existing reference until people separate.
                if old is None:
                    track._vmf_clean_colour = colour
                elif self.frame_id > getattr(track, "_vmf_guard_until", -1):
                    track._vmf_clean_colour = 0.85 * old + 0.15 * colour
            return output
        finally:
            self._vmf_descriptors = {}

    original_init = BOTSORT.init_track

    def init_track(self, results, img=None):
        detections = original_init(self, results, img)
        for detection in detections:
            detection._vmf_source = self
        return detections

    def iou_distance(tracks, detections):
        cost = original_iou(tracks, detections)
        for j, detection in enumerate(detections):
            tracker = getattr(detection, "_vmf_source", None)
            # Only fresh detections in an association pass have an unassigned ID.
            if tracker is None or detection.track_id or detection.cls != 0:
                continue
            colour, crowded = tracker._vmf_descriptors.get(detection.idx, (None, False))
            for i in np.flatnonzero(cost[:, j] < 1):
                track = tracks[i]
                if not (crowded or tracker.frame_id <= getattr(track, "_vmf_guard_until", -1)):
                    continue
                reference = getattr(track, "_vmf_clean_colour", None)
                if reference is None:
                    continue
                if colour is None:
                    # Wait for usable appearance evidence before recovering a lost ID.
                    if track.state == TrackState.Lost:
                        cost[i, j] = 1.0
                elif colour_similarity(reference, colour) < 0.80:
                    cost[i, j] = 1.0
        return cost

    update._vmf_crossings = True
    BOTSORT.update = update
    BOTSORT.init_track = init_track
    matching.iou_distance = iou_distance


_freeze_lost_tracks()
_scale_gmc_to_frame()
_match_same_class_only()
_guard_person_crossings()


class SubjectDetector:
    """Load YOLO and the class IDs of SUBJECT_CLASS_NAMES; tracking calls self.model.track()."""

    def __init__(
        self,
        model: str = "yolo26n.pt",
        confidence: float = DETECTION_CONFIDENCE,
        device: str | None = None,
    ) -> None:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")

        self.model = YOLO(model)
        self.confidence = confidence
        self.device = device
        names = self.model.names.items() if isinstance(self.model.names, dict) else enumerate(self.model.names)
        self.subject_class_ids = [int(i) for i, name in names if name.lower() in SUBJECT_CLASS_NAMES]
        if not self.subject_class_ids:
            raise ValueError("The selected model has none of the subject classes")
