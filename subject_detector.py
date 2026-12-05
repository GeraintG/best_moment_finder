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
              A. Lost tracks (_freeze_lost_tracks), decided when a track is lost:
                 - it left the frame (last box touches an edge and moves towards
                   it): the track keeps the last box it was seen in, without motion
                   or GMC (camera turns away and back). For MOVED_BOX_FRAMES it also
                   keeps a copy moved by GMC (someone briefly hidden while the camera
                   moves); either box can match;
                 - it was hidden inside the frame (behind an obstacle or another
                   person): the box keeps moving at its last speed and follows GMC,
                   like Ultralytics' own prediction, but keeps its size.
              B. Fast GMC (_scale_gmc_to_frame): GMC works on a frame whose short
                 side is at most GMC_SHORT_SIDE (4K is shrunk 4x instead of 2x).
              C. Same class (_match_same_class_only): a track never continues as a
                 box of another class (a person in front of a car).
4. Use      subject_preview.py scans a video and lists the IDs; moment_finder.py
            ranks the frames of the chosen IDs.

Why each fix is needed, with measurements: README.md, sections "Subjects" and
"Re-entry compensation".
"""

from __future__ import annotations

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
MOVED_BOX_FRAMES = 15  # fix A: how long a lost track keeps its camera-moved box (0.5 s)
# Fix A: a box this close to an edge (share of the frame width or height) counts as
# touching it when deciding whether a lost track left the frame.
EDGE_MARGIN = 0.02
_frame_size: list = [None]  # (height, width) of the frame being tracked
GMC_SHORT_SIDE = 540  # fix B


def _left_frame(track) -> bool:
    """Fix A: did this just-lost track leave the frame?

    True when its last box touches an edge and it was moving towards that edge. A box
    that only touches an edge (feet cut off by the bottom while walking sideways) was
    hidden inside the frame instead. Unknown frame size: treated as leaving.
    """
    if _frame_size[0] is None:
        return True
    height, width = _frame_size[0]
    x1, y1, x2, y2 = track.xyxy
    vx, vy = track.mean[4], track.mean[5]  # centre velocity, pixels per frame
    mx, my = max(2.0, EDGE_MARGIN * width), max(2.0, EDGE_MARGIN * height)
    return ((x1 <= mx and vx < 0) or (x2 >= width - mx and vx > 0)
            or (y1 <= my and vy < 0) or (y2 >= height - my and vy > 0))


def _freeze_lost_tracks() -> None:
    """Fix A: a track that left the frame stays where it was last seen (plus a short-lived
    camera-moved copy); a track hidden inside the frame keeps moving at its last speed."""
    from ultralytics.trackers import byte_tracker
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.bot_sort import BOTrack
    from ultralytics.trackers.utils import matching

    if getattr(byte_tracker.multi_gmc, "_vmf_frozen", False):
        return

    original_update = byte_tracker.BYTETracker.update  # BOTSORT inherits it

    def update(self, results, img=None, *args, **kwargs):
        if img is not None:
            _frame_size[0] = img.shape[:2]  # the original frame, same coordinates as the boxes
        return original_update(self, results, img, *args, **kwargs)

    byte_tracker.BYTETracker.update = update

    for track_class in (byte_tracker.STrack, BOTrack):
        original = track_class.multi_predict

        def multi_predict(stracks, _original=original):
            for track in stracks:
                if track.mean is None:
                    continue
                if track.state == TrackState.Tracked:
                    track._vmf_seen = track.mean[:4].copy()
                    track.__dict__.pop("_vmf_moved", None)
                    track._vmf_hidden = False
                    continue
                track.mean = track.mean.copy()
                seen = track.__dict__.pop("_vmf_seen", None)
                if seen is not None:  # first lost frame
                    track.mean[2:4] = seen[2:4]  # undo the extra step's change of size
                    track._vmf_hidden = not _left_frame(track)
                    if not track._vmf_hidden:
                        track.mean[:2] = seen[:2]  # and of position
                        track._vmf_moved = seen[:2].copy()
                        track._vmf_lost_frames = 0
                if getattr(track, "_vmf_hidden", False):
                    track.mean[6:] = 0  # hidden inside the frame: keep moving, keep the size
                else:
                    track.mean[4:] = 0  # left the frame (or a new track): no velocity
            _original(stracks)

        track_class.multi_predict = staticmethod(multi_predict)

    original_gmc = byte_tracker.multi_gmc

    def frozen(track) -> bool:
        return track.state == TrackState.Lost and not getattr(track, "_vmf_hidden", False)

    def multi_gmc(stracks, H):
        original_gmc([track for track in stracks if not frozen(track)], H)
        for track in stracks:
            if frozen(track) and getattr(track, "_vmf_moved", None) is not None:
                track._vmf_lost_frames += 1
                if track._vmf_lost_frames > MOVED_BOX_FRAMES:
                    track._vmf_moved = None
                else:
                    track._vmf_moved = H[:2, :2] @ track._vmf_moved + H[:2, 2]

    multi_gmc._vmf_frozen = True
    byte_tracker.multi_gmc = multi_gmc

    original_iou = matching.iou_distance

    def iou_distance(atracks, btracks):
        cost = original_iou(atracks, btracks)
        rows = [i for i, track in enumerate(atracks) if getattr(track, "_vmf_moved", None) is not None]
        if rows and len(btracks):
            moved = []
            for i in rows:
                x1, y1, x2, y2 = atracks[i].xyxy
                cx, cy = atracks[i]._vmf_moved
                half_w, half_h = (x2 - x1) / 2, (y2 - y1) / 2
                moved.append(np.array([cx - half_w, cy - half_h, cx + half_w, cy + half_h]))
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


_freeze_lost_tracks()
_scale_gmc_to_frame()
_match_same_class_only()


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
