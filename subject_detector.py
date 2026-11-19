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
                 For MOVED_BOX_FRAMES it also keeps a copy moved by GMC (someone
                 briefly hidden while the camera moves); either box can match.
              B. Fast GMC (_scale_gmc_to_frame): GMC works on a frame whose short
                 side is at most GMC_SHORT_SIDE (4K is shrunk 4x instead of 2x).
              C. Same class (_match_same_class_only): a track never continues as a
                 box of another class (a person in front of a car).
4. Use      subject_preview.py scans a video and lists the IDs; moment_finder.py
            ranks the frames of the chosen IDs. Run this file directly to draw
            labelled boxes on an image or video.

Why each fix is needed, with measurements: README.md, sections "Subjects" and
"Re-entry compensation".
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "input"
OUTPUT_DIR = PROJECT_DIR / "output"

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm"}

SUBJECT_CLASS_NAMES = (
    "person",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
)
MOVED_BOX_FRAMES = 15  # fix A: how long a lost track keeps its camera-moved box (0.5 s)
GMC_SHORT_SIDE = 540  # fix B


def _freeze_lost_tracks() -> None:
    """Fix A: keep a lost track where it was last seen (plus a short-lived camera-moved copy)."""
    from ultralytics.trackers import byte_tracker
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.bot_sort import BOTrack
    from ultralytics.trackers.utils import matching

    if getattr(byte_tracker.multi_gmc, "_vmf_frozen", False):
        return

    for track_class in (byte_tracker.STrack, BOTrack):
        original = track_class.multi_predict

        def multi_predict(stracks, _original=original):
            for track in stracks:
                if track.mean is None:
                    continue
                if track.state == TrackState.Tracked:
                    track._vmf_seen = track.mean[:4].copy()
                    track.__dict__.pop("_vmf_moved", None)
                    continue
                track.mean = track.mean.copy()
                seen = track.__dict__.pop("_vmf_seen", None)
                if seen is not None:  # first lost frame
                    track.mean[:4] = seen
                    track._vmf_moved = seen[:2].copy()
                    track._vmf_lost_frames = 0
                track.mean[4:] = 0  # no velocity
            _original(stracks)

        track_class.multi_predict = staticmethod(multi_predict)

    original_gmc = byte_tracker.multi_gmc

    def multi_gmc(stracks, H):
        original_gmc([track for track in stracks if track.state != TrackState.Lost], H)
        for track in stracks:
            if track.state == TrackState.Lost and getattr(track, "_vmf_moved", None) is not None:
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


@dataclass(frozen=True)
class Detection:
    """A detected subject in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    label: str = "person"


class SubjectDetector:
    """Detect subjects (SUBJECT_CLASS_NAMES) and draw bounding boxes around them."""

    def __init__(
        self,
        model: str = "yolo26n.pt",
        confidence: float = 0.25,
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

    def detect_frame(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, list[Detection]]:
        """Return a copy of a frame with subject boxes and its detections."""
        result = self.model.predict(
            source=frame,
            classes=self.subject_class_ids,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )[0]

        detections: list[Detection] = []
        if result.boxes is not None:
            coordinates = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.int().cpu().tolist()
            for coordinates_for_box, score, class_id in zip(coordinates, confidences, class_ids):
                x1, y1, x2, y2 = (int(value) for value in coordinates_for_box)
                detections.append(Detection(x1, y1, x2, y2, float(score), self.model.names[class_id]))

        return self.draw_detections(frame, detections), detections

    @staticmethod
    def draw_detections(
        frame: np.ndarray, detections: Sequence[Detection]
    ) -> np.ndarray:
        """Draw the current box representation on a copy of a frame."""
        annotated = frame.copy()
        for detection in detections:
            top_left = (detection.x1, detection.y1)
            bottom_right = (detection.x2, detection.y2)
            cv2.rectangle(annotated, top_left, bottom_right, (0, 255, 0), 2)
            label = f"{detection.label} {detection.confidence:.2f}"
            label_y = max(detection.y1 - 8, 20)
            cv2.putText(
                annotated,
                label,
                (detection.x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        return annotated

    def process_image(self, input_path: Path, output_path: Path) -> int:
        """Detect subjects in an image, save it, and return the detection count."""
        image = cv2.imread(str(input_path))
        if image is None:
            raise ValueError(f"Could not read image: {input_path}")

        annotated, detections = self.detect_frame(image)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), annotated):
            raise OSError(f"Could not write image: {output_path}")
        return len(detections)

    def process_video(self, input_path: Path, output_path: Path) -> int:
        """Detect subjects in every video frame and return the total box count."""
        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {input_path}")

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if width <= 0 or height <= 0:
            capture.release()
            raise ValueError(f"Video has an invalid frame size: {input_path}")
        if fps <= 0:
            fps = 30.0

        output_path.parent.mkdir(parents=True, exist_ok=True)
        codec = "XVID" if output_path.suffix.lower() == ".avi" else "mp4v"
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise OSError(f"Could not create video: {output_path}")

        detection_count = 0
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                annotated, detections = self.detect_frame(frame)
                writer.write(annotated)
                detection_count += len(detections)
        finally:
            capture.release()
            writer.release()

        return detection_count

    def process(self, input_path: str | Path, output_path: str | Path | None = None) -> Path:
        """Read bare filenames from input/ and save to output/ by default."""
        source = Path(input_path)
        if not source.is_absolute() and source.parent == Path("."):
            source = INPUT_DIR / source
        if not source.is_file():
            raise FileNotFoundError(f"Input file does not exist: {source}")

        suffix = source.suffix.lower()
        if suffix not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
            raise ValueError(f"Unsupported input file type: {suffix or '(none)'}")

        if output_path is None:
            output_suffix = source.suffix if suffix in IMAGE_EXTENSIONS else ".mp4"
            destination = OUTPUT_DIR / f"{source.stem}_detected{output_suffix}"
        else:
            destination = Path(output_path)

        if suffix in IMAGE_EXTENSIONS:
            if destination.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError("Image output must use a supported image extension")
        elif destination.suffix.lower() not in {".avi", ".mp4"}:
            raise ValueError("Video output must use an .avi or .mp4 extension")

        if source.resolve() == destination.resolve():
            raise ValueError("Output path must be different from the input path")

        if suffix in IMAGE_EXTENSIONS:
            count = self.process_image(source, destination)
            print(f"Detected {count} subject(s).")
        else:
            count = self.process_video(source, destination)
            print(f"Drew {count} subject box(es) across all video frames.")

        return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect people, animals and vehicles in an image or video with YOLO."
    )
    parser.add_argument(
        "input", help="Filename inside input/, or an explicit image/video path"
    )
    parser.add_argument(
        "-o", "--output",
        help="Output path (default: output/<input name>_detected.<extension>)",
    )
    parser.add_argument(
        "--model",
        default="yolo26n.pt",
        help="YOLO model name or local weights path (default: yolo26n.pt)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum detection confidence from 0 to 1 (default: 0.25)",
    )
    parser.add_argument(
        "--device",
        help="Inference device, such as cpu, 0, or cuda:0 (default: automatic)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    detector = SubjectDetector(
        model=args.model,
        confidence=args.confidence,
        device=args.device,
    )
    output = detector.process(args.input, args.output)
    print(f"Saved result to {output}")


if __name__ == "__main__":
    main()
