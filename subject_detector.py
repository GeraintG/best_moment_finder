"""Subject detection (people, animals, vehicles) for images and videos using Ultralytics YOLO."""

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

# Subjects the app can follow: people, animals and vehicles, the usual main subjects of
# casual phone videos. Other COCO classes (cups, chairs, phones...) are left out so they
# do not crowd the subject list.
SUBJECT_CLASS_NAMES = (
    "person",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
)


def _freeze_lost_tracks() -> None:
    """Keep a lost track at the box where it was last seen until the person returns.

    Phone videos often turn away from a person for a few seconds and then back.
    Ultralytics (8.4.158) handles that badly, so the returning person gets a new ID:

    - it keeps moving a lost track with its last velocity, which is large while the
      person slides out of frame, so after ~70 frames the box is far off-screen;
    - it predicts one more step past the last detection, so a person leaving through
      the frame edge leaves behind a collapsed box (121 px tall became 23 px);
    - camera-motion compensation (GMC) keeps shifting the lost box, and its errors add
      up over a long pan (the box drifted ~100 px even though the camera came back).

    So a lost track goes back to its last matched box, stops moving, and is left out
    of GMC. Tracked tracks are unchanged. This costs no extra computation.
    """
    from ultralytics.trackers import byte_tracker
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.bot_sort import BOTrack

    if getattr(byte_tracker.multi_gmc, "_vmf_frozen", False):
        return

    for track_class in (byte_tracker.STrack, BOTrack):
        original = track_class.multi_predict

        def multi_predict(stracks, _original=original):
            for track in stracks:
                if track.mean is None:
                    continue
                if track.state == TrackState.Tracked:
                    track._vmf_seen = track.mean[:4].copy()  # box after the last matched detection
                    continue
                track.mean = track.mean.copy()
                seen = track.__dict__.pop("_vmf_seen", None)
                if seen is not None:  # first frame lost: undo the step predicted past the last detection
                    track.mean[:4] = seen
                track.mean[4:] = 0  # no motion while lost (state is x, y, w|a, h, then velocities)
            _original(stracks)

        track_class.multi_predict = staticmethod(multi_predict)

    original_gmc = byte_tracker.multi_gmc

    def multi_gmc(stracks, H):
        original_gmc([track for track in stracks if track.state != TrackState.Lost], H)

    multi_gmc._vmf_frozen = True
    byte_tracker.multi_gmc = multi_gmc

_freeze_lost_tracks()

# GMC works on a frame shrunk to at most about this short side.
GMC_SHORT_SIDE = 540


def _scale_gmc_to_frame() -> None:
    """Shrink large frames more before camera-motion compensation (GMC).
    Ultralytics always halves the frame, so on 4K video GMC still finds corners and optical flow on a 1920x1080 image
    """
    from ultralytics.trackers.utils.gmc import GMC

    original = GMC.apply
    if getattr(original, "_vmf_scaled", False):
        return

    def apply(self, raw_frame, detections=None):
        self.downscale = max(2, min(raw_frame.shape[:2]) // GMC_SHORT_SIDE)
        return original(self, raw_frame, detections)

    apply._vmf_scaled = True
    GMC.apply = apply


_scale_gmc_to_frame()


def _match_same_class_only() -> None:
    """Never link a track to a detection of another class.

    Ultralytics matches tracks to boxes by overlap only and then takes the new box's
    class, so with several classes a person standing in front of a car could continue
    as the car (seen on top_gear.mp4 and mercedes.mp4). Pairs of different classes get
    the "no overlap" cost instead. With one class (people only) nothing changes.
    """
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
