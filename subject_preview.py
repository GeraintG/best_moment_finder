"""Scan a video once and prepare selectable subject tracks (people, animals, vehicles)."""

from collections import Counter

import cv2
import numpy as np

from subject_detector import SubjectDetector, PROJECT_DIR

# An entry is recommended when it is big enough and on screen long enough. 0.5 s (not
# 1 s) so that subjects of Live Photos, which last about 3 s, are recommended too.
RECOMMEND_MIN_SIZE = 0.05  # 75th-percentile box area / frame area
RECOMMEND_MIN_SECONDS = 0.5


def scan_subjects(source, model, device, confidence, progress=None):
    """progress, if given, is called as progress(frames_done, total_frames) every 15 frames."""
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    detector = SubjectDetector(model=model, confidence=confidence, device=device)
    tracks = {}
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        result = detector.model.track(
            source=frame, persist=True, tracker=str(PROJECT_DIR / 'botsort_reid.yaml'),
            classes=detector.subject_class_ids, conf=confidence, device=device, verbose=False,
        )[0]
        height, width = frame.shape[:2]
        if result.boxes is not None and result.boxes.id is not None:
            for box, track_id, score, class_id in zip(result.boxes.xyxy.cpu().tolist(),
                                                       result.boxes.id.int().cpu().tolist(),
                                                       result.boxes.conf.cpu().tolist(),
                                                       result.boxes.cls.int().cpu().tolist()):
                x1, y1, x2, y2 = map(int, box)
                x1, x2 = max(0, x1), min(width, x2)
                y1, y2 = max(0, y1), min(height, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                area = (x2 - x1) * (y2 - y1) / (width * height)
                track = tracks.setdefault(track_id, {'frames': {}, 'areas': [], 'scores': [],
                                                      'classes': Counter(), 'preview_quality': -1})
                track['frames'][index] = {'frame_index': index, 'timestamp_seconds': index / fps,
                    'track_id': track_id, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'confidence': score}
                track['areas'].append(area)
                track['scores'].append(score)
                track['classes'][class_id] += 1
                margin = min(x1, y1, width - x2, height - y2) / min(width, height)
                quality = area * score * (0.5 + min(0.5, margin / 0.06))
                if quality > track['preview_quality']:
                    crop = frame[y1:y2, x1:x2]
                    scale = min(1.0, 320 / max(crop.shape[:2]))
                    crop = cv2.resize(crop, None, fx=scale, fy=scale)
                    track['preview'] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    track['preview_quality'] = quality
        index += 1
        if progress is not None and index % 15 == 0:
            progress(index, total_frames)
    capture.release()
    for track_id, track in tracks.items():
        track['id'] = track_id
        # A track can be labelled differently in a few frames (dog/cat); use the usual one.
        track['label'] = detector.model.names[track.pop('classes').most_common(1)[0][0]].capitalize()
        track['size'] = float(np.percentile(track.pop('areas'), 75))
        track['confidence'] = float(np.median(track.pop('scores')))
        track['seconds'] = len(track['frames']) / fps
        track['recommended'] = track['size'] >= RECOMMEND_MIN_SIZE and track['seconds'] >= RECOMMEND_MIN_SECONDS
        track.pop('preview_quality')
    # Bigger and longer on screen first: size x seconds, so a large subject that only
    # flashes by does not push out the main subject.
    ordered = sorted(tracks.values(), key=lambda t: (-t['recommended'], -t['size'] * t['seconds'], -t['confidence']))
    return {'source': str(source), 'tracks': ordered}
