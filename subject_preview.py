"""Scan a video once and prepare selectable subject tracks (people, animals, vehicles)."""

from collections import Counter

import cv2
import numpy as np

from subject_detector import SubjectDetector, PROJECT_DIR
from tracklet_stitching import colour_histogram, stitch

# An entry is recommended when it is big enough and on screen long enough. 0.5 s (not
# 1 s) so that subjects of Live Photos, which last about 3 s, are recommended too.
RECOMMEND_MIN_SIZE = 0.05  # 75th-percentile box area / frame area
RECOMMEND_MIN_SECONDS = 0.5
COLOUR_EVERY = 5  # a track's clothing colour is sampled every this many of its frames


def _reid_features(detector):
    """{track_id: ReID feature} of the tracks BoT-SORT matched in the last frame."""
    trackers = getattr(getattr(detector.model, 'predictor', None), 'trackers', None)
    if not trackers:
        return {}
    return {t.track_id: t.curr_feat for t in trackers[0].tracked_stracks
            if t.is_activated and getattr(t, 'curr_feat', None) is not None}


def _merge(tracks, heads):
    """Merge every stitched track into its head track; frames get the head's ID."""
    for track_id, head_id in sorted(heads.items()):
        track, head = tracks.pop(track_id), tracks[head_id]
        for frame in track['frames'].values():
            frame['track_id'] = head_id
        head['frames'].update(track['frames'])
        head['frames'] = dict(sorted(head['frames'].items()))
        head['areas'] += track['areas']
        head['scores'] += track['scores']
        head['classes'] += track['classes']
        if track['preview_quality'] > head['preview_quality']:
            head['preview'], head['preview_quality'] = track['preview'], track['preview_quality']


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
            classes=detector.subject_class_ids, conf=confidence, imgsz=960, device=device, verbose=False,
        )[0]
        height, width = frame.shape[:2]
        features = _reid_features(detector)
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
                                                      'classes': Counter(), 'preview_quality': -1,
                                                      'reid': None, 'colour': None, 'colours': 0})
                track['frames'][index] = {'frame_index': index, 'timestamp_seconds': index / fps,
                    'track_id': track_id, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'confidence': score}
                track['areas'].append(area)
                track['scores'].append(score)
                track['classes'][class_id] += 1
                feature = features.get(track_id)
                if feature is not None:
                    feature = np.asarray(feature, dtype=np.float64).ravel()
                    norm = np.linalg.norm(feature)
                    if norm > 0:
                        track['reid'] = feature / norm if track['reid'] is None else track['reid'] + feature / norm
                if len(track['frames']) % COLOUR_EVERY == 1:
                    hist = colour_histogram(frame[y1:y2, x1:x2])
                    if hist is not None:
                        track['colour'] = hist if track['colour'] is None else track['colour'] + hist
                        track['colours'] += 1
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
    # Join IDs of a subject that BoT-SORT lost for too long (tracklet_stitching.py).
    if tracks:
        heads = stitch({track_id: {'frames': t['frames'], 'class_id': t['classes'].most_common(1)[0][0],
                                   'reid': t['reid'],
                                   'colour': t['colour'] / t['colours'] if t['colours'] else None}
                        for track_id, t in tracks.items()}, fps, (height, width))
        _merge(tracks, heads)
    for track_id, track in tracks.items():
        track['id'] = track_id
        # A track can be labelled differently in a few frames (dog/cat); use the usual one.
        track['label'] = detector.model.names[track.pop('classes').most_common(1)[0][0]].capitalize()
        track['size'] = float(np.percentile(track.pop('areas'), 75))
        track['confidence'] = float(np.median(track.pop('scores')))
        track['seconds'] = len(track['frames']) / fps
        track['recommended'] = track['size'] >= RECOMMEND_MIN_SIZE and track['seconds'] >= RECOMMEND_MIN_SECONDS
        for key in ('preview_quality', 'reid', 'colour', 'colours'):
            track.pop(key)
    # Bigger and longer on screen first: size x seconds, so a large subject that only
    # flashes by does not push out the main subject.
    ordered = sorted(tracks.values(), key=lambda t: (-t['recommended'], -t['size'] * t['seconds'], -t['confidence']))
    return {'source': str(source), 'tracks': ordered}
