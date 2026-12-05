"""Rank the best moments of a video, for the whole scene or for chosen subjects.

Algorithm
---------
0. Start      The FFmpeg thumbnail baseline runs in the background (baseline_exports.py).
1. Read       Decode the video frame by frame.
2. Target     Subject mode: take the chosen IDs' boxes from the app's scan (or track
              with subject_detector.py on the command line; default ID = largest
              subject at its first detection). Several chosen IDs count as one
              subject; if two share a frame, the larger box is used.
              Scene mode: the whole frame is the target.
3. Sample     Every sample_seconds, a frame where the target is visible becomes a
              candidate (saved as a JPEG preview in candidates/).
4. Measure    For each candidate, from the decoded frame:
              - aesthetic: Aesthetic Predictor V2.5 (SigLIP), TF32 on NVIDIA GPUs;
              - sharpness: Tenengrad inside the target box (whole frame in scene mode).
              Then, in target_metrics.py:
              - visibility: target size, distance from the frame edges, and whether
                the target is tracked in the nearby frames (0.5 s window);
              - composition: closeness to a rule-of-thirds point.
5. Score      Aesthetic and sharpness are normalised over the candidates (5th-95th
              percentile). Final score = weighted sum, weights from the ranking
              preset (PRESET_WEIGHTS); scene mode uses 0.7 aesthetic + 0.3 sharpness.
6. Select     Highest scores first, at least min_gap seconds apart, top_k frames.
7. Save       Re-decode the picks at full quality: best/ (PNG), best_target/ (with
              the target box), index.html, scores.csv, best_frames.csv, summary.json,
              and the baselines (aesthetic-only top frame, FFmpeg thumbnail).
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import torch
from PIL import Image

from baseline_exports import save_baselines, start_ffmpeg_thumbnail
from live_photo import prepare_source
from subject_detector import SubjectDetector, INPUT_DIR, OUTPUT_DIR, PROJECT_DIR
from target_metrics import PRESET_WEIGHTS, score_candidates, tenengrad_sharpness

CANDIDATE_JPEG_QUALITY = 95  # candidates are previews only; scores use the decoded frame


def select_best(candidates, top_k, min_gap):
    """Greedy final-score ranking with minimum temporal separation."""
    selected = []
    for candidate in sorted(candidates, key=lambda c: (-c['score'], c['frame_index'])):
        if all(abs(candidate['timestamp_seconds'] - c['timestamp_seconds']) >= min_gap
               for c in selected):
            selected.append(candidate)
            if len(selected) == top_k:
                break
    return selected


def save_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _area(box):
    return (box['x2'] - box['x1']) * (box['y2'] - box['y1'])


def draw_target(frame, target):
    """Annotate a copy; never modify the original frame used for scoring."""
    annotated = frame.copy()
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (int(target[k]) for k in ('x1', 'y1', 'x2', 'y2'))
    x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
    y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
    thickness = max(2, round(min(width, height) / 300))
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), thickness)
    label = f'Target ID {target["track_id"]}'
    scale = max(0.5, min(width, height) / 1100)
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    tx = max(0, min(x1, width - tw - 8))
    ty = min(height - baseline - 4, max(th + 4, y1 - 8))
    cv2.rectangle(annotated, (tx, ty - th - 4),
                  (min(width - 1, tx + tw + 8), ty + baseline + 4), (0, 0, 0), -1)
    cv2.putText(annotated, label, (tx + 4, ty), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 255, 0), thickness, cv2.LINE_AA)
    return annotated


class AestheticScorer:
    def __init__(self, device):
        from aesthetic_predictor_v2_5 import convert_v2_5_from_siglip
        print('Loading aesthetic model (first run may download weights)...', flush=True)
        self.device = device
        self.model, self.processor = convert_v2_5_from_siglip(
            low_cpu_mem_usage=True, trust_remote_code=True,
        )
        self.model = self.model.to(device=device, dtype=torch.float32).eval()

    _shared = {}

    @classmethod
    def shared(cls, device):
        """Reuse the loaded model across runs; one copy, replaced when the device changes."""
        if device not in cls._shared:
            cls._shared.clear()
            cls._shared[device] = cls(device)
        return cls._shared[device]

    def score(self, path):
        with Image.open(path) as image:
            return self._score_image(image.convert('RGB'), path)

    def score_frame(self, frame, label):
        """Score an in-memory BGR frame; identical pixels to scoring its lossless PNG."""
        return self._score_image(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), label)

    def _score_image(self, image, label):
        pixels = self.processor(images=image, return_tensors='pt').pixel_values
        tf32 = torch.backends.cuda.matmul.allow_tf32  # TF32 for this model only, not YOLO
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            with torch.inference_mode():
                score = self.model(pixels.to(self.device, dtype=torch.float32)).logits.squeeze().item()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        if not math.isfinite(score):
            raise ValueError(f'Non-finite aesthetic score for {label}')
        return score


def write_image(path, frame, jpeg=False):
    params = [cv2.IMWRITE_JPEG_QUALITY, CANDIDATE_JPEG_QUALITY] if jpeg else []
    if not cv2.imwrite(str(path), frame, params):
        raise OSError(f'Cannot save {path}')


def read_frames(source, frame_indices):
    """Decode the requested frames again; sequential, so frame numbers match the first pass."""
    wanted = set(frame_indices)
    frames = {}
    if not wanted:
        return frames
    last = max(wanted)
    capture = cv2.VideoCapture(str(source))
    try:
        index = 0
        while index <= last and capture.grab():
            if index in wanted:
                ok, frame = capture.retrieve()
                if ok:
                    frames[index] = frame
            index += 1
    finally:
        capture.release()
    return frames


def run(args):
    source = Path(args.input)
    if not source.is_absolute() and source.parent == Path('.'):
        source = INPUT_DIR / source
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f'Video not found: {source}')
    # iPhone Live Photo .HEIC -> its .MOV; Android motion photo .jpg -> its embedded MP4.
    source = prepare_source(source)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f'Cannot open video: {source}')
    fps = capture.get(cv2.CAP_PROP_FPS)
    source_frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError('Video has no valid FPS; timestamps cannot be calculated.')
    frame_width = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_width <= 0 or frame_height <= 0:
        capture.release()
        raise ValueError('Video has no valid frame dimensions.')
    output = Path(args.output) if args.output else OUTPUT_DIR / (
        f'{source.stem}_moments_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    scene = getattr(args, 'scene', False)
    scan = getattr(args, 'scan', None)
    try:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'candidates').mkdir()
        (output / 'best').mkdir()
        if not scene:
            (output / 'best_target').mkdir()
        print(f'Results folder: {output.resolve()}', flush=True)
        thumbnail = start_ffmpeg_thumbnail(source, output, source_frame_count)
        model_path = Path(args.model)
        if not model_path.is_absolute() and (PROJECT_DIR / model_path).is_file():
            model_path = PROJECT_DIR / model_path
        detector = None if scene or scan is not None else SubjectDetector(model=str(model_path), confidence=args.confidence, device=args.device)
        # One ID, or several IDs chosen together in the app (one subject split into several entries).
        target_ids = args.target_id
        if target_ids is not None and not isinstance(target_ids, (list, tuple, set)):
            target_ids = [target_ids]
        target_ids = set(target_ids) if target_ids is not None else None
        scorer = None  # loaded on the first candidate
        candidates = []
        target_presence = []
        frame_index = 0
        target_frames = 0
        next_sample_time = 0.0
        with (output / 'tracks.csv').open('w', newline='', encoding='utf-8') as handle:
            fields = ['frame_index', 'timestamp_seconds', 'track_id', 'x1', 'y1', 'x2', 'y2', 'confidence', 'is_target']
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            print('Sampling video frames...' if scene else 'Reading subject tracks...', flush=True)
            while True:
                timestamp = frame_index / fps
                if args.max_seconds is not None and timestamp >= args.max_seconds:
                    break
                success, frame = capture.read()
                if not success:
                    break
                subjects = []
                if scan is not None and not scene:
                    subjects = [track['frames'][frame_index] for track in scan['tracks'] if frame_index in track['frames']]
                elif not scene:
                    result = detector.model.track(
                        source=frame, persist=True, tracker=str(PROJECT_DIR / 'botsort_reid.yaml'),
                        classes=detector.subject_class_ids, conf=args.confidence,
                        device=args.device, verbose=False,
                    )[0]
                    if result.boxes is not None and result.boxes.id is not None:
                        for box, track_id, confidence in zip(
                            result.boxes.xyxy.cpu().tolist(), result.boxes.id.int().cpu().tolist(),
                            result.boxes.conf.cpu().tolist(),
                        ):
                            x1, y1, x2, y2 = map(int, box)
                            subjects.append(dict(frame_index=frame_index, timestamp_seconds=timestamp,
                                               track_id=track_id, x1=x1, y1=y1, x2=x2, y2=y2,
                                               confidence=confidence))
                if not scene and target_ids is None and subjects:
                    locked = max(subjects, key=lambda p: (p['x2']-p['x1'])*(p['y2']-p['y1']))['track_id']
                    target_ids = {locked}
                    print(f'Locked target ID {locked} (largest subject at first detection).', flush=True)
                target = None
                for subject in subjects:
                    is_target = target_ids is not None and subject['track_id'] in target_ids
                    writer.writerow({**subject, 'is_target': is_target})
                    # If two chosen IDs share a frame, follow the larger box.
                    if is_target and (target is None or _area(subject) > _area(target)):
                        target = subject
                target_presence.append(target is not None)
                if scene or target is not None:
                    target_frames += int(target is not None)
                    if timestamp + 1e-9 >= next_sample_time:
                        filename = f'candidates/frame_{frame_index:07d}.jpg'
                        write_image(output / filename, frame, jpeg=True)
                        if scene:
                            candidate = {'frame_index': frame_index, 'timestamp_seconds': timestamp,
                                         'image': filename}
                            bbox = [0, 0, frame_width, frame_height]
                        else:
                            # The target box is drawn only on the final picks (best_target/).
                            candidate = {**target, 'image': filename}
                            bbox = [target[key] for key in ('x1', 'y1', 'x2', 'y2')]
                        # Score the decoded frame itself, not the stored JPEG, so scores are unchanged.
                        candidate['sharpness_raw'] = tenengrad_sharpness(frame, bbox)
                        if scorer is None:
                            scorer = AestheticScorer.shared(args.aesthetic_device)
                        candidate['aesthetic_score'] = scorer.score_frame(frame, f'frame {frame_index}')
                        print(f'Aesthetic {len(candidates) + 1}: frame {frame_index}, {timestamp:.2f}s, '
                              f'raw {candidate["aesthetic_score"]:.3f}', flush=True)
                        candidates.append(candidate)
                        next_sample_time = timestamp + args.sample_seconds
                frame_index += 1
                if frame_index % max(1, round(fps * 2)) == 0:
                    print(f'Tracked {timestamp:.1f}s; saved {len(candidates)} candidates.', flush=True)
    finally:
        capture.release()

    ranking_preset = getattr(args, 'ranking_preset', 'balanced')
    target_label = ', '.join(map(str, sorted(target_ids))) if target_ids else 'none'
    summary = dict(source=str(source), fps=fps, frame_width=frame_width,
                   frame_height=frame_height, frame_index_base=0,
                   timestamp_method='frame_index / fps (constant-frame-rate assumption)',
                   processed_frames=frame_index, target_id=sorted(target_ids) if target_ids else None, target_visible_frames=target_frames,
                   sample_seconds=args.sample_seconds, min_gap_seconds=args.min_gap,
                   requested_top_k=args.top_k, candidate_count=len(candidates),
                   ranking_preset='scene' if scene else ranking_preset, mode='scene' if scene else 'subject',
                   selection='Target-aware weighted score with temporal separation',
                   status='tracking_complete')
    summary_path = output / 'summary.json'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    if not candidates:
        raise ValueError(f'No candidate frames for target {target_label}. See {output / "tracks.csv"}.')

    weights = score_candidates(
        candidates=candidates,
        output_dir=output,
        frame_width=frame_width,
        frame_height=frame_height,
        target_presence=target_presence,
        fps=fps,
        preset=ranking_preset,
        scene=scene,
    )
    for index, candidate in enumerate(candidates, 1):
        print(f'Metrics {index}/{len(candidates)}: frame {candidate["frame_index"]}, '
              f'final {candidate["score"]:.3f}, sharp {candidate["sharpness_score"]:.3f}', flush=True)
    fields = [
        'frame_index', 'timestamp_seconds', 'track_id',
        'x1', 'y1', 'x2', 'y2', 'confidence', 'image', 'target_image',
        'aesthetic_score', 'aesthetic_normalized',
        'sharpness_raw', 'sharpness_score',
        'area_ratio', 'size_score', 'edge_clearance_score',
        'track_stability_score', 'visibility_score', 'composition_score', 'score',
    ]
    save_csv(output / 'scores.csv', sorted(candidates, key=lambda c: -c['score']), fields)
    best = select_best(candidates, args.top_k, args.min_gap)
    # Re-decode the selected frames (and the aesthetic-only baseline) at full quality.
    aesthetic_top = min(candidates, key=lambda c: (-c['aesthetic_score'], c['frame_index']))
    full_frames = read_frames(source, [c['frame_index'] for c in best] + [aesthetic_top['frame_index']])
    for candidate in best + [aesthetic_top]:
        if candidate['frame_index'] not in full_frames:
            raise OSError(f'Cannot re-decode frame {candidate["frame_index"]} from {source}')
    cards = []
    for rank, candidate in enumerate(best, 1):
        frame = full_frames[candidate['frame_index']]
        filename = f'best/{rank:02d}_frame_{candidate["frame_index"]:07d}.png'
        write_image(output / filename, frame)
        target_filename = ''
        if not scene:
            target_filename = f'best_target/{rank:02d}_frame_{candidate["frame_index"]:07d}.png'
            write_image(output / target_filename, draw_target(frame, candidate))
        candidate = {**candidate, 'rank': rank, 'image': filename, 'target_image': target_filename}
        best[rank - 1] = candidate
        cards.append(f'<figure><a href="{filename}"><img src="{filename}" alt="Rank {rank}"></a>'
                     f'<figcaption>#{rank} · Final {candidate["score"]:.3f} · '
                     f'Aesthetic {candidate["aesthetic_normalized"]:.3f} · '
                     f'Sharpness {candidate["sharpness_score"]:.3f} · '
                     + (f'Visibility {candidate["visibility_score"]:.3f} · '
                        f'Composition {candidate["composition_score"]:.3f} · ' if not scene else '') +
                     f'{candidate["timestamp_seconds"]:.2f}s · Frame {candidate["frame_index"]}'
                     + (f' · Subject ID {target_label}' if not scene else '') + '</figcaption>'
                     + (f'<details><summary>Show target box</summary><a href="{target_filename}"><img src="{target_filename}" alt="Target ID {target_label}"></a></details>' if not scene else '') + '</figure>')
    save_csv(output / 'best_frames.csv', best, ['rank'] + fields)
    (output / 'index.html').write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Video Moment Finder</title>'
        '<style>body{font:16px system-ui;margin:32px;background:#f4f4f4} '
        'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:20px}'
        'figure{margin:0;background:white;padding:12px}img{width:100%}figcaption{padding:12px 0}</style>'
        f'<h1>Best Video Moments</h1><p>{html.escape(source.name)} · {"Entire scene" if scene else f"Target ID {target_label}"}</p>'
        f'<p>Ranking: {"Scene" if scene else html.escape(ranking_preset)}.</p><main>'
        + ''.join(cards) + '</main></html>', encoding='utf-8',
    )
    baselines = save_baselines(source, output, candidates, source_frame_count, full_frames, thumbnail)
    summary.update(status='complete', selected_count=len(best), metric_weights=weights,
                   baselines=baselines)
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Done. Selected {len(best)} of {len(candidates)} candidates.', flush=True)
    print(f'Open gallery: {output.resolve() / "index.html"}', flush=True)
    if len(best) < args.top_k:
        print('Fewer frames selected: limited target candidates and/or minimum time gap.', flush=True)
    return output


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', help='Video, Live Photo (.MOV/.HEIC) or motion photo (.jpg) in input/, or explicit path')
    parser.add_argument('--output', help='New output directory (must not already exist)')
    parser.add_argument('--model', default='yolo26s.pt')
    parser.add_argument('--device', default='cpu', help='YOLO device, e.g. cpu or mps')
    parser.add_argument('--aesthetic-device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    parser.add_argument('--confidence', type=float, default=0.25)
    parser.add_argument('--target-id', type=int, help='Specific track ID; otherwise lock first largest subject')
    parser.add_argument('--sample-seconds', type=float, default=0.5)
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--min-gap', type=float, default=1.0, help='Seconds between selected frames')
    parser.add_argument('--max-seconds', type=float, help='Process only the beginning of the video')
    parser.add_argument(
        '--ranking-preset', default='balanced', choices=sorted(PRESET_WEIGHTS),
        help='Fixed target-aware metric weights; aesthetic-only is a diagnostic baseline',
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    for name in ['sample_seconds', 'max_seconds']:
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f'--{name.replace("_", "-")} must be positive and finite')
    if not math.isfinite(args.min_gap) or args.min_gap < 0 or args.top_k < 1:
        parser.error('--min-gap must be nonnegative and finite; --top-k must be at least 1')
    if not 0 <= args.confidence <= 1:
        parser.error('--confidence must be between 0 and 1')
    try:
        run(args)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
