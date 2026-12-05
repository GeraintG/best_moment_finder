"""Export a local, timestamped gallery of final subject tracks."""
from collections import defaultdict
from html import escape

import cv2

SAMPLE_SECONDS = 0.5

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Track gallery</title>
<style>
body { font: 16px system-ui, sans-serif; margin: 24px; color: #172525; background: #f6f8f7; }
section { padding: 14px 18px; margin: 14px 0; border: 1px solid #cbd5d1; border-radius: 8px; background: white; }
h2 { margin: 0 0 10px; font-size: 1.1rem; }
.strip { display: flex; gap: 12px; overflow-x: auto; padding: 4px; align-items: center; }
.thumb { flex: none; border: 1px solid #cbd5d1; border-radius: 6px; background: #f6f8f7;
         padding: 5px; color: inherit; cursor: zoom-in; }
.thumb img { display: block; width: 128px; height: 128px; object-fit: contain; background: #172525; }
.thumb span { display: block; padding-top: 5px; font-variant-numeric: tabular-nums; }
.gap { flex: none; color: #495d56; text-align: center; padding: 8px; }
.gap span { display: block; }
dialog { max-width: min(1100px, 90vw); padding: 14px; border: 1px solid #cbd5d1; border-radius: 8px; }
dialog::backdrop { background: #000a; }
header { display: flex; align-items: center; justify-content: space-between; gap: 16px; margin-bottom: 8px; }
.context { position: relative; }
.context img { width: 100%; max-height: 75vh; display: block; }
#box { position: absolute; border: 2px solid #00ffaf; box-sizing: border-box; pointer-events: none; }
</style>
<h1>Track gallery</h1>
<p>Click a crop to see its box in the full frame.</p>
"""

VIEWER = """
<dialog id="viewer">
  <header><strong id="caption"></strong><form method="dialog"><button>Close</button></form></header>
  <div class="context"><img id="frame" alt="Full video frame"><div id="box"></div></div>
</dialog>
<script>
const viewer = document.querySelector('#viewer');
document.addEventListener('click', (event) => {
  const thumb = event.target.closest('.thumb');
  if (!thumb) return;
  const [x, y, width, height] = thumb.dataset.box.split(',').map(Number);
  Object.assign(document.querySelector('#box').style, {
    left: x + '%', top: y + '%', width: width + '%', height: height + '%'
  });
  document.querySelector('#caption').textContent = thumb.dataset.caption;
  document.querySelector('#frame').src = thumb.dataset.frame;
  viewer.showModal();
});
</script>
"""


def _timeline(frames):
    """Yield sampled frames and gaps between contiguous detection runs."""
    previous = None
    last_sample = None
    for row in frames:
        if previous is not None and row['frame_index'] > previous['frame_index'] + 1:
            if previous is not last_sample:
                yield previous
            yield (previous['timestamp_seconds'], row['timestamp_seconds'])
            last_sample = None
        if last_sample is None or row['timestamp_seconds'] - last_sample['timestamp_seconds'] >= SAMPLE_SECONDS - 1e-9:
            yield row
            last_sample = row
        previous = row
    if previous is not last_sample:
        yield previous


def _write_image(path, frame, max_side):
    height, width = frame.shape[:2]
    scale = min(1, max_side / max(height, width))
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        raise OSError(f'Could not write {path}')


def _save_images(source, assets, by_frame):
    if not by_frame:
        return {}
    capture = cv2.VideoCapture(str(source))
    boxes = {}
    index = 0
    try:
        for frame_index, rows in sorted(by_frame.items()):
            while index < frame_index:
                if not capture.grab():
                    raise OSError(f'Could not reach video frame {frame_index}')
                index += 1
            ok, frame = capture.read()
            if not ok:
                raise OSError(f'Could not read video frame {frame_index}')
            index += 1
            height, width = frame.shape[:2]
            _write_image(assets / f'frame_{frame_index}.jpg', frame, 1440)
            for row in rows:
                track_id = row['track_id']
                x1, y1, x2, y2 = (row[k] for k in ('x1', 'y1', 'x2', 'y2'))
                _write_image(assets / f'{track_id}_{frame_index}.jpg', frame[y1:y2, x1:x2], 320)
                boxes[track_id, frame_index] = ','.join(f'{p * 100:.5f}' for p in (
                    x1 / width, y1 / height, (x2 - x1) / width, (y2 - y1) / height))
    finally:
        capture.release()
    return boxes


def save_tracks_gallery(directory, source, scan):
    """Write the gallery alongside tracks.csv using the same final track IDs."""
    assets = directory / 'tracks_gallery_images'
    assets.mkdir(exist_ok=True)
    timelines = []
    by_frame = defaultdict(list)
    for track in scan['tracks']:
        timeline = list(_timeline(track['frames'][i] for i in sorted(track['frames'])))
        heading = f"{track['label']} {track['id']}"
        timelines.append((heading, timeline))
        for item in timeline:
            if isinstance(item, dict):
                by_frame[item['frame_index']].append(item)
    boxes = _save_images(source, assets, by_frame)
    temporary = directory / 'tracks_gallery.html.tmp'
    with temporary.open('w', encoding='utf-8') as page:
        page.write(PAGE)
        if not timelines:
            page.write('<p>No tracks detected.</p>')
        for heading, timeline in timelines:
            heading = escape(heading)
            page.write(f'<section><h2>{heading}</h2><div class="strip">')
            for item in timeline:
                if isinstance(item, tuple):
                    start, end = item
                    page.write(f'<div class="gap">No detection<span>{start:.2f}s → {end:.2f}s</span></div>')
                    continue
                i, track_id = item['frame_index'], item['track_id']
                caption = f"{item['timestamp_seconds']:.2f}s · Frame {i}"
                page.write(
                    f'<button type="button" class="thumb" data-caption="{heading} · {caption}" '
                    f'data-frame="{assets.name}/frame_{i}.jpg" data-box="{boxes[track_id, i]}">'
                    f'<img loading="lazy" src="{assets.name}/{track_id}_{i}.jpg" alt="{heading}">'
                    f'<span>{caption}</span></button>')
            page.write('</div></section>')
        page.write(VIEWER)
    temporary.replace(directory / 'tracks_gallery.html')
