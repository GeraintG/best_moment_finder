"""Mobile-friendly web front end for Video Moment Finder.

    python web_server.py               # then open the printed http://<IP>:8000 on a phone
    python web_server.py --port 9000

The server uses only the Python standard library. The page itself lives in web/.
Scanning (YOLO + BoT-SORT) and analysis (aesthetic scoring) run one job at a time in a
background worker; the page polls /api/jobs/<id>, so a phone that locks its screen
mid-analysis can reopen the page and still get the result.

Uploads are copied into input/ like the Gradio app's, so they also show up in the
Testing panel and in app.py. Results are the usual output/<video>_moments_<time>/
folders written by moment_finder.run().

Public mode (MOMENT_FINDER_PUBLIC=1, set by the Hugging Face Space's Dockerfile): the
Testing panel and its input/ endpoints are off, so visitors never see each other's
uploads; replacing a video also deletes the uploaded file; rejected uploads are not
kept. MOMENT_FINDER_MAX_UPLOAD_MB caps the upload size (default 2048), and
MOMENT_FINDER_DEVICE=cpu turns off the GPU.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import mimetypes
import os
import queue
import re
import shutil
import socket
import sys
import threading
import traceback
import uuid
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import cv2

from live_photo import (LIVE_PHOTO_STILL_EXTENSIONS, MOTION_CACHE_DIR, MOTION_PHOTO_EXTENSIONS,
                        PHOTO_EXTENSIONS, VIDEO_EXTENSIONS, describe, is_motion_photo, prepare_source)
from subject_detector import DETECTION_CONFIDENCE, INPUT_DIR, OUTPUT_DIR, PROJECT_DIR

WEB_DIR = PROJECT_DIR / "web"
CACHE_DIR = OUTPUT_DIR / "_web"  # video thumbnails and subject crops shown on the page
REJECTED_DIR = INPUT_DIR / "_rejected"  # uploads that held no usable video, kept for checking
UPLOAD_EXTENSIONS = VIDEO_EXTENSIONS | MOTION_PHOTO_EXTENSIONS | LIVE_PHOTO_STILL_EXTENSIONS
PUBLIC = os.environ.get("MOMENT_FINDER_PUBLIC") == "1"
MAX_UPLOAD_BYTES = int(os.environ.get("MOMENT_FINDER_MAX_UPLOAD_MB", "2048")) * 1024 ** 2
PRESETS = {
    "balanced": "Balanced",
    "clear-subject": "Clear subject",
    "subject-fully-shown": "Subject fully shown",
    "best-looking-scene": "Best-looking scene",
}
CHUNK = 1024 * 1024

LOCK = threading.RLock()
VIDEOS: dict[str, dict] = {}  # video id -> record (paths, scan, subjects)
JOBS: dict[str, dict] = {}  # job id -> status, progress, result
WORK: queue.Queue = queue.Queue()  # one GPU, so one job at a time


# ---------------------------------------------------------------- helpers

def safe_upload_name(name: str) -> str:
    """ASCII-only name in input/ (OpenCV on Windows cannot open non-ASCII paths)."""
    path = Path(name or "upload")
    stem = "".join(c if (c.isascii() and c.isalnum()) or c in "-_" else "_" for c in path.stem).strip("_")
    suffix = path.suffix.lower() if path.suffix.lower() in UPLOAD_EXTENSIONS else ".mp4"
    return f"{stem or 'upload'}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}{suffix}"


def phone_of(user_agent: str) -> str:
    if re.search(r"iPhone|iPad|iPod", user_agent):
        return "iPhone"
    match = re.search(r"Android [\d.]+; ([^;)]+)", user_agent)
    return f"Android ({match[1].strip()})" if match else ("Android" if "Android" in user_agent else "other")


def no_video_message(name: str, phone: str) -> str:
    if phone == "iPhone":
        return (f"{name} arrived as a still photo: iPhone uploads only the photo part of a Live Photo. "
                "In Photos, open it, tap Share, choose Save as Video, then upload that video.")
    return (f"{name} has no video inside, so it is a plain photo. Take the picture with Motion photo "
            "turned on, or upload a video.")


def file_url(path: str | Path) -> str:
    relative = Path(path).resolve().relative_to(OUTPUT_DIR.resolve())
    return "/files/" + quote(relative.as_posix())


def time_label(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"


def list_input_files() -> list[str]:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(
        (p.name for p in INPUT_DIR.iterdir()
         if p.is_file() and (p.suffix.lower() in VIDEO_EXTENSIONS or is_motion_photo(p))),
        key=str.casefold,
    )


@functools.lru_cache(maxsize=1)
def devices() -> tuple[str, str]:
    """(YOLO device, aesthetic device): the GPU when PyTorch can use one.

    MOMENT_FINDER_DEVICE=cpu forces the CPU (the Hugging Face Space sets it: on ZeroGPU
    the GPU exists only inside @spaces.GPU calls, never in this background worker).
    """
    if os.environ.get("MOMENT_FINDER_DEVICE") == "cpu":
        return ("cpu", "cpu")
    import torch
    return ("0", "cuda") if torch.cuda.is_available() else ("cpu", "cpu")


def positive_number(value, label: str, allow_zero: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number.") from None
    if number != number or number < 0 or (number == 0 and not allow_zero) or number == float("inf"):
        raise ValueError(f"{label} must be {'zero or more' if allow_zero else 'positive'}.")
    return number


# ---------------------------------------------------------------- videos

def public_video(record: dict) -> dict:
    return {
        "id": record["id"],
        "name": record["name"],
        "duration": record["duration"],
        "thumb_url": file_url(record["thumb"]),
        "video_url": f"/media/{record['id']}",
        "subjects": record.get("subjects"),
        "scan_job": record.get("scan_job"),
    }


def register_video(path: Path, display_name: str) -> dict:
    """Prepare a video (Live Photo / motion photo aware), save a thumbnail, return its record."""
    path = path.resolve()
    stamp = path.stat().st_mtime_ns
    with LOCK:
        for record in VIDEOS.values():  # picking the same input/ file again keeps its scan
            if record["source"] == str(path) and record["stamp"] == stamp and not record.get("retired"):
                return record
    video = prepare_source(path)
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 0
    frames = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise ValueError(f"{display_name} could not be opened as a video.")
    video_id = uuid.uuid4().hex[:12]
    folder = CACHE_DIR / video_id
    folder.mkdir(parents=True, exist_ok=True)
    scale = min(1.0, 720 / max(frame.shape[:2]))
    thumb = folder / "thumb.jpg"
    cv2.imwrite(str(thumb), cv2.resize(frame, None, fx=scale, fy=scale), [cv2.IMWRITE_JPEG_QUALITY, 85])
    record = {
        "id": video_id, "name": display_name, "source": str(path), "stamp": stamp,
        "video": str(video), "thumb": str(thumb),
        "duration": round(frames / fps, 2) if fps > 0 and frames > 0 else None,
        "scan": None, "subjects": None, "scan_job": None,
        "outputs": [], "retired": False, "cleanup_job": None,
    }
    with LOCK:
        VIDEOS[video_id] = record
    return record


# ---------------------------------------------------------------- jobs

def remove_output_directory(path: Path, parent: Path) -> None:
    """Remove one exact owned directory, never an output root or a linked directory."""
    path, parent = Path(path), Path(parent).resolve()
    target = path.resolve()
    if (target.parent != parent or target == OUTPUT_DIR.resolve() or target == CACHE_DIR.resolve()
            or path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())):
        raise ValueError("Refusing to remove a directory outside this video's outputs.")
    if target.exists():
        shutil.rmtree(target)


def remove_upload(record: dict) -> None:
    """Public mode: delete the uploaded file and a motion photo's extracted video too."""
    source = Path(record["source"]).resolve()
    if source.parent == INPUT_DIR.resolve() and source.is_file():
        source.unlink()
    video = Path(record["video"]).resolve()
    if video.parent.parent == MOTION_CACHE_DIR.resolve() and video.parent.is_dir():
        shutil.rmtree(video.parent)  # input/.motion/<hash>/ holds this one extracted video


def cleanup_work(record: dict):
    def work(job: dict) -> dict:
        # A single worker runs this after any already-running scan/analysis has exited.
        # Only paths registered for this record are used; never match names with a glob.
        update(job, stage="Removing previous results")
        for path in record.get("outputs", []):
            remove_output_directory(Path(path), OUTPUT_DIR)
        remove_output_directory(CACHE_DIR / record["id"], CACHE_DIR)
        if PUBLIC:
            remove_upload(record)
        with LOCK:
            for job_id, previous in list(JOBS.items()):
                if previous["video_id"] == record["id"] and previous["kind"] != "cleanup":
                    del JOBS[job_id]
            VIDEOS.pop(record["id"], None)
            record["scan"] = record["subjects"] = None
            record["outputs"] = []
        return {"video_id": record["id"], "cleaned": True}
    return work


def request_cleanup(record: dict) -> dict:
    with LOCK:
        previous = JOBS.get(record.get("cleanup_job"))
        if previous is not None and previous["status"] in ("queued", "running", "done"):
            return previous
        record["retired"] = True
        job = new_job("cleanup", record["id"], cleanup_work(record))
        record["cleanup_job"] = job["id"]
        return job


def new_job(kind: str, video_id: str, work) -> dict:
    job = {"id": uuid.uuid4().hex[:12], "kind": kind, "video_id": video_id, "status": "queued",
           "stage": "Waiting for the previous job", "done": 0, "total": 0, "result": None, "error": None}
    with LOCK:
        record = VIDEOS.get(video_id)
        if kind != "cleanup" and (record is None or record.get("retired")):
            raise ValueError("This video was replaced. Choose a video again.")
        JOBS[job["id"]] = job
        WORK.put((job, work))
    return job


def update(job: dict, **fields) -> None:
    with LOCK:
        job.update(fields)


def public_job(job: dict) -> dict:
    with LOCK:
        return dict(job)


def worker() -> None:
    while True:
        job, work = WORK.get()
        try:
            with LOCK:
                record = VIDEOS.get(job["video_id"])
                if job["kind"] != "cleanup" and (record is None or record.get("retired")):
                    update(job, status="cancelled", stage="Cancelled", error="This video was replaced.")
                    continue
                update(job, status="running", stage="Starting")
            result = work(job)
            update(job, status="done", stage="Done", result=result)
        except Exception as error:  # report to the page instead of killing the worker
            traceback.print_exc()
            update(job, status="error", error=str(error) or error.__class__.__name__)
        finally:
            WORK.task_done()


class ProgressTee:
    """Stand-in for sys.stdout during run(): passes output through and turns its
    progress lines into the job's stage and counts."""

    PATTERNS = [
        (re.compile(r"Loading aesthetic model"), lambda m: {"stage": "Loading the scoring model"}),
        (re.compile(r"Reading subject tracks|Sampling video frames"), lambda m: {"stage": "Reading the video"}),
        (re.compile(r"Aesthetic (\d+):"), lambda m: {"stage": "Scoring frames", "done": int(m[1]), "total": 0}),
        (re.compile(r"Metrics (\d+)/(\d+)"), lambda m: {"stage": "Checking the subject in each frame",
                                                        "done": int(m[1]), "total": int(m[2])}),
        (re.compile(r"^Done\."), lambda m: {"stage": "Saving the best frames", "done": 0, "total": 0}),
    ]

    def __init__(self, job: dict, stream):
        self.job, self.stream, self.buffer = job, stream, ""

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.buffer += text
        # Progress bars redraw with \r instead of \n: treat both as line ends.
        *lines, self.buffer = re.split(r"[\r\n]", self.buffer)
        for line in lines:
            for pattern, fields in self.PATTERNS:
                match = pattern.search(line)
                if match:
                    update(self.job, **fields(match))
                    break
        return len(text)

    def flush(self) -> None:
        self.stream.flush()

    def isatty(self) -> bool:
        return False  # libraries then print plain text instead of terminal tricks

    def __getattr__(self, name):
        # Anything else a library asks of sys.stdout (encoding, fileno, ...) comes from the real one.
        return getattr(self.stream, name)


def scan_work(record: dict):
    def work(job: dict) -> dict:
        from subject_preview import scan_subjects
        update(job, stage="Finding subjects")
        yolo_device, _ = devices()
        scan = scan_subjects(
            record["video"], str(PROJECT_DIR / "yolo26s.pt"), yolo_device, DETECTION_CONFIDENCE,
            progress=lambda done, total: update(job, done=done, total=total),
        )
        subjects = []
        for track in scan["tracks"]:
            image_url = None
            if track.get("preview") is not None:
                image = CACHE_DIR / record["id"] / f"subject_{track['id']}.jpg"
                cv2.imwrite(str(image), cv2.cvtColor(track["preview"], cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                image_url = file_url(image)
            subjects.append({"id": track["id"], "label": f"{track['label']} {track['id']}",
                             "seconds": round(track["seconds"], 1),
                             "recommended": bool(track["recommended"]), "image_url": image_url})
        with LOCK:
            record["scan"], record["subjects"] = scan, subjects
        return {"subjects": subjects}
    return work


def analyze_work(record: dict, params: dict):
    def work(job: dict) -> dict:
        from moment_finder import run
        yolo_device, aesthetic_device = devices()
        scene = params["mode"] == "scene"
        # Register the exact folder before run(), so failed partial analyses are cleaned too.
        output = (OUTPUT_DIR / f"{Path(record['video']).stem}_moments_{job['id']}").resolve()
        if output.parent != OUTPUT_DIR.resolve() or output == CACHE_DIR.resolve():
            raise ValueError("Invalid analysis output directory.")
        with LOCK:
            record.setdefault("outputs", []).append(str(output))
        args = argparse.Namespace(
            input=record["video"], output=str(output), model="yolo26s.pt",
            device=yolo_device, aesthetic_device=aesthetic_device,
            target_id=None if scene else sorted(params["subjects"]),
            scene=scene, scan=None if scene else record["scan"],
            sample_seconds=params["sample_seconds"], top_k=params["top_k"],
            min_gap=params["min_gap"], max_seconds=params["max_seconds"],
            ranking_preset=params["preset"],
        )
        original = sys.stdout
        sys.stdout = ProgressTee(job, original)
        try:
            output = Path(run(args)).resolve()
        finally:
            sys.stdout = original
        return load_results(output, record, params)
    return work


def load_results(output: Path, record: dict, params: dict) -> dict:
    with (output / "best_frames.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    def metric(row, name):
        value = row.get(name)
        return round(float(value), 3) if value not in (None, "") else None

    stem = Path(record["name"]).stem
    frames = []
    for row in rows:
        rank, timestamp = int(row["rank"]), float(row["timestamp_seconds"])
        label = time_label(timestamp)
        frames.append({
            "rank": rank, "timestamp": round(timestamp, 3), "time_label": label,
            "frame_index": int(row["frame_index"]), "score": round(float(row["score"]), 3),
            "aesthetic": metric(row, "aesthetic_normalized"), "sharpness": metric(row, "sharpness_score"),
            "visibility": metric(row, "visibility_score"), "composition": metric(row, "composition_score"),
            "image_url": file_url(output / row["image"]),
            "download_name": f"{stem}_moment{rank}_{label.replace(':', '-')}.png",
        })
    labels = {s["id"]: s["label"] for s in (record.get("subjects") or [])}
    scene = params["mode"] == "scene"
    return {
        "video": record["name"], "video_id": record["id"], "frames": frames, "output": str(output),
        "focus": "Entire scene" if scene else " + ".join(labels.get(i, f"ID {i}") for i in params["subjects"]),
        "preset": None if scene else PRESETS[params["preset"]],
    }


def parse_analysis(body: dict, record: dict) -> dict:
    mode = body.get("mode")
    if mode not in ("scene", "subjects"):
        raise ValueError("Choose Entire scene or Find subjects.")
    params = {
        "mode": mode,
        "sample_seconds": positive_number(body.get("sample_seconds", 0.333), "Sample interval"),
        "min_gap": positive_number(body.get("min_gap", 0.333), "Minimum gap", allow_zero=True),
        "top_k": int(positive_number(body.get("top_k", 5), "Top K")),
        "max_seconds": None if body.get("max_seconds") in (None, "") else positive_number(body["max_seconds"], "Max seconds"),
        "preset": body.get("preset", "balanced"),
        "subjects": [],
    }
    if params["preset"] not in PRESETS:
        raise ValueError("Choose a valid ranking preference.")
    if mode == "subjects":
        if record["scan"] is None:
            raise ValueError("Find subjects for this video first.")
        known = {track["id"] for track in record["scan"]["tracks"]}
        try:
            chosen = sorted({int(s) for s in body.get("subjects") or []})
        except (TypeError, ValueError):
            raise ValueError("Unknown subject.") from None
        if not chosen:
            raise ValueError("Tap at least one subject, or choose Entire scene.")
        if not set(chosen) <= known:
            raise ValueError("Unknown subject. Find subjects again.")
        params["subjects"] = chosen
    return params


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    server_version = "MomentFinder/1.0"

    def log_message(self, fmt, *args):
        if "/api/jobs/" not in self.path:  # polling every second would flood the console
            sys.stderr.write(f"{self.address_string()} - {fmt % args}\n")

    # -- responses
    def send_json(self, data, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def fail(self, message: str, status: int = 400) -> None:
        self.send_json({"error": message}, status)

    def send_file(self, path: Path, download_name: str | None = None, cache: bool = False) -> None:
        """Serve a file with HTTP Range support (iPhone Safari needs it to play video)."""
        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        requested = self.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested.strip())
            if not match or (not match[1] and not match[2]):
                return self.range_not_satisfiable(size)
            if match[1]:
                start = int(match[1])
                end = min(int(match[2]), size - 1) if match[2] else size - 1
            else:
                start = max(0, size - int(match[2]))
            if start > end or start >= size:
                return self.range_not_satisfiable(size)
            status = 206
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix.lower() == ".mov":
            content_type = "video/quicktime"
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download_name:
            ascii_name = "".join(c if c.isascii() and c not in '"\\' else "_" for c in download_name)
            self.send_header("Content-Disposition",
                             f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(download_name)}")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with path.open("rb") as handle:
                handle.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = handle.read(min(CHUNK, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser stopped reading (seeking in a video does this)

    def range_not_satisfiable(self, size: int) -> None:
        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
        self.send_header("Content-Range", f"bytes */{size}")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > 1024 * 1024:
            raise ValueError("Request too large.")
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            raise ValueError("Request body is not valid JSON.") from None
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object.")
        return data

    def video_record(self, video_id: str) -> dict | None:
        with LOCK:
            record = VIDEOS.get(video_id)
        if record is None:
            self.fail("This video is no longer on the server. Choose it again.", 404)
        return record

    # -- routing
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        query = parse_qs(urlparse(self.path).query)
        if path.startswith("/api/"):
            return self.api_get(path)
        if path.startswith("/files/"):
            target = (OUTPUT_DIR / path[len("/files/"):]).resolve()
            if not target.is_relative_to(OUTPUT_DIR.resolve()) or not target.is_file():
                return self.fail("Not found.", 404)
            return self.send_file(target, download_name=(query.get("download") or [None])[0], cache=True)
        if path.startswith("/media/"):
            with LOCK:
                record = VIDEOS.get(path[len("/media/"):])
            if record is None:
                return self.fail("Not found.", 404)
            return self.send_file(Path(record["video"]))
        target = (WEB_DIR / ("index.html" if path in ("", "/") else path.lstrip("/"))).resolve()
        if not target.is_relative_to(WEB_DIR.resolve()) or not target.is_file():
            target = WEB_DIR / "index.html"  # unknown paths fall back to the page
        return self.send_file(target)

    def api_get(self, path: str):
        if path == "/api/config":
            return self.send_json({"public": PUBLIC, "max_upload_mb": MAX_UPLOAD_BYTES // 1024 ** 2})
        if path == "/api/inputs":
            if PUBLIC:
                return self.fail("The input folder is not available on the public demo.", 403)
            return self.send_json({"files": list_input_files()})
        if path.startswith("/api/jobs/"):
            with LOCK:
                job = JOBS.get(path[len("/api/jobs/"):])
            if job is None:
                return self.fail("This job is no longer on the server (was it restarted?).", 404)
            return self.send_json(public_job(job))
        if path.startswith("/api/videos/"):
            record = self.video_record(path[len("/api/videos/"):])
            if record is not None:
                self.send_json(public_video(record))
            return
        self.fail("Not found.", 404)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/upload":
                return self.upload()
            if path == "/api/inputs/use":
                if PUBLIC:
                    return self.fail("The input folder is not available on the public demo.", 403)
                name = str(self.read_json().get("name") or "")
                target = (INPUT_DIR / name).resolve()
                if not name or target.parent != INPUT_DIR.resolve() or not target.is_file():
                    return self.fail("That file is not in input/.")
                return self.send_json(public_video(register_video(target, target.name)))
            match = re.fullmatch(r"/api/videos/([0-9a-f]{12})/(scan|analyze|cleanup)", path)
            if match:
                record = self.video_record(match[1])
                if record is None:
                    return
                if match[2] == "cleanup":
                    return self.send_json(public_job(request_cleanup(record)))
                if record.get("retired"):
                    return self.fail("This video was replaced. Choose a video again.", 409)
                if match[2] == "scan":
                    return self.start_scan(record)
                params = parse_analysis(self.read_json(), record)
                return self.send_json(public_job(new_job("analyze", record["id"], analyze_work(record, params))))
            self.fail("Not found.", 404)
        except ValueError as error:
            self.fail(str(error))

    def start_scan(self, record: dict):
        with LOCK:
            running = record.get("scan_job")
            job = JOBS.get(running) if running else None
        if record["subjects"] is not None:
            return self.send_json({"job": None, "subjects": record["subjects"]})
        if job is not None and job["status"] in ("queued", "running"):
            return self.send_json({"job": public_job(job), "subjects": None})
        job = new_job("scan", record["id"], scan_work(record))
        with LOCK:
            record["scan_job"] = job["id"]
        self.send_json({"job": public_job(job), "subjects": None})

    def upload(self):
        """The page sends the file itself as the request body (no multipart form),
        with its name in ?name=, so the server needs no extra library."""
        name = (parse_qs(urlparse(self.path).query).get("name") or ["upload.mp4"])[0]
        length = int(self.headers.get("Content-Length") or 0)
        suffix = Path(name).suffix.lower()
        if suffix not in UPLOAD_EXTENSIONS:
            self.close_connection = True
            return self.fail(f"{suffix or 'This file type'} is not supported. Upload a video, "
                             "an iPhone Live Photo (.MOV) or an Android motion photo (.jpg).")
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            self.close_connection = True
            return self.fail(f"The file is empty or larger than {MAX_UPLOAD_BYTES // 1024 ** 2} MB.",
                             413 if length > 0 else 400)
        INPUT_DIR.mkdir(parents=True, exist_ok=True)
        destination = INPUT_DIR / safe_upload_name(name)
        remaining = length
        with destination.open("wb") as handle:
            while remaining > 0:
                chunk = self.rfile.read(min(CHUNK, remaining))
                if not chunk:
                    break
                handle.write(chunk)
                remaining -= len(chunk)
        if remaining > 0:
            destination.unlink(missing_ok=True)
            self.close_connection = True
            return self.fail("The upload was interrupted. Try again.")
        phone = phone_of(self.headers.get("User-Agent", ""))
        details = describe(destination.read_bytes()) if suffix in PHOTO_EXTENSIONS else {}
        print(f"Upload: {name!r} {length} bytes, browser type {self.headers.get('X-File-Type') or '?'}, "
              f"phone {phone}" + (f", photo {details}" if details else ""), flush=True)
        try:
            record = register_video(destination, Path(name).name)
        except ValueError as error:
            if PUBLIC:  # a visitor's photo: do not keep it
                destination.unlink(missing_ok=True)
                print(f"  rejected and deleted: {error}", flush=True)
            else:
                REJECTED_DIR.mkdir(parents=True, exist_ok=True)
                destination.replace(REJECTED_DIR / destination.name)
                print(f"  rejected, kept as {REJECTED_DIR / destination.name}: {error}", flush=True)
            if details and not details["video_bytes"]:
                return self.fail(no_video_message(Path(name).name, phone))
            return self.fail(str(error))
        self.send_json(public_video(record))


def lan_addresses() -> list[str]:
    addresses = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))  # picks the outgoing interface; sends nothing
            addresses.add(probe.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addresses.add(info[4][0])
    except OSError:
        pass
    return sorted(a for a in addresses if not a.startswith("127."))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="0.0.0.0", help="0.0.0.0 lets phones on the same network connect")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    threading.Thread(target=worker, daemon=True, name="moment-finder-worker").start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"Moment Finder is running on this computer: http://localhost:{args.port}")
    for address in lan_addresses():
        print(f"  On a phone on the same Wi-Fi/hotspot:  http://{address}:{args.port}")
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
