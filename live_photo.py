"""Accept Live Photos and motion photos as input videos.

iPhone Live Photo
    Copied to Windows it is two files: IMG_1234.HEIC (the still image) and
    IMG_1234.MOV (about 3 s of video). The .MOV is an ordinary video and is
    analysed as it is. The .HEIC holds no video, so it is swapped for the .MOV
    with the same name in the same folder.

Android motion photo
    One JPEG or HEIC with an MP4 stored after the image data (Google "Motion Photos",
    e.g. PXL_*.MP.jpg or MVIMG_*.jpg, HEIC ones in an "mpvd" box; Samsung "Motion
    photo", which is a .heic when "High efficiency pictures" is on). The MP4 is cut
    out into input/.motion/ and that file is analysed.

Phones and browsers
    iPhone Safari uploads only the still image of a Live Photo (as .jpeg), so no
    video reaches the server: save it as a video in Photos first. Android browsers
    hand over the photo file itself, so a motion photo keeps its video.

prepare_source() turns any accepted input into a video path that OpenCV and
FFmpeg can open; ordinary videos are returned unchanged.
"""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MOTION_CACHE_DIR = PROJECT_DIR / "input" / ".motion"

VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm"}
MOTION_PHOTO_EXTENSIONS = {".jpg", ".jpeg"}
LIVE_PHOTO_STILL_EXTENSIONS = {".heic", ".heif"}  # iPhone still, or a Samsung motion photo
PHOTO_EXTENSIONS = MOTION_PHOTO_EXTENSIONS | LIVE_PHOTO_STILL_EXTENSIONS


def _mp4_end(data: bytes, start: int) -> int | None:
    """Walk the top-level MP4 boxes from ``start``.

    Returns the offset just past the last box when they form a video file
    (ftyp first, then moov and mdat somewhere), otherwise None. Bytes after the
    last valid box, such as Samsung's trailer, are left out.
    """
    size_total = len(data)
    position = start
    kinds = []
    while position + 8 <= size_total:
        size, kind = struct.unpack_from(">I4s", data, position)
        header = 8
        if size == 1:  # 64-bit box size follows the type
            if position + 16 > size_total:
                break
            size = struct.unpack_from(">Q", data, position + 8)[0]
            header = 16
        elif size == 0:  # box runs to the end of the file
            size = size_total - position
        if size < header or position + size > size_total or not all(32 < b < 127 for b in kind):
            break
        kinds.append(kind)
        position += size
    if kinds and kinds[0] == b"ftyp" and b"moov" in kinds and b"mdat" in kinds:
        return position
    return None


def _is_heif(data: bytes) -> bool:
    return data[4:8] == b"ftyp" and data[8:12] in (b"heic", b"heix", b"heim", b"heis", b"mif1", b"msf1", b"avif")


def find_embedded_mp4(data: bytes) -> tuple[int, int] | None:
    """Return (start, end) of the MP4 inside a JPEG or HEIC motion photo, or None.

    The search starts after byte 6, so a HEIC's own ftyp box (at byte 4) is skipped;
    the HEIC's boxes have no moov, so they can never pass for the video either.
    """
    if not (data.startswith(b"\xff\xd8") or _is_heif(data)):
        return None
    index = data.find(b"ftyp", 6)
    while index != -1:
        end = _mp4_end(data, index - 4)
        if end is not None:
            return index - 4, end
        index = data.find(b"ftyp", index + 1)
    return None


def describe(data: bytes) -> dict:
    """What a photo file holds, for diagnosing uploads that carry no video."""
    if data.startswith(b"\xff\xd8"):
        container = "jpeg"
    elif data[4:8] == b"ftyp":
        container = "isobmff:" + data[8:12].decode("latin-1")
    else:
        container = "unknown"
    brands, index = [], data.find(b"ftyp")
    while index != -1 and len(brands) < 6:
        brands.append(f"{index - 4}:{data[index + 4:index + 8].decode('latin-1', 'replace')}")
        index = data.find(b"ftyp", index + 1)
    found = find_embedded_mp4(data)
    return {
        "bytes": len(data),
        "container": container,
        "ftyp_boxes": brands,
        "samsung_marker": b"MotionPhoto_Data" in data,
        "mpvd_box": b"mpvd" in data,
        "xmp_motion_photo": any(key in data for key in (b"GCamera:MotionPhoto", b"GCamera:MicroVideo", b"Camera:MotionPhoto")),
        "video_bytes": found[1] - found[0] if found else 0,
    }


def is_motion_photo(path: str | Path) -> bool:
    path = Path(path)
    if path.suffix.lower() not in PHOTO_EXTENSIONS or not path.is_file():
        return False
    return find_embedded_mp4(path.read_bytes()) is not None


def extract_motion_video(path: str | Path, cache_dir: str | Path = MOTION_CACHE_DIR) -> Path:
    """Write the video of a motion photo to cache_dir and return its path.

    The folder name is a hash of the video bytes, so the same photo is extracted
    once and two photos with the same file name never overwrite each other. The
    file keeps the photo's name, so output folders are named after the photo.
    """
    path = Path(path)
    data = path.read_bytes()
    found = find_embedded_mp4(data)
    if found is None:
        raise ValueError(
            f"{path.name} has no video inside. Only motion photos can be analysed "
            "(Motion photo turned on when the picture was taken)."
        )
    start, end = found
    video = data[start:end]
    destination = Path(cache_dir) / hashlib.sha1(video).hexdigest()[:12] / f"{path.stem}.mp4"
    if not destination.is_file() or destination.stat().st_size != len(video):
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(".part")
        partial.write_bytes(video)
        partial.replace(destination)
    return destination.resolve()


def _live_photo_video(still: Path) -> Path | None:
    """The .MOV next to an iPhone Live Photo still, matched by file name."""
    for candidate in still.parent.iterdir():
        if candidate.stem == still.stem and candidate.suffix.lower() == ".mov" and candidate.is_file():
            return candidate.resolve()
    return None


def prepare_source(path: str | Path, cache_dir: str | Path = MOTION_CACHE_DIR) -> Path:
    """Return a video path for a video, Live Photo still or motion photo."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in LIVE_PHOTO_STILL_EXTENSIONS:
        video = _live_photo_video(path)
        if video is not None:  # iPhone Live Photo copied to a computer: .HEIC + .MOV
            print(f"Live Photo: using {video.name} for {path.name}.", flush=True)
            return video
        if is_motion_photo(path):  # Samsung / Google motion photo saved as HEIC
            video = extract_motion_video(path, cache_dir)
            print(f"Motion photo: extracted the video of {path.name} to {video}.", flush=True)
            return video
        raise ValueError(
            f"{path.name} has no video inside. For an iPhone Live Photo use the .MOV file "
            f"with the same name ({path.stem}.MOV); for a Samsung photo, turn on Motion photo."
        )
    if suffix in MOTION_PHOTO_EXTENSIONS:
        video = extract_motion_video(path, cache_dir)
        print(f"Motion photo: extracted the video of {path.name} to {video}.", flush=True)
        return video
    return path
