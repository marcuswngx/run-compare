"""Everything kept on disk between visits: videos, start/finish points, embeddings.

data/<video id>/preview.mp4      small copy the page plays, every frame kept
data/<video id>/info.json        name, frame rate, start and finish frame
data/<video id>/embeddings.npy   one row per 0.1 s of video, NaN where not computed yet
data/session.json                which two videos were open, and the sector markers
"""

import json
import os
import re
import subprocess
import sys
import threading
from fractions import Fraction
from pathlib import Path

import numpy as np

import pipeline
from pipeline import FPS, PipelineError

DATA = Path(os.environ.get("RUN_COMPARE_DATA", Path(__file__).parent / "data"))
ID = re.compile(r"[0-9a-f]{64}")
_lock = threading.Lock()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


# ---------- the two open videos and their sector markers ----------

def session():
    return read_json(DATA / "session.json", {"a": None, "b": None, "sectors": {}})


def save_session(value):
    with _lock:
        write_json(DATA / "session.json", value)


# ---------- one video ----------

class Video:
    def __init__(self, video_id):
        if not ID.fullmatch(video_id):
            raise KeyError(video_id)
        self.id = video_id
        self.dir = DATA / video_id
        self.upload = self.dir / "upload"
        self.name_file = self.dir / "name.txt"
        self.preview = self.dir / "preview.mp4"
        self._embeddings = self.dir / "embeddings.npy"

    @property
    def info(self):
        return read_json(self.dir / "info.json")

    def save_points(self, start, finish):
        with _lock:
            info = self.info
            last = info["frames"] - 1
            for point in (start, finish):
                if point is not None and not 0 <= point <= last:
                    raise PipelineError("That point is outside the video.")
            if start is not None and finish is not None and start >= finish:
                raise PipelineError("The start has to be before the finish.")
            info.update(start=start, finish=finish)
            write_json(self.dir / "info.json", info)
            return info

    def prepare(self, progress):
        """Make the small copy the page plays, then drop the big upload.

        GoPro files are too heavy to scrub two at a time. This copy keeps every
        frame, evenly spaced, so frame number n is always at n / fps seconds.
        """
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=r_frame_rate,avg_frame_rate", "-of", "json", str(self.upload)],
            capture_output=True, text=True)
        streams = json.loads(probe.stdout or "{}").get("streams")
        if not streams:
            raise PipelineError("That file isn't a video ffmpeg can read.")
        rate = streams[0]["r_frame_rate"]
        if not 1 <= Fraction(rate) <= 240:  # odd files report a made-up number here
            rate = streams[0]["avg_frame_rate"]
        length = pipeline.video_duration(self.upload)

        part = self.dir / "preview.part.mp4"
        cmd = ["ffmpeg", "-y", "-v", "error", "-nostdin", "-progress", "pipe:1"]
        if sys.platform == "darwin":
            cmd += ["-hwaccel", "auto"]
        cmd += ["-i", str(self.upload), "-map", "0:v:0", "-map_metadata", "-1",
                "-vf", "setpts=PTS-STARTPTS,scale=960:-2", "-r", rate, "-fps_mode", "cfr",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                # Key frames close together and no reordering: quick, exact frame steps.
                "-g", "12", "-bf", "0", "-movflags", "+faststart", str(part)]
        with open(self.dir / "ffmpeg.log", "w+") as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True)
            for line in proc.stdout:
                key, _, value = line.strip().partition("=")
                if key == "out_time_us" and value.isdigit():
                    progress(min(int(value) / 1e6 / length, 1))
            if proc.wait() != 0:
                log.seek(0)
                raise PipelineError("ffmpeg could not convert that video. " + log.read()[-300:])

        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=r_frame_rate,nb_frames", "-of", "json", str(part)],
            capture_output=True, text=True, check=True)
        stream = json.loads(out.stdout)["streams"][0]
        part.replace(self.preview)
        write_json(self.dir / "info.json", {
            "id": self.id, "name": self.name_file.read_text(), "fps": float(Fraction(stream["r_frame_rate"])),
            "frames": int(stream["nb_frames"]), "start": None, "finish": None})
        self.upload.unlink()

    def still(self, frame):
        info = self.info
        frame = min(max(frame, 0), info["frames"] - 1)
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(frame - .5, 0) / info['fps']:.6f}",
             "-i", str(self.preview), "-frames:v", "1", "-vf", "scale=480:-2",
             "-q:v", "3", "-f", "image2pipe", "-c:v", "mjpeg", "-"], capture_output=True)
        if not out.stdout:
            raise PipelineError("Could not read that frame.")
        return out.stdout

    def embeddings_between(self, start, finish, get_model, progress):
        """Embeddings evenly spaced from start to finish (seconds), both included.

        They are stored on a fixed 0.1 s grid over the whole video, so moving a
        point only costs the bit of video that hasn't been looked at before.
        """
        info = self.info
        size = int((info["frames"] - 1) / info["fps"] * FPS + 1e-6) + 1
        try:
            grid = np.load(self._embeddings)
        except (FileNotFoundError, ValueError, EOFError):
            grid = None
        first = max(int(start * FPS), 0)
        last = min(int(np.ceil(finish * FPS - 1e-6)), size - 1)

        have = np.zeros(size, bool) if grid is None else ~np.isnan(grid[:, 0])
        missing = [k for k in range(first, last + 1) if not have[k]]
        runs = []
        for k in missing:
            if runs and k == runs[-1][1] + 1:
                runs[-1][1] = k
            else:
                runs.append([k, k])
        done = 0
        try:
            for lo, hi in runs:
                model, device = get_model()
                at = lo
                for rows in pipeline.embed_batches(self.preview, lo / FPS, (hi + 1.5) / FPS, model, device):
                    rows = rows[:hi + 1 - at]
                    if grid is None:
                        grid = np.full((size, rows.shape[1]), np.nan, np.float32)
                    grid[at:at + len(rows)] = rows
                    at += len(rows)
                    done += len(rows)
                    progress(done, len(missing))
                if at == lo or hi - at >= 2:
                    raise PipelineError(f"Could not read all of {info['name']}.")
                grid[at:hi + 1] = grid[at - 1]  # the very last step can fall off the end
        finally:
            if done:  # also when interrupted, so the work isn't lost
                tmp = self.dir / "embeddings.tmp.npy"
                np.save(tmp, grid)
                tmp.replace(self._embeddings)

        # The points can fall between two grid steps. Blend the neighbours.
        count = max(round((finish - start) * FPS), 1) + 1
        pos = np.clip(np.linspace(start, finish, count) * FPS, first, last)
        k = np.minimum(pos.astype(int), last - 1)
        f = (pos - k)[:, None].astype(np.float32)
        return grid[k] * (1 - f) + grid[k + 1] * f
