"""Align two runs of the same track by what the camera sees.

frames -> DINOv2 embeddings -> similarity matrix -> dynamic time warping -> time gap

Two clocks are used. "Video time" is what a video player shows. "Run time"
starts at 0 at the start gate, so run time = video time - start trim.
"""

import os
import subprocess
import sys
from dataclasses import dataclass

# Some image-resize operations are missing on Apple GPUs in older PyTorch
# versions. This lets those few run on the CPU. Must be set before torch loads.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np

FPS = 10
SIZE = 224
# Meta's own release, fixed to one version so a change there can't break this.
MODEL_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
MODELS = {"small": "dinov2_vits14", "base": "dinov2_vitb14"}


class PipelineError(Exception):
    """Something the user can fix. The message is shown as is."""


# ---------- 1. frames ----------

def video_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=duration:format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True)
    values = [v for v in out.stdout.split() if v != "N/A"]
    if out.returncode != 0 or not values:
        raise PipelineError(f"Could not read {path} as a video. {out.stderr.strip()}")
    return float(values[0])


def read_frames(path, start, end, batch=32):
    """Yield batches of small RGB frames, FPS per second, between two video times."""
    # The whole wide picture is squeezed into a square. Cropping would throw
    # away the sides, which is where most of the trackside detail is.
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if sys.platform == "darwin":
        cmd += ["-hwaccel", "auto"]
    cmd += ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(path),
            "-map", "0:v:0",
            # round=up picks the frame a player would be showing at that moment.
            "-vf", f"fps={FPS}:start_time=0:round=up,scale={SIZE}:{SIZE}:flags=area",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    frame_bytes = SIZE * SIZE * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        while data := proc.stdout.read(frame_bytes * batch):
            n = len(data) // frame_bytes
            yield np.frombuffer(data[:n * frame_bytes], np.uint8).reshape(n, SIZE, SIZE, 3)
        if proc.wait() != 0:
            raise PipelineError(f"ffmpeg could not read {path} (see its message above).")
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()


# ---------- 2. embeddings ----------

def load_model(name="small"):
    import warnings

    import torch

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="xFormers")  # an optional speed-up for other hardware
        model = torch.hub.load(MODEL_REPO, MODELS[name], trust_repo=True, skip_validation=True, verbose=False)
    return model.eval().to(device), device


def embed_batches(path, start, end, model, device):
    """Yield one row of numbers per frame, describing what the frame shows."""
    import torch
    from torch.nn.functional import normalize

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    for frames in read_frames(path, start, end):
        with torch.inference_mode():
            x = torch.from_numpy(frames.copy()).to(device).permute(0, 3, 1, 2).float() / 255
            out = model.forward_features((x - mean) / std)
            # Whole-image summary plus the average of the local patches.
            both = torch.cat([normalize(out["x_norm_clstoken"], dim=1),
                              normalize(out["x_norm_patchtokens"].mean(1), dim=1)], dim=1)
            rows = both.float().cpu().numpy()
        yield rows


def embed_video(path, start, end, model, device, progress=None):
    rows, done = [], 0
    for batch in embed_batches(path, start, end, model, device):
        rows.append(batch)
        done += len(batch)
        if progress:
            progress(done, round((end - start) * FPS))
    if done < FPS:
        raise PipelineError(f"Got only {done} frames from {path}. Check the trim times.")
    return np.concatenate(rows)


# ---------- 3. similarity ----------

def similarity_matrix(a, b, context_s=1.0):
    """Cosine similarity of every A frame (rows) with every B frame (columns)."""
    def prepare(x):
        # Every frame shares a lot: the bars, the gloves, the light that day.
        # Removing each video's average leaves what differs along the track.
        x = x - x.mean(0)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

    sim = prepare(a) @ prepare(b).T
    # One blurred frame can look like anywhere. Average each match with its
    # neighbours in time, so short sequences are compared, not single frames.
    half = round(context_s * FPS / 2)
    total, count = np.zeros_like(sim), np.zeros_like(sim)
    n, m = sim.shape
    for k in range(-half, half + 1):
        if abs(k) >= min(n, m):
            continue
        dst = slice(max(0, -k), min(n, n - k)), slice(max(0, -k), min(m, m - k))
        src = slice(max(0, k), min(n, n + k)), slice(max(0, k), min(m, m + k))
        total[dst] += sim[src]
        count[dst] += 1
    return total / count


# ---------- 4. dynamic time warping ----------

def warp_path(sim, band_s=8.0, step_penalty=0.05):
    """Best forward-only path from corner to corner. Returns (i, j) frame pairs.

    band_s: how far, in seconds, the path may stray from the straight line
    between the two corners.
    step_penalty: small cost for one video standing still while the other moves.
    """
    n, m = sim.shape
    cost = (1.0 - sim).astype(float)
    slope = (m - 1) / max(n - 1, 1)
    band = max(band_s * FPS, slope + 1)
    total = np.full((n, m), np.inf)
    came = np.zeros((n, m), np.int8)  # 0 both moved, 1 only A moved, 2 only B moved
    total[0, 0] = cost[0, 0]
    for i in range(n):
        lo = max(0, int(np.ceil(i * slope - band)))
        hi = min(m - 1, int(np.floor(i * slope + band)))
        prev = total[i - 1].tolist() if i else None
        row, crow, left = total[i], cost[i].tolist(), np.inf
        for j in range(lo, hi + 1):
            if i == 0 and j == 0:
                left = row[0]
                continue
            c = crow[j]
            # The diagonal covers two steps at once, so it counts twice.
            # Otherwise the path would cut corners just to be shorter.
            best = prev[j - 1] + 2 * c if i and j else np.inf
            move = 0
            if i and prev[j] + c + step_penalty < best:
                best, move = prev[j] + c + step_penalty, 1
            if left + c + step_penalty < best:
                best, move = left + c + step_penalty, 2
            row[j] = left = best
            came[i, j] = move
    i, j = n - 1, m - 1
    path = [(i, j)]
    while i or j:
        move = came[i, j]
        i, j = i - (move != 2), j - (move != 1)
        path.append((i, j))
    return np.array(path[::-1])


# ---------- 5. time gap ----------

@dataclass
class Alignment:
    time_a: np.ndarray   # run time in A, one entry per A frame
    time_b: np.ndarray   # run time in B at the same spot
    gap: np.ndarray      # time_b - time_a. Above 0: A got there sooner
    path: np.ndarray     # raw frame pairs, before smoothing
    band_hit: float      # share of the path squashed against the band limit

    def b_at(self, t):
        return np.interp(t, self.time_a, self.time_b)


def align(emb_a, emb_b, len_a=None, len_b=None, band_s=8.0, smooth_s=0.5):
    """len_a, len_b: exact seconds from the first to the last row, when the rows
    are not spaced at exactly FPS."""
    sim = similarity_matrix(emb_a, emb_b)
    path = warp_path(sim, band_s)
    i, j = path[:, 0], path[:, 1]
    n, m = sim.shape

    matched = np.bincount(i, weights=j, minlength=n) / np.bincount(i, minlength=n)
    matched[0], matched[-1] = 0, m - 1
    steps = np.arange(n)
    matched = steps + smooth(matched - steps, smooth_s * FPS)
    matched = np.maximum.accumulate(np.clip(matched, 0, m - 1))

    off_line = np.abs(j - i * (m - 1) / max(n - 1, 1))
    time_a = steps * ((n - 1) / FPS if len_a is None else len_a) / (n - 1)
    time_b = matched * ((m - 1) / FPS if len_b is None else len_b) / (m - 1)
    return Alignment(time_a, time_b, time_b - time_a, path,
                     float(np.mean(off_line >= band_s * FPS - 1))), sim


def smooth(x, sigma):
    """Gaussian smoothing that leaves the first and last values where they are."""
    half = min(int(3 * sigma), len(x) - 1)
    if half < 1:
        return x
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    padded = np.pad(x, half, mode="reflect", reflect_type="odd")
    return np.convolve(padded, k / k.sum(), mode="valid")
