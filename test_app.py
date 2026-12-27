import hashlib
import subprocess
import time
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as web
import library
import pipeline

RATE = "60000/1001"
FPS = 60000 / 1001


def numbered_video(path, frames):
    """Each frame shows its own number as 10 black or white blocks."""
    n = np.arange(frames)
    bits = ((n[:, None] >> np.arange(10)) & 1).astype(np.uint8) * 255
    raw = np.repeat(np.repeat(bits[:, None, :], 90, 1), 32, 2)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "320x90",
                    "-r", RATE, "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                   input=raw.tobytes(), check=True)


def number(picture):
    gray = np.asarray(picture, float)
    gray = gray.mean(2) if gray.ndim == 3 else gray
    h, w = gray.shape
    return sum(1 << k for k in range(10) if gray[h // 2, int((k + .5) * w / 10)] > 127)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "DATA", tmp_path / "data")
    monkeypatch.setattr(web, "comparer", web.Comparer())
    web.comparer.model = ("fake", "cpu")
    return TestClient(web.app, base_url="http://localhost")


def add(client, path):
    data = path.read_bytes()
    vid = hashlib.sha256(data).hexdigest()
    assert client.get(f"/api/videos/{vid}").json()["state"] == "missing"
    assert client.put(f"/api/videos/{vid}?name={path.name}&size={len(data)}", content=data).status_code == 200
    for _ in range(200):
        status = client.get(f"/api/videos/{vid}").json()
        if status["state"] != "preparing":
            return vid, status
        time.sleep(.05)


def test_frames_are_exact(client, tmp_path):
    numbered_video(tmp_path / "a.mp4", 900)
    vid, info = add(client, tmp_path / "a.mp4")
    assert (info["state"], info["name"], info["frames"]) == ("ready", "a.mp4", 900)
    assert info["fps"] == pytest.approx(FPS)
    assert not library.Video(vid).upload.exists()
    for n in (0, 1, 2, 11, 12, 13, 457, 898, 899):
        picture = Image.open(BytesIO(client.get(f"/api/videos/{vid}/frames/{n}.jpg").content))
        assert number(picture) == n
    # What the model gets every 0.1 s is what a player shows at that moment.
    for start in (0, 7.3):
        got = [number(f) for b in pipeline.read_frames(library.Video(vid).preview, start, start + 5) for f in b]
        want = [int((start + k / 10) * FPS + 1e-6) for k in range(50)]
        assert np.abs(np.array(got[:50]) - want).max() <= 1


def test_points_are_saved_and_checked(client, tmp_path):
    numbered_video(tmp_path / "a.mp4", 300)
    vid, info = add(client, tmp_path / "a.mp4")
    assert info["start"] is None and info["finish"] is None
    url = f"/api/videos/{vid}"
    assert client.put(url + "/points", json={"start": 31, "finish": 250}).status_code == 200
    again = client.get(url).json()
    assert (again["start"], again["finish"]) == (31, 250)
    assert client.put(url + "/points", json={"start": 250, "finish": 31}).status_code == 400
    assert client.put(url + "/points", json={"start": 0, "finish": 300}).status_code == 400
    assert client.get(url).json()["start"] == 31


def test_bad_file_is_explained(client, tmp_path):
    (tmp_path / "x.mp4").write_text("not a video")
    _, status = add(client, tmp_path / "x.mp4")
    assert status["state"] == "error" and "isn't a video" in status["error"]


def test_only_new_parts_are_embedded(client, tmp_path, monkeypatch):
    asked = []

    def fake(path, start, end, model, device):
        asked.append((round(start, 1), round(end - .15, 1)))
        for b in pipeline.read_frames(path, start, end):
            yield np.stack([np.full(3, number(f), np.float32) for f in b])

    monkeypatch.setattr(pipeline, "embed_batches", fake)
    numbered_video(tmp_path / "a.mp4", 900)
    vid, _ = add(client, tmp_path / "a.mp4")
    video = library.Video(vid)

    def get(start, finish):
        return video.embeddings_between(start, finish, lambda: ("m", "cpu"), lambda *a: None)

    rows = get(3.02, 8.0)
    assert asked == [(3.0, 8.0)]
    assert len(rows) == 51
    # The value is the frame number, so it tells which moment each row describes.
    assert np.abs(rows[:, 0] / FPS - np.linspace(3.02, 8.0, 51)).max() < .03
    asked.clear()
    get(3.5, 7.0)
    assert asked == []
    get(2.0, 9.0)
    assert asked == [(2.0, 2.9), (8.1, 9.0)]
    asked.clear()
    whole = get(0, 899 / FPS)
    assert not np.isnan(whole).any()


def test_compare_needs_points_then_uses_them(client, tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    scenes = rng.normal(size=(200, 32)).astype(np.float32)
    videos = []
    for name, lag in (("a", 0), ("b", 60)):
        numbered_video(tmp_path / f"{name}.mp4", 900 + lag)
        videos.append(add(client, tmp_path / f"{name}.mp4")[0])
    lags = dict(zip(videos, (0, 60)))

    def fake(path, start, end, model, device):  # B sees the same as A, 60 frames later
        for b in pipeline.read_frames(path, start, end):
            pos = np.array([max(number(f) - lags[path.parent.name], 0) / 10 for f in b])
            k = pos.astype(int)
            yield (scenes[k].T * (1 - pos + k) + scenes[k + 1].T * (pos - k)).T.astype(np.float32)

    monkeypatch.setattr(pipeline, "embed_batches", fake)
    url = "/api/compare?a={}&b={}".format(*videos)
    assert "start and finish of run A" in client.get(url).json()["detail"]

    def compare(points):
        for vid, (start, finish) in zip(videos, points):
            client.put(f"/api/videos/{vid}/points", json={"start": start, "finish": finish})
        for _ in range(200):
            r = client.get(url).json()
            if r["state"] != "running":
                return r
            time.sleep(.02)

    r = compare([(60, 780), (120, 840)])
    assert r["state"] == "done", r
    gap = np.array(r["time_b"]) - r["time_a"]
    assert np.abs(gap).max() < .06
    # B starts 30 frames too early: it is behind by half a second from then on.
    r = compare([(60, 780), (90, 840)])
    gap = np.array(r["time_b"]) - r["time_a"]
    assert gap[0] == 0 and abs(np.median(gap) - 30 / FPS) < .06
    assert r["time_a"][-1] == pytest.approx(720 / FPS, abs=1e-3)
    assert r["time_b"][-1] == pytest.approx(750 / FPS, abs=1e-3)


def test_other_hosts_are_refused(client):
    assert client.get("/api/session", headers={"host": "evil.example"}).status_code == 400
    assert client.get("/api/videos/..%2f..%2fetc").status_code == 404
