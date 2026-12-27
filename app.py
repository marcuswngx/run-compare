"""The web app. Start it with: uv run app.py"""

import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

import library
import pipeline
from library import Video

PORT = 8321
MIN_RUN_S = 2
STATIC = Path(__file__).parent / "static"

app = FastAPI()
# Only this computer may talk to the app, whatever address a web page uses.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.exception_handler(pipeline.PipelineError)
def show_error(_, error):
    return JSONResponse({"detail": str(error)}, 400)


def get_video(video_id):
    try:
        return Video(video_id)
    except KeyError:
        raise HTTPException(404, "No such video.") from None


def ready_video(video_id):
    video = get_video(video_id)
    if not video.preview.exists() or not video.info:
        raise HTTPException(404, "No such video.")
    return video


# ---------- the open pair ----------

class Session(BaseModel):
    a: str | None = None
    b: str | None = None
    sectors: dict[str, list[float]] = {}


@app.get("/api/session")
def read_session():
    return library.session()


@app.put("/api/session")
def write_session(session: Session):
    library.save_session(session.model_dump())


# ---------- videos ----------

preparing = {}  # video id -> {"progress": 0..1} or {"error": "..."}
preparing_lock = threading.Lock()


def start_preparing(video):
    with preparing_lock:
        job = preparing.get(video.id)
        if job and "error" not in job:
            return
        job = preparing[video.id] = {"progress": 0}

    def work():
        try:
            video.prepare(lambda p: job.update(progress=p))
            preparing.pop(video.id, None)
        except Exception as e:
            video.upload.unlink(missing_ok=True)
            job["error"] = str(e) if isinstance(e, pipeline.PipelineError) else f"Something broke: {e!r}"

    threading.Thread(target=work, daemon=True).start()


@app.get("/api/videos/{video_id}")
def video_status(video_id: str):
    video = get_video(video_id)
    job = preparing.get(video_id)
    if video.preview.exists() and video.info:
        return {"state": "ready", **video.info}
    if job is None and video.upload.exists():  # the app was closed halfway
        start_preparing(video)
        job = {"progress": 0}
    if job and "error" in job:
        preparing.pop(video_id, None)
        return {"state": "error", "error": job["error"]}
    if job:
        return {"state": "preparing", "progress": job["progress"]}
    return {"state": "missing"}


@app.put("/api/videos/{video_id}")
async def upload_video(video_id: str, name: str, size: int, request: Request):
    video = get_video(video_id)
    video.dir.mkdir(parents=True, exist_ok=True)
    part = video.dir / "upload.part"
    try:
        with open(part, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        if part.stat().st_size != size:
            raise HTTPException(400, "The upload was cut off. Try again.")
        video.name_file.write_text(name)
        part.replace(video.upload)
    finally:
        part.unlink(missing_ok=True)
    start_preparing(video)


class Points(BaseModel):
    start: int | None
    finish: int | None


@app.put("/api/videos/{video_id}/points")
def save_points(video_id: str, points: Points):
    return ready_video(video_id).save_points(points.start, points.finish)


@app.get("/api/videos/{video_id}/preview.mp4")
def preview(video_id: str):
    return FileResponse(ready_video(video_id).preview, media_type="video/mp4")


@app.get("/api/videos/{video_id}/frames/{frame}.jpg")
def still(video_id: str, frame: int):
    return Response(ready_video(video_id).still(frame), media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=31536000, immutable"})


# ---------- comparing ----------

class Superseded(Exception):
    """The points moved while this comparison was running."""


class Comparer:
    """Runs one comparison at a time. A newer request replaces the current one."""

    def __init__(self):
        self.lock = threading.Lock()   # guards job
        self.busy = threading.Lock()   # held while the model works
        self.job = None
        self.model = None

    def get_model(self):
        if self.model is None:
            self.model = pipeline.load_model()
        return self.model

    def status(self, key):
        with self.lock:
            if self.job is None or self.job["key"] != key:
                self.job = {"key": key, "state": "running", "message": "Comparing"}
                threading.Thread(target=self.work, args=(self.job,), daemon=True).start()
            job = self.job
            if job["state"] == "failed":
                self.job = None  # reported once, so asking again tries again
            return {k: v for k, v in job.items() if k != "key"}

    def work(self, job):
        try:
            with self.busy:
                self.say(job, "Comparing")
                job.update(self.compare(job), state="done")
        except Superseded:
            pass
        except pipeline.PipelineError as e:
            job.update(state="failed", message=str(e))
        except Exception as e:
            job.update(state="failed", message=f"Something broke: {e!r}")

    def say(self, job, message):
        if self.job is not job:
            raise Superseded
        job["message"] = message

    def compare(self, job):
        rows, lengths = [], []
        for side, (video_id, start, finish) in zip("AB", job["key"]):
            video = Video(video_id)
            fps = video.info["fps"]

            def model():
                if self.model is None:
                    self.say(job, "Loading the vision model (the first time, it downloads it)")
                return self.get_model()

            rows.append(video.embeddings_between(
                start / fps, finish / fps, model,
                lambda done, total: self.say(job, f"Looking at run {side}: {done / total:.0%}")))
            lengths.append((finish - start) / fps)
        self.say(job, "Lining up the runs")
        band = 8.0
        while True:
            result, _ = pipeline.align(*rows, *lengths, band_s=band)
            if result.band_hit <= .02 or band >= 60:
                break
            band *= 2  # one run stopped or crashed: allow a bigger gap
        return {"time_a": result.time_a.round(4).tolist(), "time_b": result.time_b.round(4).tolist()}


comparer = Comparer()


@app.get("/api/compare")
def compare(a: str, b: str):
    """Ask again until state is "done" or "failed". Points come from the saved videos."""
    key = []
    for name, video_id in (("A", a), ("B", b)):
        info = ready_video(video_id).info
        if info["start"] is None or info["finish"] is None:
            raise HTTPException(400, f"Set the start and finish of run {name} first.")
        if (info["finish"] - info["start"]) / info["fps"] < MIN_RUN_S:
            raise HTTPException(400, f"Run {name} is under {MIN_RUN_S} seconds. Check its start and finish.")
        key.append((video_id, info["start"], info["finish"]))
    return {"points": [k[1:] for k in key], **comparer.status(tuple(key))}


app.mount("/", StaticFiles(directory=STATIC, html=True))


if __name__ == "__main__":
    url = f"http://localhost:{PORT}"
    print(f"\nOpen {url}   (press Control+C here to stop)\n")
    threading.Timer(1, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
