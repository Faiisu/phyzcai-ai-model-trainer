"""Video reader/writer abstraction supporting PyAV (AV1/H.264), OpenCV, and frame directories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class VideoMeta:
    path: str
    width: int
    height: int
    fps: float
    frames: int


def _has_pyav() -> bool:
    try:
        import av  # noqa: F401
        return True
    except ImportError:
        return False


def probe_video(source: str | Path) -> VideoMeta:
    src = Path(source)
    if src.is_dir():
        meta_path = src / "meta.json"
        if meta_path.is_file():
            m = json.loads(meta_path.read_text(encoding="utf-8"))
            return VideoMeta(
                path=str(src),
                width=int(m["width"]),
                height=int(m["height"]),
                fps=float(m["fps"]),
                frames=int(m["frames"]),
            )
        imgs = sorted(list(src.glob("*.jpg")) + list(src.glob("*.png")))
        if not imgs:
            raise FileNotFoundError(f"No image frames found in directory: {src}")
        with Image.open(imgs[0]) as im:
            w, h = im.size
        return VideoMeta(path=str(src), width=w, height=h, fps=24.0, frames=len(imgs))

    if _has_pyav():
        import av

        with av.open(str(src)) as container:
            st = container.streams.video[0]
            fps = float(st.average_rate) if st.average_rate else 24.0
            n = int(st.frames) if st.frames else 0
            if n == 0 and container.duration:
                n = int(round((float(container.duration) / av.time_base) * fps))
            return VideoMeta(path=str(src), width=st.width, height=st.height, fps=fps, frames=n)

    import cv2

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video with OpenCV: {src}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return VideoMeta(path=str(src), width=w, height=h, fps=fps, frames=n)


def iter_video_frames(source: str | Path) -> Iterator[tuple[int, float, Image.Image]]:
    """Yield (frame_idx, t_s, PIL.Image RGB) from a video file or extracted frame directory."""
    src = Path(source)
    if src.is_dir():
        meta = probe_video(src)
        imgs = sorted(list(src.glob("*.jpg")) + list(src.glob("*.png")))
        for idx, p in enumerate(imgs):
            t_s = idx / meta.fps if meta.fps > 0 else float(idx)
            yield idx, t_s, Image.open(p).convert("RGB")
        return

    if _has_pyav():
        import av

        with av.open(str(src)) as container:
            st = container.streams.video[0]
            fps = float(st.average_rate) if st.average_rate else 24.0
            for idx, frame in enumerate(container.decode(video=0)):
                t_s = (
                    float(frame.pts * st.time_base)
                    if frame.pts is not None and st.time_base is not None
                    else (idx / fps if fps > 0 else float(idx))
                )
                yield idx, t_s, frame.to_image().convert("RGB")
        return

    import cv2

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video with OpenCV (install PyAV for AV1): {src}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            yield idx, idx / fps, Image.fromarray(rgb)
            idx += 1
    finally:
        cap.release()


class VideoWriter:
    """Writes RGB PIL images to an MP4 video using PyAV (libx264) or OpenCV fallback."""

    def __init__(self, out_path: str | Path, width: int, height: int, fps: float):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._mode = "av" if _has_pyav() else "cv2"
        self._container = None
        self._stream = None
        self._cv_writer = None

        if self._mode == "av":
            import av
            from fractions import Fraction

            self._container = av.open(str(self.out_path), mode="w")
            rate = Fraction(self.fps).limit_denominator(1001)
            self._stream = self._container.add_stream("libx264", rate=rate)
            self._stream.width = self.width
            self._stream.height = self.height
            self._stream.pix_fmt = "yuv420p"
            self._stream.options = {"crf": "20", "preset": "fast"}
        else:
            import cv2

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(str(self.out_path), fourcc, self.fps, (self.width, self.height))
            if not self._cv_writer.isOpened():
                raise RuntimeError(f"Failed to open OpenCV VideoWriter at {self.out_path}")

    def write(self, img: Image.Image) -> None:
        if img.size != (self.width, self.height):
            img = img.resize((self.width, self.height), Image.BILINEAR)
        if self._mode == "av":
            import av

            frame = av.VideoFrame.from_image(img.convert("RGB"))
            for packet in self._stream.encode(frame):
                self._container.mux(packet)
        else:
            import cv2

            bgr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
            self._cv_writer.write(bgr)

    def close(self) -> None:
        if self._mode == "av" and self._container is not None:
            for packet in self._stream.encode():
                self._container.mux(packet)
            self._container.close()
            self._container = None
        elif self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
