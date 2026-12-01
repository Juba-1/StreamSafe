"""Protect a recorded video ("video mode"): a file in, a protected copy out, beside it.

No clock: the engine decides on every frame (``--mode video``) and looks three seconds ahead, so a person found
risky is covered from the moment they came into view - more careful than live, where a frame must go out two
seconds after it was captured. Speed only changes how long it takes, so any card works:
  * a card the live check accepts: every frame (``STEP_GOOD``);
  * a card too weak for live (little video memory, built-in graphics): the models run on the processor, which
    never freezes the PC, every ``STEP_WEAK``-th frame (look-ahead still covers the frames between). Slow: on
    the processor a minute of video takes about 20 minutes or more.
The engine says how far it got (``STATUS video_progress``); the window shows a bar and the time left.
The copy is written under a temporary name and only renamed when complete: a cancelled or failed job leaves
no half video.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from streamsafe.app import engine
from streamsafe.io import link

STEP_GOOD = 1
STEP_WEAK = 6  # the processor: about 1.2 s a decision (video_r2: 20 s of video took 888 s at every 3rd frame)
SUFFIX = " - StreamSafe"
PARTIAL = ".partial"
VIDEO_TYPES = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts", ".m4v", ".wmv")


def output_for(source: Path) -> Path:
    """``<folder>/<name> - StreamSafe.mp4``; ``(2)``, ``(3)`` ... when that name is taken."""
    base = source.with_name(source.stem + SUFFIX)
    out, n = base.with_suffix(".mp4"), 2
    while out.exists():
        out = base.with_name(f"{base.name} ({n})").with_suffix(".mp4")
        n += 1
    return out


def partial_of(out: Path) -> Path:
    return out.with_name(out.stem + PARTIAL + out.suffix)


@dataclass
class State:
    """What the window shows of the job."""

    phase: str = "idle"  # idle / loading / working / done / failed / cancelled
    source: str = ""
    output: str = ""
    done: int = 0
    total: int = 0
    fps: float = 0.0
    started: float = 0.0
    weak: bool = False  # the processor does the work (the card is too weak for the models)
    why: str = ""
    lines: list[str] = field(default_factory=list)

    @property
    def percent(self) -> int:
        return min(100, round(100 * self.done / self.total)) if self.total else 0

    @property
    def left_s(self) -> int | None:
        """Seconds left, once the speed is known; None before."""
        if self.phase != "working" or self.fps <= 0 or not self.total:
            return None
        return max(0, round((self.total - self.done) / self.fps))

    def view(self) -> dict:
        return {
            "phase": self.phase,
            "source": self.source,
            "name": Path(self.source).name if self.source else "",
            "output": self.output,
            "percent": self.percent,
            "left_s": self.left_s,
            "elapsed_s": round(time.monotonic() - self.started) if self.started and self.phase in ("loading", "working") else None,
            "weak": self.weak,
            "why": self.why,
        }


class VideoJob:
    """One video at a time. ``launch`` gets (command, environment) and returns a running ``EngineProcess``."""

    def __init__(self, new_log: Callable[[], Path] | None = None) -> None:
        self.state = State()
        self._proc: engine.EngineProcess | None = None
        self._new_log = new_log
        self._lock = threading.Lock()
        self._out: Path | None = None
        self._watch: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.running

    def start(self, source: Path, cmd_for: Callable[[Path, int], list[str]], env: Mapping[str, str], weak: bool) -> None:
        """``cmd_for(partial_output, step)``: the engine's command line for this video."""
        if self.running:
            raise RuntimeError("why_video_running")
        if not source.is_file():
            raise RuntimeError("video_missing")
        out = output_for(source)
        part = partial_of(out)
        with contextlib.suppress(OSError):
            part.unlink()
        step = STEP_WEAK if weak else STEP_GOOD
        env = dict(env)
        if weak:  # the processor: slower, but it never runs the PC out of video memory
            env.update({"STREAMSAFE_EP": "cpu", "ALLOW_CPU": "1", "TRT": "0", "STREAMSAFE_SKIP_GPU_CHECK": "1"})
        with self._lock:
            self.state = State(phase="loading", source=str(source), output=str(out), started=time.monotonic(), weak=weak)
            self._out = out
            proc = engine.EngineProcess(self._line)
            proc.start(cmd_for(part, step), env, self._new_log() if self._new_log else None, priority=False)
            self._proc = proc
        self._watch = threading.Thread(target=self._wait, args=(proc, part, out), name="video-job", daemon=True)
        self._watch.start()

    def _line(self, line: str) -> None:
        st = self.state
        st.lines = [*st.lines[-120:], line]
        event = link.parse(line)
        if event is None:
            return
        name = event.get("event")
        if name == "video_started":
            st.phase, st.total = "working", int(event.get("total") or 0)
        elif name == "video_progress":
            st.phase = "working"
            st.done, st.total, st.fps = int(event["done"]), int(event["total"]), float(event.get("fps") or 0.0)
        elif name == "stopped" and event.get("reason") not in ("input_ended", "user"):
            st.why = str(event.get("detail") or event.get("reason") or "")

    def _wait(self, proc: engine.EngineProcess, part: Path, out: Path) -> None:
        while proc.running:
            time.sleep(0.3)
        code = proc.exit_code
        st = self.state
        if proc.stop_requested:
            st.phase = "cancelled"
        elif code == 0 and part.is_file() and part.stat().st_size > 0:
            try:
                part.replace(out)
                st.phase, st.done = "done", max(st.done, st.total)
                return
            except OSError as exc:
                st.phase, st.why = "failed", str(exc)
        else:
            st.phase = "failed"
            st.why = st.why or next((x for x in reversed(st.lines) if x.startswith(("RUN_FAILED", "WEAK_GPU"))), f"exit {code}")
        with contextlib.suppress(OSError):
            part.unlink()

    def cancel(self) -> None:
        proc = self._proc
        if proc is not None and proc.running:
            proc.stop()

    def wait(self, timeout: float = 30.0) -> None:
        """Tests: until the job has ended and its files are in place."""
        if self._watch is not None:
            self._watch.join(timeout)


def open_path(path: str | os.PathLike, folder: bool = False) -> None:
    """Show the protected video (or its folder) in Windows."""
    p = Path(path)
    with contextlib.suppress(OSError, AttributeError):
        if folder:
            os.startfile(str(p.parent))  # type: ignore[attr-defined]
        else:
            os.startfile(str(p))  # type: ignore[attr-defined]
