"""Video mode: a recorded video protected at leisure (every frame, look-ahead, its sound, progress)."""

import json
import subprocess

from streamsafe import cli
from streamsafe.config import Config
from streamsafe.io import link
from streamsafe.runtime.cover_all import cover_all_analyzer
from tests.stubs import stub_analyzer
from tests.test_stream_flow import _clip


def _events(said: list[str]) -> list[dict]:
    return [json.loads(x[len(link.PREFIX) :]) for x in said]


def _run(tmp_path, factory, extra=()):
    clip = _clip(tmp_path / "game.mp4", seconds=3.0)
    out = tmp_path / "protected.mp4"
    said = []
    link._sink = said.append
    try:
        args = ["--input", f"file:{clip}", "--output", f"record:{out}", "--mode", "video", "--fps", "auto", "--report-dir", str(tmp_path)]
        code = cli.main([*args, *extra], factory=factory)
    finally:
        link._sink = None
    return code, out, _events(said)


def _streams(path) -> dict:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,nb_read_frames", "-count_frames", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return {s["codec_type"]: s for s in json.loads(probe.stdout)["streams"]}


def test_for_video_decides_every_frame_and_looks_three_seconds_ahead():
    cfg = Config.from_env({}).at_fps(60).for_video()
    assert cfg.runtime.mode == "video" and cfg.runtime.step_every == 1
    assert cfg.render.lookahead and cfg.render.lookahead_frames == 180
    assert Config.from_env({}).for_video(step=3).runtime.step_every == 3


def test_a_video_is_protected_with_its_sound_and_says_how_far_it_got(tmp_path):
    code, out, events = _run(tmp_path, stub_analyzer)
    assert code == 0 and out.is_file()
    streams = _streams(out)
    assert int(streams["video"]["nb_read_frames"]) == 90, "every frame of the 3 s video"
    assert "audio" in streams, "the sound is kept"
    names = [e["event"] for e in events]
    assert names[0] == "video_started" and events[0]["total"] == 90 and events[0]["step"] == 1
    last = [e for e in events if e["event"] == "video_progress"][-1]
    assert last["done"] == last["total"] == 90
    assert names[-1] == "stopped" and events[-1]["reason"] == "input_ended"


def test_a_fully_covered_video_has_no_game_sound(tmp_path):
    """Fail closed as live: while the whole picture is covered the game sound is not kept either."""
    code, out, _ = _run(tmp_path, cover_all_analyzer)
    assert code == 0
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out), "-vn", "-f", "s16le", "-ac", "1", "-ar", "8000", "-"], capture_output=True, check=True
    ).stdout
    loud = max(abs(int.from_bytes(pcm[i : i + 2], "little", signed=True)) for i in range(0, len(pcm) - 1, 2))
    assert loud < 50, "silence where the picture is covered"


def _job_cmd(source):
    import sys

    def cmd_for(part, step):
        args = ["--input", f"file:{source}", "--output", f"record:{part}", "--mode", "video", "--fps", "auto", "--video-step", str(step)]
        return [sys.executable, "-m", "streamsafe.app.entry", "selftest-stream", *args, "--no-report"]

    return cmd_for


def test_the_window_s_video_job_ends_with_a_protected_copy_beside_the_original(tmp_path):
    import os

    from streamsafe.app import video

    clip = tmp_path / "my game.mp4"
    _clip(clip, seconds=3.0)
    job = video.VideoJob()
    job.start(clip, _job_cmd(clip), dict(os.environ), weak=False)
    job.wait(120)
    st = job.state
    assert st.phase == "done", (st.why, st.lines[-5:])
    out = tmp_path / "my game - StreamSafe.mp4"
    assert st.output == str(out) and out.is_file() and st.percent == 100
    assert not list(tmp_path.glob("*.partial.mp4")), "no half file left"
    assert video.output_for(clip) == tmp_path / "my game - StreamSafe (2).mp4", "a second run never overwrites the first"


def test_a_cancelled_video_job_leaves_nothing(tmp_path):
    import os
    import time

    from streamsafe.app import video

    clip = tmp_path / "long.mp4"
    _clip(clip, seconds=40.0)
    job = video.VideoJob()
    job.start(clip, _job_cmd(clip), {**os.environ}, weak=False)
    deadline = time.monotonic() + 60
    while job.state.phase != "working" and time.monotonic() < deadline:
        time.sleep(0.2)
    job.cancel()
    job.wait(60)
    assert job.state.phase == "cancelled"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["long.mp4"]


def test_a_weak_card_runs_the_video_on_the_processor(tmp_path, monkeypatch):
    from streamsafe.app import engine, video

    seen = {}

    class Proc:
        running, stop_requested, exit_code = False, False, 1

        def __init__(self, on_line, redactor=None):
            pass

        def start(self, cmd, env, log_path=None, priority=True):
            seen.update(cmd=cmd, env=env, priority=priority)

    monkeypatch.setattr(engine, "EngineProcess", Proc)
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"x")
    job = video.VideoJob()
    job.start(clip, lambda part, step: ["run", "--video-step", str(step)], {}, weak=True)
    job.wait(5)
    assert seen["cmd"][-1] == str(video.STEP_WEAK)
    assert (seen["env"]["STREAMSAFE_EP"], seen["env"]["ALLOW_CPU"], seen["env"]["TRT"]) == ("cpu", "1", "0")
    assert seen["priority"] is False, "a long job never runs above normal priority"
