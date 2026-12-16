"""Switching platform in the window: each platform keeps its own server and key, and a key is never sent to the
server of another platform (field report 16 Dec 2026: TikTok worked, then Kick said "the connection broke" -
the TikTok server, hidden under Kick, was getting the Kick key)."""

import json

import pytest

from streamsafe.app import controller, ingest
from streamsafe.app import settings as cfg
from streamsafe.app.webui import server as web_server
from tests.appfix import FakeProtector

TIKTOK_SERVER = "rtmps://push-rtmp-l5-sg01.tiktokcdn.com/game"
KICK_PRESET = ingest.PRESETS[ingest.KICK]
TIKTOK_KEY = "stream-123?expire=99&sign=TIKTOKSECRET"
KICK_KEY = "sk_us-west-2_KICKSECRETVALUE"


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(web_server.WebApp, "_first_checks", lambda self: None)
    env = {"STREAMSAFE_DATA_DIR": str(tmp_path / "data")}
    yield web_server.WebApp(controller.Controller(env, FakeProtector()))


def test_resolve_never_sends_a_key_to_another_platforms_server():
    t = ingest.resolve(TIKTOK_SERVER, KICK_KEY, ingest.KICK)
    assert t.server == KICK_PRESET and t.url == f"{KICK_PRESET}/{KICK_KEY}" and not t.problems
    # Kick and Twitch both use Amazon IVS hosts: a Twitch IVS ingest under Kick (or the other way) is kept
    t = ingest.resolve("rtmps://ingest.global-contribute.live-video.net/app", "k" * 10, ingest.TWITCH)
    assert t.server.startswith("rtmps://ingest.global-contribute.live-video.net")
    # a platform with no single address asks for its own server instead of using another platform's
    assert ingest.resolve(KICK_PRESET, TIKTOK_KEY, ingest.TIKTOK).problems[0] == "bad_rtmp"
    # an unknown relay (restream, a custom server) stays the streamer's choice
    assert ingest.resolve("rtmp://my.relay.example/live", KICK_KEY, ingest.KICK).server == "rtmp://my.relay.example/live"
    # what worked before still works the same
    assert ingest.resolve(TIKTOK_SERVER, TIKTOK_KEY, ingest.TIKTOK).server == TIKTOK_SERVER
    assert ingest.resolve("", KICK_KEY, ingest.KICK).server == KICK_PRESET
    assert ingest.resolve("rtmps://fa723fc1b171.global-contribute.live-video.net", KICK_KEY, ingest.KICK).server == KICK_PRESET


def test_the_window_flow_tiktok_then_kick_then_back(app):
    """Exactly what the page sends: a card click ({platform}) then Save / Test ({platform, rtmp_url, key})."""
    app.do_platform({"platform": "tiktok"})
    app.do_platform({"platform": "tiktok", "rtmp_url": TIKTOK_SERVER, "key": TIKTOK_KEY})
    assert app.ctrl.target(app.key).url == f"{TIKTOK_SERVER}/{TIKTOK_KEY}"

    app.do_platform({"platform": "kick"})
    s = app.ctrl.settings
    assert s.rtmp_url == "" and app.key == ""  # Kick starts clean: no TikTok server, no TikTok key
    state = app.state()
    assert state["settings"]["rtmp_url"] == "" and not state["settings"]["has_key"]
    kick = next(p for p in state["platforms"] if p["id"] == "kick")
    assert kick["preset"] == KICK_PRESET and next(p for p in state["platforms"] if p["id"] == "tiktok")["preset"] == ""
    app.do_platform({"platform": "kick", "rtmp_url": "", "key": KICK_KEY})
    assert app.ctrl.target(app.key).url == f"{KICK_PRESET}/{KICK_KEY}"

    app.do_platform({"platform": "tiktok"})  # back: TikTok's own server and key are still there
    assert s.rtmp_url == TIKTOK_SERVER and app.key == TIKTOK_KEY
    app.do_platform({"platform": "kick"})
    assert app.key == KICK_KEY and app.ctrl.target(app.key).server == KICK_PRESET


def test_an_old_page_that_still_sends_the_hidden_server_is_harmless(app):
    app.do_platform({"platform": "tiktok", "rtmp_url": TIKTOK_SERVER, "key": TIKTOK_KEY})
    app.do_platform({"platform": "kick", "rtmp_url": TIKTOK_SERVER, "key": KICK_KEY})
    assert app.ctrl.target(app.key).server == KICK_PRESET


def test_settings_saved_by_the_broken_version_are_repaired(tmp_path, monkeypatch):
    env = {"STREAMSAFE_DATA_DIR": str(tmp_path / "data")}
    c = controller.Controller(env, FakeProtector())
    c.settings.platform, c.settings.rtmp_url = "kick", TIKTOK_SERVER
    c.settings.platform2, c.settings.rtmp_url2 = "youtube", TIKTOK_SERVER
    c.save_settings()
    again = controller.Controller(env, FakeProtector())
    s = again.settings
    assert s.platform == "kick" and s.rtmp_url == "" and s.rtmp_url2 == "" and s.servers == {"tiktok": TIKTOK_SERVER}
    assert again.target(KICK_KEY).server == KICK_PRESET
    assert not cfg.Settings(output="rtmp", platform="kick", rtmp_url=TIKTOK_SERVER).problems()


def test_remembered_keys_per_platform_and_forgetting_them(app):
    c = app.ctrl
    app.do_toggle({"name": "remember_key", "on": True})
    app.do_platform({"platform": "tiktok", "rtmp_url": TIKTOK_SERVER, "key": TIKTOK_KEY})
    app.do_platform({"platform": "kick", "key": KICK_KEY})
    # a new window (the app opened again) finds both
    fresh = controller.Controller(dict(c.env), FakeProtector())
    assert fresh.stored_key() == KICK_KEY
    assert fresh.switch_platform("tiktok", KICK_KEY) == TIKTOK_KEY and fresh.settings.rtmp_url == TIKTOK_SERVER
    files = list((c.keys.path.parent).glob("stream_key*"))
    assert files and not any(KICK_KEY.encode() in f.read_bytes() or b"TIKTOKSECRET" in f.read_bytes() for f in files)
    app.do_toggle({"name": "remember_key", "on": False})
    assert not list((c.keys.path.parent).glob("stream_key*.bin"))
    saved = json.loads(c.keys.path.parent.joinpath("settings.json").read_text(encoding="utf-8"))
    assert "SECRET" not in json.dumps(saved)


def test_second_platform_switch_keeps_its_own(app):
    app.do_platform2({"platform2": "tiktok", "rtmp_url2": TIKTOK_SERVER, "key2": TIKTOK_KEY})
    app.do_platform2({"platform2": "youtube"})
    s = app.ctrl.settings
    assert s.rtmp_url2 == "" and app.ctrl.key2 == ""
    assert app.ctrl.target2("yt-key-1234").server == ingest.PRESETS[ingest.YOUTUBE]
    app.do_platform2({"platform2": "tiktok"})
    assert s.rtmp_url2 == TIKTOK_SERVER and app.ctrl.key2 == TIKTOK_KEY
    app.do_platform2({"platform2": ""})
    assert s.platform2 == "" and s.rtmp_url2 == "" and app.ctrl.key2 == ""
