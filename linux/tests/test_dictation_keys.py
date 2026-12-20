from unittest.mock import Mock

import pytest

from mouthkeys import recording_capture
from mouthkeys.config import Config

from .pipeline_support import finish, make_controller


@pytest.fixture
def keys(monkeypatch):
    Config(
        delivery="x11",
        spoken_send="on",
        insertion_mode="direct",
        restore_clipboard="on",
        copy_to_clipboard="off",
    ).save()
    monkeypatch.setattr(recording_capture.desktop_input, "session", lambda: "x11")
    factory = Mock()
    monkeypatch.setattr(recording_capture, "X11Grabs", factory)
    factory.return_value.events.return_value = iter([None])
    return factory


@pytest.mark.parametrize("stopped", [False, True])
def test_enter_keeps_clipboard_and_never_sends(keys, stopped):
    app = make_controller()
    app.transcriber.text = "Hello world send it"
    app.transcriber.release.clear()
    app.command("start")
    app.tick()
    keys.assert_called_once_with(
        [("paste", 0, "Return"), ("paste", 0, "KP_Enter"), ("cancel", 0, "Escape")]
    )
    if stopped:
        app.command("stop")
        assert app.transcriber.entered.wait(2)
    app.delivery.focus = lambda: "456"
    keys.return_value.events.return_value = iter(
        [
            ("paste", True, 0, ""),
            ("paste", False, 0, ""),
            ("paste", True, 0, ""),
            None,
        ]
    )
    app.tick()
    assert app.transcriber.entered.wait(2)
    app.transcriber.release.set()
    finish(app)
    app.tick()
    keys.return_value.close.assert_called_once()
    [(text, config, target)] = app.delivery.calls
    assert (text, target) == ("Hello world send it", "456")
    assert config.restore_clipboard == "off"
    assert config.copy_to_clipboard == "on"
    assert config.insertion_mode == "clipboard"
    assert config.return_to_start == "off"
    assert Config.load().restore_clipboard == "on"


def test_escape_dismisses_pending_enter_and_suppresses_delivery(keys):
    app = make_controller()
    app.transcriber.release.clear()
    item = app.command("start")["id"]
    keys.return_value.events.return_value = iter([("paste", True, 0, ""), None])
    app.tick()
    assert app.transcriber.entered.wait(2)
    keys.return_value.events.return_value = iter([("cancel", True, 0, "")])
    app.tick()
    assert app.status()["dismissed_id"] == item
    app.transcriber.release.set()
    finish(app)
    assert not app.delivery.calls
    assert app.message == "Cancelled"


def test_grab_conflict_reported_once(keys):
    keys.side_effect = RuntimeError("already owned")
    app = make_controller()
    app.command("start")
    app.tick()
    app.tick()
    keys.assert_called_once()
    assert "already owned" in app.notice["message"]
    app.command("cancel")
    finish(app)


def test_escape_queued_before_delivery_cancels_even_between_ticks(keys):
    app = make_controller()
    app.command("start")
    app.tick()
    keys.return_value.events.return_value = iter([("cancel", True, 0, "")])
    app.command("stop")
    finish(app)
    assert not app.delivery.calls
    assert app.message == "Cancelled"
