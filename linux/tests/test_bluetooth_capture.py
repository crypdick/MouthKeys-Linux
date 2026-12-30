import io
import json
import wave
from types import SimpleNamespace

import pytest

from mouthkeys import capture_readiness, capture_recorder
from mouthkeys.config import Config


def node(name, **props):
    return {"info": {"state": "running", "props": {"node.name": name, **props}}}


def test_virtual_bluetooth_input_waits_for_physical_capture(monkeypatch):
    source = "bluez_input.test"
    virtual = node(source, **{"device.id": 12, "bluez5.loopback": True})
    target = node("internal", **{"device.id": 12, "bluez5.loopback-target": True})
    unrelated = node("another", **{"device.id": 99, "bluez5.loopback-target": True})
    nodes = [virtual, unrelated]
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        if args[0] == "pactl":
            return SimpleNamespace(
                stdout=json.dumps([{"name": source, "properties": {"bluez5.loopback": "true"}}])
            )
        return SimpleNamespace(stdout=json.dumps(nodes))

    monkeypatch.setattr(capture_readiness.subprocess, "run", run)
    assert capture_readiness.capture_route(source) == "waiting"
    nodes.append(target)
    target["info"]["state"] = "suspended"
    assert capture_readiness.capture_route(source) == "waiting"
    target["info"]["state"] = "running"
    assert capture_readiness.capture_route(source) == "loopback"
    assert ["pw-dump", "Node"] in calls


def test_default_bluetooth_source_is_resolved(monkeypatch):
    def run(args, **kwargs):
        if args == ["pactl", "get-default-source"]:
            return SimpleNamespace(stdout="bluez_input.test\n")
        if args[0] == "pactl":
            return SimpleNamespace(
                stdout=json.dumps(
                    [{"name": "bluez_input.test", "properties": {"bluez5.loopback": True}}]
                )
            )
        return SimpleNamespace(
            stdout=json.dumps(
                [node("bluez_input.test", **{"device.id": 12, "bluez5.loopback": True})]
            )
        )

    monkeypatch.setattr(capture_readiness.subprocess, "run", run)
    assert capture_readiness.capture_route("default") == "waiting"


def test_non_bluetooth_input_needs_no_graph_probe(monkeypatch):
    monkeypatch.setattr(
        capture_readiness.subprocess, "run", lambda *a, **kw: pytest.fail("Graph probe")
    )
    assert capture_readiness.capture_route("alsa_input.test") == "direct"


def test_graph_failure_does_not_report_bluetooth_ready(monkeypatch):
    def run(*a, **kw):
        raise capture_readiness.subprocess.TimeoutExpired("pw-dump", 0.5)

    monkeypatch.setattr(capture_readiness.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="Bluetooth"):
        capture_readiness.capture_route("bluez_input.test")


@pytest.mark.parametrize("becomes_ready", [True, False])
def test_recorder_waits_for_bluetooth_even_when_virtual_samples_exist(
    monkeypatch, tmp_path, becomes_ready
):

    path = tmp_path / "capture.wav"
    elapsed = 0
    processes = []

    class Process:
        def __init__(self, args, **kwargs):
            self.stdin = io.BytesIO()
            processes.append(self)
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(bytes(640))

        def poll(self):
            return None

        def wait(self, timeout):
            assert self.stdin.closed
            return 0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    monkeypatch.setattr(capture_readiness.subprocess, "Popen", Process)
    monkeypatch.setattr(capture_recorder.time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(capture_recorder.time, "sleep", advance)
    monkeypatch.setattr(
        capture_recorder,
        "capture_route",
        lambda _: "direct" if becomes_ready and elapsed >= 1.5 else "waiting",
    )
    if becomes_ready:
        recorder = capture_recorder.Recorder(Config(audio_source="bluez_input.test"), path)
        assert elapsed >= 1.5
        recorder.stop()
    else:
        with pytest.raises(RuntimeError, match="become ready"):
            capture_recorder.Recorder(Config(audio_source="bluez_input.test"), path)
        assert elapsed <= 5.1
    assert processes[0].stdin.closed


def test_native_bluetooth_does_not_require_local_pipewire_graph(monkeypatch):
    def run(args, **kwargs):
        assert args == ["pactl", "-f", "json", "list", "sources"]
        return SimpleNamespace(stdout=json.dumps([{"name": "bluez_input.test", "properties": {}}]))

    monkeypatch.setattr(capture_readiness.subprocess, "run", run)
    assert capture_readiness.capture_route("bluez_input.test") == "direct"


def test_virtual_bluetooth_missing_graph_tool_fails_clearly(monkeypatch):
    def run(args, **kwargs):
        if args[0] == "pactl":
            return SimpleNamespace(
                stdout=json.dumps(
                    [{"name": "bluez_input.test", "properties": {"bluez5.loopback": True}}]
                )
            )
        raise FileNotFoundError("pw-dump")

    monkeypatch.setattr(capture_readiness.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="Bluetooth"):
        capture_readiness.capture_route("bluez_input.test")


def test_malformed_bluetooth_snapshot_gives_readiness_error(monkeypatch):
    monkeypatch.setattr(
        capture_readiness.subprocess,
        "run",
        lambda *_args, **_opts: SimpleNamespace(stdout='{"unexpected": 1}'),
    )
    with pytest.raises(RuntimeError, match="Cannot verify Bluetooth microphone"):
        capture_readiness.capture_route("bluez_input.test")


def test_default_lookup_failure_preserves_normal_capture_readiness(monkeypatch):
    def run(args, **_options):
        assert args == ["pactl", "get-default-source"]
        raise FileNotFoundError("pactl")

    monkeypatch.setattr(capture_readiness.subprocess, "run", run)
    assert capture_readiness.capture_route("default") == "direct"


@pytest.mark.parametrize(
    ("graph", "ready"),
    [
        (None, "waiting"),
        ([None, {"info": None}, node("unrelated")], "waiting"),
        ([node("bluez_input.test")], "direct"),
        ([node("bluez_input.test", **{"bluez5.loopback": True})], "waiting"),
    ],
)
def test_missing_or_changed_bluetooth_nodes_are_handled(monkeypatch, graph, ready):
    def run(args, **_options):
        if args[0] == "pactl":
            payload = (
                []
                if graph is None
                else [{"name": "bluez_input.test", "properties": {"bluez5.loopback": True}}]
            )
        else:
            assert graph is not None
            payload = graph
        return SimpleNamespace(stdout=json.dumps(payload))

    monkeypatch.setattr(capture_readiness.subprocess, "run", run)
    assert capture_readiness.capture_route("bluez_input.test") == ready


def test_invalid_properties_do_not_mark_physical_capture_ready(monkeypatch):
    def run(_args, **_options):
        return SimpleNamespace(stdout='[{"name":"bluez_input.test","properties":[]}]')

    monkeypatch.setattr(capture_readiness.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="Cannot verify Bluetooth microphone"):
        capture_readiness.capture_route("bluez_input.test")


@pytest.mark.parametrize(
    ("quiet", "limit", "earliest", "latest"),
    [(False, 300, 1.2, 1.25), (True, 300, 1.7, 1.8), (True, 1, 0.55, 0.65)],
)
def test_running_loopback_waits_for_fresh_pcm(
    monkeypatch, tmp_path, quiet, limit, earliest, latest
):
    source = "bluez_input.test"
    path = tmp_path / "capture.wav"
    virtual = node(source, **{"device.id": 12, "bluez5.loopback": True})
    target = node("internal", **{"device.id": 12, "bluez5.loopback-target": True})
    elapsed = 0
    running = False
    pcm = bytearray(b"\x01\x00" * 320)  # Stale samples before the physical node runs.

    def write_pcm():
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(pcm)

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds
        pcm.extend(bytes(640) if quiet or elapsed < 1.2 else b"\x01\x00" * 320)
        write_pcm()

    def run(*args):
        nonlocal running
        if args[0] == "pactl":
            return json.dumps([{"name": source, "properties": {"bluez5.loopback": True}}])
        if not running and elapsed >= 0.2:
            pcm.extend(b"\x01\x00" * 320)  # Buffered during the graph probe.
            write_pcm()
            running = True
        return json.dumps([virtual, target] if running else [virtual])

    write_pcm()
    process = SimpleNamespace(stdin=io.BytesIO(), poll=lambda: None, wait=lambda timeout: 0)
    monkeypatch.setattr(capture_recorder.subprocess, "Popen", lambda *a, **kw: process)
    monkeypatch.setattr(capture_readiness, "_run", run)
    monkeypatch.setattr(capture_recorder.time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(capture_recorder.time, "sleep", advance)
    recorder = capture_recorder.Recorder(Config(audio_source=source, max_seconds=limit), path)
    recorder.stop()
    assert earliest <= elapsed <= latest
    with wave.open(str(path), "rb") as wav:
        assert wav.readframes(wav.getnframes()) == pcm
