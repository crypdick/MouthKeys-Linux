"""Start a supervised FFmpeg microphone process and own its lifeline."""

import os
import signal
import subprocess
import tempfile
import time
import wave
from collections.abc import Callable
from contextlib import ExitStack, suppress
from pathlib import Path

from .capture_readiness import capture_route
from .config import Config
from .processes import python_command

BUFFER_BYTES = 640  # 20 ms at 16 kHz mono s16le.
# A muted or noise-gated headset can legitimately deliver continuous digital silence.
PCM_BYTES_PER_SECOND = 32_000
LOOPBACK_SILENCE_BYTES = 48_000  # 1.5 seconds


def _startup_pcm(path: Path) -> bytes:
    try:
        with wave.open(str(path), "rb") as wav:
            return wav.readframes(80_000)  # At most the five-second startup window.
    except (OSError, EOFError, wave.Error):
        return b""  # Capture may still be opening the source or forming a WAV header.


class Recorder:
    def __init__(
        self,
        config: Config,
        path: Path,
        *,
        timeout: float = 5,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self.last_error = ""
        with ExitStack() as startup:
            self.errors = startup.enter_context(tempfile.TemporaryFile())
            self.process = subprocess.Popen(  # noqa: S603
                [
                    *python_command("mouthkeys.capture"),
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-y",
                    "-f",
                    "pulse",
                    "-sample_rate",
                    "16000",
                    "-channels",
                    "1",
                    "-fragment_size",
                    "640",  # 20 ms of mono 16 kHz PCM, before the input opens.
                    "-probesize",
                    "32",  # Pulse already declares PCM; avoid buffering seconds to probe it.
                    "-i",
                    config.audio_source,
                    "-t",
                    str(config.max_seconds),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    "-flush_packets",
                    "1",
                    str(path),
                ],
                # EOF is a lifeline: even SIGKILL of the daemon closes this pipe.
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self.errors,
                start_new_session=True,
            )
            try:
                self._wait_until_ready(path, config, timeout, cancelled)
            except BaseException:
                self._wait_for_exit(3, 1)
                raise
            self._files = startup.pop_all()

    def _wait_until_ready(
        self, path: Path, config: Config, timeout: float, cancelled: Callable[[], bool] | None
    ) -> None:
        deadline = time.monotonic() + timeout
        loopback_start = None
        while True:
            if cancelled is not None and cancelled():
                raise RuntimeError("Microphone start cancelled")
            if self.finished():
                raise RuntimeError(self.error() or "Microphone capture failed")
            pcm = _startup_pcm(path)
            if len(pcm) >= BUFFER_BYTES:
                route = capture_route(config.audio_source)
                if route == "direct":
                    return
                if route == "waiting":
                    loopback_start = None
                elif loopback_start is None:
                    # Disregard virtual-source backlog for readiness, never for recording.
                    loopback_start = len(_startup_pcm(path))
                else:
                    fresh = pcm[loopback_start:]
                    # Leave half the remaining FFmpeg budget for very short recordings.
                    remaining = config.max_seconds * PCM_BYTES_PER_SECOND - loopback_start
                    silence_limit = min(LOOPBACK_SILENCE_BYTES, remaining // 2)
                    if len(fresh) >= BUFFER_BYTES and (any(fresh) or len(fresh) >= silence_limit):
                        return
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Microphone did not produce audio or become ready within {timeout:g} seconds"
                )
            time.sleep(0.02)

    def error(self) -> str:
        if not self.errors.closed:
            self.errors.seek(0)
            self.last_error = self.errors.read(4096).decode(errors="replace").strip()
        return self.last_error

    def finished(self) -> bool:
        return self.process.poll() is not None

    def _wait_for_exit(self, grace: float, reap_timeout: float) -> tuple[int, bool]:
        pipe = self.process.stdin
        if pipe is not None:
            pipe.close()
        try:
            return self.process.wait(timeout=grace), False
        except subprocess.TimeoutExpired:
            forced = False
            with suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGKILL)
                forced = True
            return self.process.wait(timeout=reap_timeout), forced

    def stop(self) -> None:
        try:
            code, forced = self._wait_for_exit(4, 3)
        finally:
            try:
                error = self.error()
            finally:
                self._files.close()
        if forced:
            raise RuntimeError("Microphone did not stop; temporary audio will be discarded")
        # FFmpeg returns 255 after a clean SIGINT, and 0 at the duration limit.
        if code not in (0, 255):
            raise RuntimeError(error or f"Microphone capture exited with status {code}")
