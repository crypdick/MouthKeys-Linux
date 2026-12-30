# MouthKeys for Linux

Local dictation for Linux in [crypdick/MouthKeys-Linux](https://github.com/crypdick/MouthKeys-Linux).
Record from a shortcut, transcribe on CPU or NVIDIA GPU, and paste into an editor or terminal.
Local dictation needs no account. Cloud/local AI cleanup, Spoken Send, learning, media controls,
and automatic insertion are optional. Telemetry and update checks stay off.

The runtime is Python/Qt. Linux-native speech and desktop adapters replace upstream Apple APIs;
the macOS application remains upstream. [PARITY.md](PARITY.md) is the canonical acceptance ledger:
implementation and headless checks are distinct from real desktop, hardware, and pretrained-model
validation. This guide describes supported configuration, not a declaration of complete parity.

## Install

Python 3.11–3.14, FFmpeg with PulseAudio input, and PulseAudio or PipeWire's PulseAudio compatibility
service are required. Python 3.13 is the tested version; optional native engines have additional
package/hardware requirements.

Ubuntu/Debian desktop dependencies:

```sh
sudo apt install ffmpeg wl-clipboard libxcb-cursor0 libxkbcommon-x11-0
# X11 clipboard/key delivery:
sudo apt install xclip xdotool x11-utils
# Optional AT-SPI field integration / portal helpers:
sudo apt install python3-gi gir1.2-atspi-2.0
```

Native Transformers/NeMo isolation also requires `libseccomp2`. Optional media/sounds use `playerctl`
and `paplay` (`pulseaudio-utils`). Fedora/Arch package names differ; `mouthkeys doctor` reports missing
command-line tools. Native Wayland paste needs an explicitly configured backend; see [Text delivery](#text-delivery).

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
git clone https://github.com/crypdick/MouthKeys-Linux.git
cd MouthKeys-Linux
uv tool install --python 3.13 './linux[gui]'
mouthkeys install-desktop
mouthkeys download
mouthkeys doctor
mouthkeys gui
```

Put `~/.local/bin` on PATH (`uv tool update-shell`). Omit `[gui]` for terminal-only use. Setup guides
language-first model selection, microphone setup, and a non-delivering dictation tryout. Setup filters
languages by name/code/alias and lists documented compatible Linux model routes. **Apply language +
model route** saves that route and its language/revision, resets backend precision to its default,
and updates App Settings; it neither downloads nor loads weights. English includes Parakeet v2/Flash;
other native routes use their documented language sets. The full supported Whisper language list is
available; Cantonese selects a v3-vocabulary model. Choosing a model or opening Settings never
downloads its weights: use **Download selected model** or `mouthkeys download`.

### Update and check your version

App Settings shows application and running-service versions; a mismatch requires a manual restart.
Updating the package does not replace a running daemon. Finish dictation and close the GUI before:

```sh
mouthkeys shutdown
git pull --ff-only
uv tool install --force --python 3.13 './linux[gui]'
mouthkeys gui
```

Preserve the extras you actually use when reinstalling. Configuration, history, and models survive.
The recording panel runs independently of the daemon. To load panel changes, stop any old
`mouthkeys overlay` process or log out and back in. The next recording shortcut starts a new panel.
No code update or test installs over or restarts the running application automatically.

To uninstall, stop the service yourself, remove the MouthKeys autostart/desktop entries, and run
`uv tool uninstall mouthkeys-linux`. This leaves configuration, models, history and learned data
intact. Delete only the MouthKeys XDG directories separately if you want to erase that data.

## Set up your shortcut

Desktop/i3 bindings are the default; no global grab or privileged input service is required.
Bind an absolute executable path from `command -v mouthkeys`:

| Action | Command | Example |
| --- | --- | --- |
| Start/stop | `mouthkeys toggle` | Super+Alt+Space |
| Cancel | `mouthkeys cancel` | Super+Alt+Escape |
| Paste latest now | `mouthkeys paste` | Separate shortcut |

Sway/i3 examples, replacing the path where necessary:

```text
bindsym $mod+Mod1+space exec ~/.local/bin/mouthkeys toggle
bindsym $mod+Mod1+Escape exec ~/.local/bin/mouthkeys cancel
```

Separate press/release bindings may invoke `mouthkeys start` / `mouthkeys stop`. CLI commands alone
cannot know whether a shortcut key remains physically held. Prompt-specific bindings can invoke
`mouthkeys toggle --profile PROFILE_UUID`; Command/Edit use `--mode command` or `--mode edit`.

Optional integrated shortcuts are explicit: set `shortcut_backend` to `x11` or `portal`, then use
**Start configured shortcuts** or `mouthkeys hotkeys`. X11 uses passive keyboard/mouse grabs;
`button4`, for example, names a mouse button. Comma-separated chords allow multiple bindings.
`hotkey_mode` is `toggle`, `hold`, or `automatic` (short tap toggles; holding at least 250 ms stops
on release). Conflicting bindings fail visibly. Shortcut capture is a deliberate Settings action.
The GlobalShortcuts portal supports keyboard chords and compositor-managed consent; unsupported
or denied portals do not pretend to work. Return to desktop-owned bindings with `shortcut_backend=desktop`.

The first recording command starts a private daemon and, when enabled and available, its system
tray. **Quit MouthKeys** in the tray stops both; if either process exits after the tray is ready,
the other stops too. Headless sessions and desktops without a tray can still run dictation.
`mouthkeys warmup` loads the selected model. Press Esc in the MouthKeys window to cancel the
current dictation and close the window. Closing normally does not cancel dictation. Both leave
the tray and shortcut service running.

With **X11 delivery** on an X11 desktop, plain **Enter** (including keypad Enter) stops recording
or requests paste during transcription. MouthKeys checks the destination focused at Enter, pastes
once, and keeps the transcript on the clipboard. It never sends Return for this action, even with
Spoken Send enabled. If focus cannot be verified, it only copies. **Esc** cancels before delivery
and dismisses the panel and open controller. These keys are reserved only during dictation.
Disable them under App Settings → Text delivery or with `mouthkeys config dictation_keys off`.
On Wayland, in clipboard mode, or if another binding owns the keys, use the desktop shortcuts.

`launch_at_startup=on` creates a user autostart entry; `show_window_at_login` also opens Settings.
`mouthkeys install-desktop --sync-autostart` applies the saved setting without editing config.
Changing the session type or service environment requires a manual restart.

## Recording and architecture

1. Focus the destination and invoke the recording shortcut.
2. Speak when the panel shows Listening, then stop with the shortcut.
3. Clipboard mode copies the result; paste normally with Ctrl+V or terminal Ctrl+Shift+V.

Toggling off within 200 ms of activation cancels an accidental start. MouthKeys also discards
sub-second takes if the signal stays below the meter's noise floor. Neither case transcribes,
shows a result, or leaves a History entry. Short spoken words still transcribe. An explicit stop
or hold-to-talk release does not use the 200 ms toggle rule.
The optional `skip_silent_recordings` setting also skips near-zero audio up to four seconds.

The service owns capture, a serialized model worker, immutable per-recording settings, and FIFO
jobs. Capture may continue for a newer recording while older jobs transcribe/deliver. `queue_limit`
bounds pending work; cancellation of a newer job does not cancel an earlier dictation. Live words
and energy belong to the current recording, not the previous queued job. Cancel before delivery
suppresses late clipboard/key actions; once delivery starts, cancellation cannot withdraw inserted
text. The separate half-second Spoken Send window remains cancellable.

Capture uses FFmpeg/PulseAudio. Direct inputs start the timer after the first audio buffer.
For PipeWire Bluetooth loopbacks, wait for **Listening**: the physical input must be running
(`pw-dump`) and fresh samples must arrive. All-zero startup buffers can mask headset wake-up,
so MouthKeys waits for nonzero audio or 1.5 seconds of fresh silence (capped at half the
remaining recording time). It retains all samples.
Readiness must complete within five seconds; listening does not wait for speech. Metering uses
actual 20 ms energy buffers, independent of inference. Default recording limit is five minutes;
a duration-limit stop copies without selecting a new automatic-paste destination.

`preview_interval_ms` defaults to 2000. Whisper/provisional-window engines retain completed segments
ending at least two seconds before the snapshot and decode forward from the uncommitted boundary.
Unresolved windows grow rather than skip speech. Stop reuses a useful in-flight/cached tail, without
re-decoding committed text. Boundary accuracy can differ from whole-recording decoding. NeMo's cache-aware path instead advances native encoder/decoder caches; its frontend
still recomputes the observed prefix for correct STFT boundaries. Native inference cannot always be
interrupted immediately; cancelled work must finish or time out, with delivery suppressed and caches
reset before reuse. `native_timeout_seconds` bounds the isolated native worker.

The overlay is a separate optional Qt process, intended not to take focus. It shows provisional text,
waveform, timer, words/WPM, microphone, and optional battery. Regular/compact, top/bottom, size,
offset, preview length, border, sensitivity, and theme are configurable. History offers inline
copy/reinsert; delivery failures offer transcript copy. For a new recording, the panel uses the
pointer's display unless a dragged position still fits. It shrinks if needed. Double-click to reset.
Compositors can override placement and stacking. **Review AI / chats** (also in the panel menu) opens
an expanded, focusable assistant window for conversations, follow-up instructions, execution output,
and review controls. The passive recording panel keeps its no-focus flags; opening the expanded
window is a separate user action. Disable the panel with `recording_panel=off` if it interferes with focus.

## Text delivery

**Clipboard is the default.** Dictation text replaces clipboard contents and remains available for
manual paste. Transcripts are saved before delivery unless history is explicitly disabled. Terminal
text always uses clipboard paste, never simulated character typing.

Automatic delivery requires explicit `delivery=x11` or `delivery=wayland`. `target_policy=stop`
captures the destination at explicit stop; `target_policy=start` captures at recording start.
`return_to_start=on` also captures the starting destination and explicitly permits returning to it.
Without that setting, the application never activates another window. Changed or unidentifiable
destinations fall back to copy.

**App Settings → Text delivery** shows the detected session and warns about incompatible choices
or missing paste tools. `mouthkeys doctor` reports the same checks; a `DISPLAY` set by XWayland
does not make Wayland an X11 session. If automatic paste falls back to copy, the recording panel
shows a notice. See `mouthkeys status` for the reason on compact panels. Choose the paste shortcut
your destination uses.

**Field first, window fallback** (`destination_guard=field_then_window`) is the default check after
enabling automatic delivery. MouthKeys uses the captured field or pane when available. If no field
was identified at capture, it can paste or send in the same focused window on supported desktops.
A recognized password field blocks fallback.
Window checks cannot detect switches between tabs, panes, or fields. If a captured field changes,
MouthKeys copies instead of falling back to the window. Choose **Require field or pane**
(`destination_guard=field`) to copy whenever field identity is unavailable. Existing explicit
`field` settings stay unchanged; the old `window` value still works as an alias.
`mouthkeys paste` remains an explicit focus-now paste in either mode, including Ghostty/other terminals.

| Available desktop evidence | Automatic behavior and limit |
| --- | --- |
| AT-SPI editable field | Stable D-Bus object identity, foreground state, text, caret, and selection checks; verified insertion where the toolkit exposes them. Password fields are excluded. |
| X11 without usable AT-SPI | Window fallback checks X-window continuity, not tab/pane/field identity. |
| Sway/Hyprland without usable AT-SPI | Window fallback checks container/window continuity, not inner-field identity. |
| Other Wayland without usable AT-SPI | Clipboard-only fallback; no generic fabricated destination. |

AT-SPI depends on toolkit/accessibility support. Helpers run out of process with bounded timeouts
and may use distro Python/GI when uv Python lacks GI. Foreground field checks are not a universal
atomic compare-and-swap: validate the actual destination application. Large fields use bounded
snapshot windows; native direct replacement and correction learning require complete snapshots.

`insertion_mode=direct` prefers clipboard-free AT-SPI insertion into an unchanged nonterminal field;
X11 can also use guarded direct typing when window class positively identifies a nonterminal.
Control characters, terminals, unsupported fields, or failed checks fall back to clipboard delivery.
`copy_to_clipboard` controls the additional copy following direct insertion. `edit_delivery=replace`
permits replacement only of the exact captured selection, otherwise output remains reviewable/copied.

X11 example:

```sh
mouthkeys config delivery x11
mouthkeys config paste_shortcut ctrl+v   # Keep ctrl+shift+v for Ghostty and most terminals
mouthkeys doctor                        # Check session and paste tool
```

Wayland clipboard paste needs an existing compatible virtual-key backend:

```sh
mouthkeys config paste_backend wtype    # e.g. Sway; not supported by every compositor
# Or an already configured, user-accessible ydotool daemon:
mouthkeys config paste_backend ydotool
mouthkeys config delivery wayland
```

MouthKeys does not install a privileged ydotool service or change device permissions. The daemon
must inherit `YDOTOOL_SOCKET` when required. `mouthkeys paste` is an explicit focus-now shortcut:
it copies the latest result and sends the paste key to current focus, without reviving an old target.
Do not invoke that action from Settings while expecting another window to receive it.

`verify_paste=on` compares actual field contents after insertion where available. `pasted` means
that field accepted the expected text; `paste_requested`/`insert_requested` mean a request only.
With `restore_clipboard=on`, a separate Qt owner snapshots up to 32 MiB of MIME formats. Restoration
requires retained ownership, so a newer user copy wins. Field-aware paste restores only after
verified consumption; window-only fallback uses the configured delay (`clipboard_restore_delay_ms`).
Unsupported snapshots fall back to ordinary copy. `clipboard_exclude_history=on` supplies an advisory
secret/history-exclusion hint on supported temporary clipboard paths; clipboard managers may ignore it.
Neither hint nor restoration guarantees removal from a manager's existing history.

### Spoken Send

Off by default. Enable `spoken_send`, choose `spoken_send_phrase` (default `send it`), and
`spoken_send_key` (`return`, `shift+return`, `ctrl+return`). A trailing command phrase is removed;
sentence-owned phrases such as “I will send it” are not commands. Use the literal prefix to dictate
the phrase. After supported insertion, a half-second countdown permits cancelling Send without
withdrawing text already inserted. Terminals always receive plain Return.

`send_after_pause=on` allows a trailing phrase plus half a second of quiet to stop and request Send.
More speech or the panel control disarms it. Integrated hold state suppresses automatic quiet-stop
while the activating gesture remains held. Starting a newer recording suppresses an older pending
Send. Configured field/window/compositor continuity is checked again before the key; unsupported
Wayland destinations, clipboard-only delivery, and duration-limit stops do not send.

## Models and microphones

App Settings exposes every Config option in categories; `mouthkeys config` lists current values.
Model/language/device/precision/microphone controls also accept supported custom paths/names. A model
choice does not download or warm it automatically. The model browser filters/sorts installed state,
language, and catalog metadata, and offers explicit download/activate/delete. Its resident-model
label/row indicator uses service-reported engine/model/revision/device/precision, not the current
Settings selection. Unknown RAM, speed, and accuracy are not invented; weight bytes are not runtime memory. Progress/cancel use the Hub
transfer callback where supported. A partial download is not advertised as a ready native/ONNX model.

**Benchmark selected…** measures an already-installed model against an existing WAV (up to ten
minutes / 128 MiB). An optional exact reference enables WER/CER; without one accuracy stays unknown.
The isolated offline worker never records, delivers text, calls AI, or saves transcripts. Reports
retain fixture/reference hashes, artifact metadata fingerprints, software/hardware, load/decode time,
real-time factor, and sampled worker/descendant RSS—not GPU VRAM. Samples can miss peaks and shared
pages can be counted twice. At most 100 private reports are retained. Catalog measurements match the
recorded model/settings/hardware; other rows remain unknown. One fixture is not general accuracy;
OS/device caches are not flushed. Reference normalization and measurement scope appear in each report.
CLI overrides do not change saved settings or start the daemon:

```sh
mouthkeys benchmark greeting.wav --model large-v3-turbo --device cpu --compute-type int8 \
  --reference-file greeting.txt
```

### Speech engines

| `engine` / extra | Available integration | Important limits |
| --- | --- | --- |
| `whisper` / default | faster-whisper, CPU/CUDA, incremental provisional text | Whisper word timings enabled for pronunciation matching; actual checkpoint quality varies. |
| `onnx` / `[onnx]` | Parakeet TDT v2/v3, Canary 1B v2 / 180M Flash | Offline VAD chunks, not native streaming; no onnx-asr hotword decoder. |
| `transformers` / `[transformers]` | Nemotron 3.5/English, Qwen3-ASR 0.6B/1.7B `-hf`, Cohere Transcribe | Builtin Transformers classes, provisional inference; no downloaded Python model code. Cohere needs explicit language and gated access where required. |
| `nemo` / `[nemo]` | Parakeet TDT v2/v3, Realtime EOU 120M (Flash equivalent), Nemotron 3.5 | TDT v2/v3 use offline/provisional windows with native vocabulary and word times; Flash/Nemotron support native cache-aware streaming. Realtime EOU English output is uncased/unpunctuated. |

Install only needed extras, after closing the application/service yourself. CPU native example
with a uv version supporting `--torch-backend` (verified with uv 0.13.5):

```sh
uv tool install --python 3.13 --torch-backend cpu './linux[gui,transformers,nemo]'
# ONNX and optional speaker labels instead:
uv tool install --python 3.13 './linux[gui,onnx,diarization]'
```

For CUDA, use compatible PyTorch/CTranslate2/ONNX Runtime builds and NVIDIA libraries; selecting
`device=cuda` cannot supply those system components. Native engines support default/auto/float32/
float16/bfloat16; cache-aware NeMo streaming requires float32. ONNX supports default/auto/float32/int8.
Whisper `compute_type=default` follows stored precision with hardware fallback; `auto` chooses a fast
supported type, and `int8` may reduce CPU memory. Existing precision choices are preserved outside
an explicit Setup route change, which resets precision to the new backend's default.

```sh
mouthkeys config engine onnx
mouthkeys config model nemo-parakeet-tdt-0.6b-v3
mouthkeys config device cpu
mouthkeys config compute_type default
mouthkeys download
mouthkeys warmup
mouthkeys models
```

Native examples use `engine=nemo` with `nvidia/parakeet_realtime_eou_120m-v1`, or
`engine=transformers` with `Qwen/Qwen3-ASR-0.6B-hf`. Select the model before explicitly downloading.
`model_revision` pins Hub artifacts; native caches distinguish revisions. Cohere's catalog default
uses compatibility revision `refs/pr/6`; changing that choice requires a compatible checkpoint.
Gated downloads require accepting the publisher's terms and supplying `HF_TOKEN` to the process
performing the explicit download. Missing extras/artifacts fail with setup instructions, not hidden
fetches. Native runtime uses private pipe workers with Internet sockets denied by libseccomp, plus
offline library settings; local Unix IPC remains available. No account is needed for cached local use.

`native_streaming=on` selects supported NeMo cache-aware inference. `streaming_latency` is `model`
or a supported 80/160/320/560/1120 ms context preset, not a guaranteed end-to-end latency.
`asr_max_tokens` bounds native generation; `native_timeout_seconds` bounds worker operations.
`mouthkeys delete-model MODEL` removes only app-owned cache artifacts for the selected engine/revision,
never a user-entered local directory. Deleting cache does not unload a resident model; warm another
model or restart the service yourself.

### Microphones, media, and appearance

The Microphone page edits ordered Preferred, fallback, and Never groups (drag or move buttons),
shows capture's actual meter, and selects sound output. CLI equivalents are comma-separated source
names in `microphone_preferred`, `microphone_fallback`, and `microphone_never`. Explicit source
selection never overrides Never. Choose source names from `pactl list short sources`; `.monitor`
records system output rather than your microphone. Startup retries ranked inputs after capture or
readiness failure, excluding failed inputs for 60 seconds in daemon memory. Readiness/retries have
an eight-second work budget and bounded process cleanup; cancellation/status remain available.
An unplugged active device is reported, not silently spliced to a different microphone mid-recording.

Overlay microphone picks are temporary for the daemon session; they leave saved ordering and system
defaults untouched. Picks during recording switch capture immediately. App Settings source changes
are persistent and also apply to active capture. CLI:

```sh
mouthkeys microphone SOURCE            # temporary session choice; active switch if recording
mouthkeys microphone SOURCE --persist  # also save for future daemon sessions
```

Switching restarts capture and has a real brief gap. Already captured PCM is preserved in order in
the same recording; no silence or word timings are fabricated. A failed switch tries another allowed
input, otherwise processing finishes without automatic delivery. One bounded private segment
temporarily exists alongside the canonical recording and is removed on stop/next startup after a crash.
If old capture shutdown cannot be confirmed, new capture stays blocked; retry Stop/Cancel after the
device recovers rather than opening overlapping microphone processes.

`pause_media=on` uses `playerctl`/MPRIS, resuming only players this session paused and only if still
paused. `sounds_enabled` independently enables/disables recording cues while retaining the chosen
preset. `sound_preset=fluid_sfx_0` through `fluid_sfx_4` correspond to upstream Sound 1–5; only Sound 1
includes an upstream stop cue. `none` is silent; `custom` uses `sound_file`/`sound_stop_file`; legacy
`mouthkeys` retains the earlier Linux start/stop pair. Custom paths default empty, so default settings
play nothing. Preview buttons explicitly play the chosen cue even with recording sounds disabled.
`sound_volume`/`sound_output` choose volume/output.

`mic_battery=on` polls supported Hollyland Lark A1 receiver status only when it is the selected
capture source. The Linux adapter checks vendor/product and HID status-report descriptor, sends
only the fixed heartbeat, and reports unavailable/permission-denied rather than changing permissions.
Receiver access, firmware behavior, and actual battery readings require hardware validation.

Tray hosting varies by desktop (GNOME may need an AppIndicator extension). `tray=on` enables it;
Quit tray exits the UI, not the recording daemon. Active GUI workers/file transcription guard quit.
`show_microphone_alerts`/`show_paste_alerts` control their notifications. `show_ai_alerts=on` (default)
notifies when AI cleanup/routing fails and formatted raw text is used; disabling it suppresses that
notification, not the recoverable status/history. Theme is system/light/dark.
`hide_from_taskbar=on` applies Qt's Tool-window hint to the main Settings window, requesting exclusion
from the desktop taskbar/app switcher. Default is off; Save applies a changed hint. This is separate
from `tray`, and the window manager/compositor decides how to honor it.
Help includes a bounded diagnostic-log viewer and a prefilled issue draft; it never sends feedback
without the user submitting it.

### History and temporary audio

History is in `$XDG_STATE_HOME/mouthkeys` (normally `~/.local/state/mouthkeys`), configuration in
`$XDG_CONFIG_HOME/mouthkeys`, models in `$XDG_CACHE_HOME/mouthkeys`. The user-private control socket
uses `$XDG_RUNTIME_DIR/mouthkeys`, falling back to the state directory. State/config directories
are private; transcript/audio/export files are private. Diagnostic logs do not intentionally contain
transcripts. Clipboard managers and destination applications have their own retention policies.

History includes searchable text/app/window metadata, duration/counts, and raw/final text. Raw text
is persisted before optional AI and final text before desktop delivery. Recordings are never retained
as history: private runtime WAVs exist only while capture/transcription and optional processing run.
They are deleted on success, failure, cancellation, and shutdown. Crash leftovers are removed on next
daemon startup, along with recordings saved by older versions. Runtime storage falls back to the
state directory if `$XDG_RUNTIME_DIR` is absent; a crash can leave temporary audio until next startup.
There is no audio replay, export, or reprocessing; record again after recognition failure. Transcript
copy/paste remains available after desktop delivery failure. Retired `save_audio`, `audio_budget_mb`,
and `reprocess_shortcut_key` settings are ignored in old configurations and backups.

`save_history=off` instead keeps the latest dictation only in memory and records in private runtime
temporary files, removed on completion/cancel/shutdown and cleaned after a crash on next service start.
No raw/final transcript row is saved for that attempt. Copy/paste latest uses this memory result,
not an older stored transcript. Restart clears it. Explicit dictionary learning/enrollment remains
separately configured persistent user data. Disabling history also suppresses automatic file-history
saving. `save_file_history` and `file_history_limit` independently bound the file browser.

Shutdown/SIGTERM stops capture without starting delivery and deletes interrupted audio. Cancel
discards the ongoing attempt and clears any already-saved raw cancelled text.

```sh
mouthkeys history --query phrase --limit 100 --offset 0
mouthkeys copy --id ENTRY_UUID
mouthkeys clear-history --yes
mouthkeys delete-audio --yes
mouthkeys shutdown
```

## Dictionary, learning, and pronunciation

Custom Dictionary supports multiple triggers, enable switches, punctuation/action aliases, private
JSON import/export, and spoken-trigger training. **Train by voice** records the recognizer's actual
output without delivery, then lets you review a replacement. This differs from acoustic enrollment.
Formatting includes upstream's 40 default punctuation/symbol rows and aliases, editable actions,
QQ/trailing Q, casing, and trailing-period removal. Existing saved dictionaries are preserved; reset
controls restore the expanded defaults. `spoken_formatting=on` recognizes the configurable literal
prefix: `Hello literal comma world` becomes `Hello, world`; `literal next line`/`next paragraph`,
tab, and space actions share that prefix. Symbol-aware spacing, paired quotes, and action-adjacent
ASR punctuation cleanup preserve untouched punctuation. Punctuation/action rows are independently enabled.

`literal_formatting=on` normalizes supported slash commands (including `/ plan` → `/plan`) without
rewriting paths/prose, and explicit `mention Paul`/`at the rate Paul` forms. Relaxed `at Paul` requires
captured Slack/Discord/Teams application context and a supported lead-in; ordinary `at work` or
possessives remain prose. Smart capitalization skips closing quotes/brackets when reading the actual
preceding field text. Enable **Space between dictations** in **App Settings → Text formatting** or
run `mouthkeys config space_between_dictations on`. It adds a trailing space even when AT-SPI context
is unavailable, so consecutive pastes separate in terminals and TUIs that preserve trailing spaces.
Leading spacing and smart capitalization still require actual preceding field text. App-specific
slash/mention autocomplete can trim the trailing space for supported tokens. Optional AI cleanup can
also trim spacing.
`remove_trailing_period` removes one final period, including from an ellipsis; it is an explicit toggle.
`remove_pause_ellipses` (on by default) drops the `...` that speech models write for pauses, before
spoken punctuation runs, so a dictated `literal three dots` still renders. Turn it off with
`mouthkeys config remove_pause_ellipses off` or in **App Settings → Text formatting**.

Editable fillers have reset controls and one-time inline **Keep** / **Keep removing** offers in
Settings and Setup tryout. Detection uses only local region/timezone; a Minnesota-like tryout changes
the wording without asserting location from a shared Central timezone. Either answer persists once;
keeping removes the offered word from the filler list. No location lookup or modal/focus change occurs.

**Learning & Vocabulary** offers three separate controls:

- `automatic_learning=on`: after a **verified actual insertion**, observe the same foreground editable
  field for `learning_observe_seconds` (default 30). Only stable edits within the anchored delivered
  range count; no guessed spelling correction, terminals, passwords, or partial field snapshots.
  `learning_min_occurrences` defaults to 2. Review Accept/Dismiss suggestions; `learning_confirmation=off`
  explicitly permits automatic acceptance. Accepted pairs become replacements/custom vocabulary.
  Full field contents stay in memory, not the learned-pair file. New recording/cancel stops observation.
- Pronunciation enrollment: supply a 1–5-word spelling and record at least two consistent isolated
  0.25–10 s takes. `pronunciation_matching=on` uses local cepstral/DTW templates, not Apple embeddings.
  With actual Whisper/NeMo/Transformers Nemotron word timings, only matched word spans are replaced inside a longer utterance;
  outside text, punctuation, and observed intervals are preserved. Without actual alignment, only
  short whole-phrase matching is available. Ambiguous labels/distractors abstain. The search budget
  (`pronunciation_span_budget`, default 2000 comparisons), distance-cell/time caps, and 1–5-source-word
  candidate limit bound work; incomplete coverage is reported rather than claimed exhaustive.
  These scores are heuristic similarity, **not** calibrated recognition accuracy or speaker identity.
  Optional `pronunciation_aligner_model` accepts a complete cached Whisper alias/path (blank disables).
  This supplies real forced-alignment intervals when the primary backend lacks them, including
  ONNX/Qwen/Cohere; existing native intervals take precedence. It loads a second CPU/int8 model
  (two threads), adding memory and latency, without changing the primary ASR or downloading weights.
  Exact text coverage, real segment bounds, likelihood and work limits must pass; uncertainty leaves
  raw ASR untouched and reports a warning. Native alignment calls are not preemptible; the bounded
  segment/token and inter-call budgets are not a hard wall-clock deadline. Turning pronunciation
  matching off or clearing this setting releases the secondary model.
- `vocabulary_boosting=on`: up to 256 custom terms have optional positive floating-point weights
  (blank means default) and explicit aliases. Enabled replacement-dictionary terms join the effective
  decoding vocabulary with weight 8; this does not rewrite saved custom terms. Whisper/Qwen hints
  remain bounded to five repetitions per term and 4096 UTF-8 bytes. NeMo uses a real weighted decoder
  context graph, including the explicit Parakeet TDT v2/v3 routes. ONNX has no native hotword facility;
  choosing a native route never downloads or switches models implicitly. Aliases are explicit literal
  normalization, not approximate acoustic guesses.

Acoustic features, learned pairs, and vocabulary are private configuration data. Delete unwanted
pronunciation profiles/vocabulary through their page. Dictionary transfers include custom vocabulary;
native format also preserves punctuation/actions and enable states. Upstream format exports enabled
replacements as `from`/`to` plus `customWords`. Imports accept both formats and API `items`/`entries`,
with explicit merge/replace; absent sections remain unchanged. Both stores validate before writes.
A complete backup additionally includes pronunciation features. Generalizing enrollment
quality to real speakers/noise requires actual voice tests.

```sh
mouthkeys dictionary-import dictionary.json --mode merge --yes
mouthkeys dictionary-export portable.json --format upstream
```

## Optional AI cleanup, prompts, Command and Edit

`ai_enabled=on` sends transcript **text**, not audio, to the selected local/remote endpoint.
In **App Settings → AI cleanup** the switch is labelled **AI cleanup**; the provider, endpoint, and
model it requires sit directly below it.
Remote endpoints require HTTPS; only loopback permits HTTP. Redirects are rejected. API keys live in
the environment variable named by `ai_key_env` (default `MOUTHKEYS_AI_API_KEY`) or desktop Secret Service,
never URL/profile/backup fields. `ai_credential_source=environment` preserves existing behavior.
An empty AI key-variable name is supported for unauthenticated local servers. Restart the service
manually after changing its environment. Configure model, prompt, output limit, and timeout explicitly.

For GUI-only credentials, install `libsecret-tools` and run a desktop Secret Service (for example
GNOME Keyring or a compatible KWallet service). App Settings and profile editors offer **Save API key
in desktop keyring** / **Delete** actions. Saving a key selects `secret-service` in that editor;
Save settings/profile to apply. Keys are matched to the exact provider protocol and endpoint.
Changing endpoints never reuses a different endpoint's key. Locked/missing keyrings fail explicitly;
there is no silent environment/plaintext fallback. Opening Settings does not read the keyring.

```sh
mouthkeys credential set               # hidden interactive prompt, never a command argument
mouthkeys config ai_credential_source secret-service
mouthkeys credential delete
# credential set/delete --profile PROFILE_UUID targets that profile's endpoint.
# credential set --stdin supports a private pipe; the CLI never prints the key.
```

| `ai_provider` | Example full endpoint |
| --- | --- |
| `compatible` | `https://api.openai.com/v1/chat/completions` |
| `anthropic` | `https://api.anthropic.com/v1/messages` |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent` |
| `ollama` | `http://localhost:11434/api/chat` |

**Verify connection** sends a fixed small test, not your saved prompt/transcript. Compatible verification
uses `max_tokens=32`; a gateway requiring another token-limit convention may reject that test even
if normal cleanup works. **Discover models** uses recognized protocol routes or an explicit same-origin
`ai_models_endpoint`. Neither action runs when merely opening Settings. Reasoning controls use
`ai_reasoning_parameter`/`ai_reasoning_value`: supported dotted thinking/reasoning fields with scalar
JSON/string values, never model/messages/auth overrides. Support varies by provider/model.

`ai_streaming=on` uses native compatible/Anthropic/Gemini SSE or Ollama NDJSON. By default only output
text appears. `ai_show_thinking=on` separately displays reasoning content the external provider
actually returns; it does not request unavailable internal reasoning or enable provider thinking by
itself. Provider reasoning configuration remains explicit. Cancellation closes the owned stream;
initial connection remains timeout-bound.
Truncated/premature/error streams never deliver partial text. Cleanup failure visibly falls back to
formatted raw text; provider error bodies and keys are not echoed into diagnostics.

AI Prompts stores named profiles, provider/model settings, and optional shortcuts. Routing priority:
explicit `--profile` > matching application/mode route > mode default. `ai_scope=selected` restricts
normal dictation cleanup to routed apps. `edit_profile`/`command_profile` independently choose
`default`, `off`, or a profile UUID; default shares global provider but uses the built-in mode prompt
or `edit_prompt`/`command_prompt`, while a selected profile supplies its own provider and prompt.
`ai_custom_prompt_only=off` (default) combines the upstream built-in dictation base instructions with
the effective dictation body, whether global `ai_prompt` or a named profile. On sends that custom body
alone; a body already containing the full base is not prefixed twice. The same composition is used by
normal cleanup, typed/voice prompt playgrounds, CLI and API. Command/Edit keep their separate mode
prompts. Typed/voice draft-prompt tests show results without desktop insertion. Selected text is data,
not an instruction override.

### Command/Edit conversations

Command and Edit support persistent conversations with New/Switch/Rename/Delete controls. The private
`assistant.sqlite3` store keeps at most **50 chats total across both modes**, with 200 messages/1 MiB
of message text per chat. Command execution receipts are separately capped at 100 events/512 KiB
per session. Provider context uses only recent complete turns, bounded to 32 messages/240 KiB; older
saved turns are not necessarily sent again. Chat deletion removes its saved session, not text already
copied to another application or data retained by an external provider.

With `save_history=off`, typed and voice follow-ups share bounded in-memory private context rather
than writing session messages to SQLite. Previously saved chats are not implicitly deleted. Complete
backups merge saved assistant sessions by UUID; legacy backups without assistant-session records
leave current sessions intact.

Command Mode proposes an editable shell command, explanation, and optional absolute working
directory. `command_confirm` controls execution in both typed and voice flows:

- `on` (default): every generated command needs concrete review of the exact command/directory.
- `destructive`: upstream's command-text heuristic asks for recognizable destructive commands;
  other generated commands run automatically. This heuristic is not a shell parser or sandbox.
- `off`: generated commands run as your user without individual confirmation.

App Settings exposes all three policies. A blank directory resolves to the process's absolute current
directory. Each command is bounded to 30 seconds/64 KiB output; cancellation stops its child process
group. Observed command, working directory, exit status, output, timeout/truncation/cancellation are
retained as bounded receipts even when continuation is off or a later provider request fails.
Receipts use private session storage with history on and memory with it off; explicit follow-ups
can still see the execution outcome. `command_continue=on` sends command results, including output,
to the selected AI provider for another proposal. The confirmation policy applies independently to
each proposal; automatic chains stop at 20 steps. `command_continue=off` stops after the current
execution, not explicit user follow-ups, and does not discard execution receipts.

Edit supports typed/captured selected text, generated content, and follow-up instructions applied
to the previous assistant result unless a new selection is supplied. Default `edit_delivery=review`
shows output for Copy and, when a matching captured field selection exists, **Replace captured selection**
or separately confirmed **Return to captured field + replace**. The ordinary review action never
activates another window. Acceptance rechecks the exact field/text/selection, consumes the proposal
before desktop work, and cannot be replayed; changed/unsupported destinations copy instead. CLI:
`mouthkeys accept-edit --id RECORDING_UUID`, optionally `--return-to-target` for explicit focus return.
Typed-only text without a captured destination remains Copy-only. Opt-in `edit_delivery=replace`
allows automatic replacement subject to the same captured-selection checks. **Cancel request**
is separate from **Cancel recording** and suppresses late results/deltas and stale-chat output.
Provider-returned thinking display is optional, display-only rather than saved assistant-message
content, and does not constitute a command authorization.

```sh
mouthkeys toggle --profile PROFILE_UUID
mouthkeys start --mode command
mouthkeys start --mode edit --selected-text 'Original text'
mouthkeys assistant-history --mode command
mouthkeys assistant-history --mode edit --new
mouthkeys assistant-history --id CHAT_UUID --select
mouthkeys assistant-history --id CHAT_UUID --rename 'Project follow-up'
mouthkeys assistant-history --id CHAT_UUID --delete --yes
```

## File transcription, stats, backup, and API

File Transcription accepts picker/drop input, separate persistent search/copy/export/delete history,
TXT/JSON export, duration and processing time. Available segment log probabilities produce an explicitly
labeled confidence estimate; unsupported engines leave confidence unknown, not fabricated. Transcription
uses no microphone or automatic clipboard/key delivery. CLI is stdout/export only unless
`--save-history` is requested.
GUI saving also respects `save_history` and `save_file_history`. The GUI shows actual decode,
diarization, transcription, save/export stages and completed/total chunks when available; otherwise
it uses an indeterminate stage, not fabricated percentages. **Copy result** explicitly copies the
completed transcript. CLI `--progress` writes structured `transcription_progress` events to stderr
without mixing them into transcript stdout.

```sh
mouthkeys transcribe recording.wav --progress --json --output transcript.json
mouthkeys transcribe recording.wav --save-history
mouthkeys file-history --query meeting
mouthkeys delete-file-history --id RESULT_UUID --yes
# Omit --id to clear file-transcription history, after reviewing the action.
```

Optional `[diarization]` uses sherpa-onnx CPU segmentation/embedding models, downloaded explicitly:

```sh
mouthkeys download-speakers
mouthkeys config file_speaker_labels on
mouthkeys config file_speaker_count 0   # 0 automatic; 1–20 explicit
```

Default `file_diarization_mode=turns` identifies speaker turns first and transcribes those audio slices;
uncovered audio is also decoded so missed turns do not silently drop words. `overlap` retains the
older whole-file/majority-overlap segment attribution as an explicit alternative. Diarization is
speaker labeling, not identification; speaker accuracy, overlap, and short turns require real recordings.

Stats includes time windows, saved-time estimate against `typing_wpm`, totals, current/best streaks,
weekend policy, daily charts, app/peak/record summaries, and milestones. It derives from local history;
disabling history also removes those attempts from durable stats.

Backup exports private settings/profiles/mode routes, dictionary/vocabulary/pronunciation
features, dictation/file-history/assistant-session records (including saved command output receipts),
without recording audio. Restore validates before applying and merges history by UUID. Environment
secrets are not exported.
Learning-policy observation counts/dismissal cooldowns and in-memory pending suggestions are not the
same as accepted dictionary data; backups preserve accepted data, not an active field observation.

```sh
mouthkeys backup-export backup.json
mouthkeys backup-preview backup.json
mouthkeys backup-import backup.json --yes
mouthkeys dictionary-export dictionary.json
mouthkeys dictionary-import dictionary.json --yes
```

Restore also accepts upstream MouthKeys schema-1 JSON. Settings shows a transcript-free preview
before confirmation and verifies the same file hash on apply. CLI `backup-preview` is read-only and
does not start a daemon or create a history database. Supported settings, dictionary, prompt
profiles, and history UUIDs/raw/final text/actual AI metadata migrate; audio metadata is not audio
bytes. Missing Linux-only stores remain unchanged. Apple acoustic embeddings need Linux re-enrollment;
shortcuts, device IDs, unsupported model routes and settings are reported, not guessed. Imported
provider credentials are never inherited from a generic environment key; configure endpoint-scoped
credentials before explicitly activating imported prompts. Imported AI selections/application routes
remain inactive until reviewed. To translate macOS app identities, pass `--app-map apps.json` to
preview/import, where the JSON object maps bundle IDs to Linux app names. Preview reports unmapped
bindings. Upstream JSON does not contain per-profile provider pins, audio bytes, file history or
assistant conversations; these cannot be recovered from it.

Optional loopback API: set `api_enabled=on`, port, and a service environment token named by
`api_token_env` (default `MOUTHKEYS_API_TOKEN`, at least 24 characters), then restart yourself.
Every request requires `Authorization: Bearer TOKEN`. Browser-origin/rebinding requests are rejected;
no CORS, remote binding, or arbitrary input file paths. Routes include health/history/stats,
`GET/POST /v1/dictionary/replacements`, `GET/POST /v1/dictionary/custom-words`,
`POST /v1/postprocess` (`text`, or plain UTF-8 body), and `POST /v1/transcribe` (`audioBase64` or
legacy `audio_base64`, or raw encoded audio body). Arbitrary file paths remain rejected; upload bytes.
History/replacement routes return upstream-compatible `{count, items}` envelopes by default;
`?format=native` preserves legacy Linux array responses. History includes ISO timestamps and raw/final
aliases and `processingModel`; new records track actual AI success/failure/model, while legacy unknown AI metadata stays null.
Transcription adds `sampleCount`/`provider`; postprocessing adds `provider`/`model` without removing
Linux result fields. Custom-word entries contain `text`, optional numeric `weight`, and `aliases`;
append/replace writes validate before saving. Requests cap at
25 MiB, uploaded decoded audio at ten minutes, concurrent connections at eight, and reads at 15 seconds;
API inference is serialized and shares the recording model lock.

## Parity and limits

See [PARITY.md](PARITY.md) for the full upstream-baseline acceptance ledger and exact evidence gaps.
Major limits are desktop/toolkit capabilities, optional engine dependencies/checkpoint access,
model/hardware measurements, and actual compositor behavior—not blanket bans on optional features.
Apple-only APIs/notch rendering are replaced by Linux equivalents, not shipped as pretend adapters.
A mock test, tiny random-weight smoke, or working protocol parser does not prove pretrained accuracy,
real clipboard timing, foreground behavior, or receiver battery readings.

## Development and validation

Run the repository-required headless checks and build:

```sh
./linux/check.sh
```

It syncs locked Python 3.13 GUI dependencies, runs the [prek quality suite](../docs/QUALITY.md),
and runs `uv build linux`. Tests use fake capture/clipboard/key adapters, isolated XDG directories, bounded
waits, and no live microphone, clipboard, synthesized keys, visible windows, focus changes, or sounds.

Existing-fixture pretrained checks are separate from the default headless suite and require weights
already present locally. [Recorded Whisper evidence](tests/whisper_smoke_evidence.json) verifies the
public greeting fixture with existing large-v3 and large-v3-turbo snapshots: real word timings and
committed-preview continuation; turbo also exercises file-history save and private TXT/JSON export.
Internet sockets were denied, with isolated XDG directories and no microphone/desktop effects.
This is a scoped recognition regression, not broad accuracy, language, latency, or memory validation.

```sh
uv run --project linux python linux/tests/smoke_transcription.py \
  --model /absolute/path/to/existing/snapshot --word-times --stream --file-workflow \
  --report /tmp/mouthkeys-whisper-acceptance.json
```

The script never downloads. If weights are absent, a separate `mouthkeys download MODEL` is an
explicit download request; model selection alone does not authorize it.

For actual native library inference without downloading a pretrained checkpoint, use an isolated CPU
environment rather than modifying the installed app:

```sh
uv venv --python 3.13 /tmp/mouthkeys-native-smoke-env
uv pip install --python /tmp/mouthkeys-native-smoke-env/bin/python \
  --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchaudio==2.11.0
uv pip install --python /tmp/mouthkeys-native-smoke-env/bin/python \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu -e './linux[transformers,nemo]'
/tmp/mouthkeys-native-smoke-env/bin/python linux/tests/smoke_native.py \
  --build-tiny qwen --artifact /tmp/mouthkeys-tiny-qwen --report /tmp/mouthkeys-qwen-smoke.json
/tmp/mouthkeys-native-smoke-env/bin/python linux/tests/smoke_native.py \
  --build-tiny cohere --artifact /tmp/mouthkeys-tiny-cohere --report /tmp/mouthkeys-cohere-smoke.json
/tmp/mouthkeys-native-smoke-env/bin/python linux/tests/smoke_native.py \
  --build-tiny nemo --artifact /tmp/mouthkeys-tiny-nemo --stream --word-times \
  --report /tmp/mouthkeys-nemo-smoke.json
```

Artifact destinations must not already exist. These smoke builders use real installed model classes,
synthetic tokenizers/random tiny weights, and the existing WAV fixture. They exercise loading,
inference, streaming/caches, timings, and worker isolation—not pretrained recognition quality.
For an existing Parakeet Flash or NeMo Nemotron checkpoint, exercise real word timings and repeated
stream prefixes with:

```sh
/tmp/mouthkeys-native-smoke-env/bin/python linux/tests/smoke_native.py \
  --engine nemo --artifact /absolute/path/model.nemo --revision REVISION \
  --stream --stream-repeat 3 --word-times --expect-greeting \
  --report /tmp/mouthkeys-native-acceptance.json
```

For an existing Qwen checkpoint directory, use `--engine transformers --expect-greeting` without the
streaming and word-timing switches. [Pretrained evidence](tests/pretrained_native_evidence.json)
records the pinned revisions, actual cache continuation/reset, and scoped English recognition for
all three on CPU. Inference runs offline; neither this fixture nor tiny weights establish broad
accuracy, language coverage, or performance.

The workflow defines a patch bump after successful **push-triggered** `main` runs: `uv version`,
validation, and one commit updating `linux/pyproject.toml`/`linux/uv.lock`. Confirm a run actually exists
for the pushed SHA; if no push run appears, start `gh workflow run build.yml --ref main` on this fork
and check its result. Manual dispatch validates but does not run the push-only version job.
Pull any resulting version commit before reinstalling.
The application performs no update polling. Linux changes target this personal fork, not upstream macOS.

Test the built wheel separately from an editable checkout or the installed application:

```sh
uv build linux
uv venv --python 3.13 /tmp/mouthkeys-wheel-env
uv pip install --offline --python /tmp/mouthkeys-wheel-env/bin/python \
  './linux/dist/mouthkeys_linux-0.2.1-py3-none-any.whl[gui]'
timeout --kill-after=5s 45s /tmp/mouthkeys-wheel-env/bin/python -I \
  linux/tests/smoke_distribution.py \
  --expect-version 0.2.1 --report /tmp/mouthkeys-wheel-evidence.json
```

Use the current artifact version and a new temporary environment. Offline installation needs its
dependencies already cached. The probe denies Internet sockets, uses private temporary XDG paths,
starts/stops only its isolated daemon, checks CLI→Settings configuration and packaged assets, and
constructs Settings hidden/offscreen. It does not replace the user's app, capture audio, touch the
clipboard, synthesize keys, play sounds or show windows. This is packaging/runtime evidence, not
compositor or microphone acceptance.

### Manual desktop and hardware checklist

Headless tests cannot complete these checks. Record compositor/toolkit/backend/version and relevant
configuration before marking a setup verified:

- Cold microphone/Bluetooth start: speak when Listening appears; check first word, immediate meter,
  silence readiness, stop/cancel/duration-limit microphone release, and interrupted-audio deletion.
  Fail a present preferred input and confirm bounded alternate retry/quarantine; cancel during startup.
  Switch active source from overlay/Settings/CLI; confirm temporary versus persistent selection,
  ordered temporary audio, reported restart gap, old-source failure recovery and no overlapping captures.
- Quick re-toggle: check the panel closes without an error or History entry. Repeat with a silent
  sub-second take, then speak a short “yes” or “no” and confirm it reaches the clipboard.
- Editor and Ghostty/other terminal: Unicode/newlines, normal clipboard paste, direct nonterminal
  insertion, and no simulated character typing into terminals. With `space_between_dictations=on`,
  paste two recordings into one TUI input; check the separator and that the first has no leading
  space when cursor context is unavailable.
- Focus safety: switch windows, fields, tabs, terminal panes, and virtual desktops while processing.
  Test active-window changes where a toolkit leaves its old child locally focused. Stale, protected,
  or unidentifiable destinations must not receive automatic text/Send.
  Test field-first window fallback separately from the strict field guard; verify focus-now Paste
  still uses clipboard paste in Ghostty when automatic field-aware delivery is unavailable.
- Start target and explicit return: verify `target_policy` both values and `return_to_start` off/on;
  no cross-window activation without the latter. Edit replacement must use exactly the captured
  selection; modify selection/text before completion and confirm review/copy fallback.
- Queue and cancel: record twice while inference runs; verify FIFO delivery, responsive status,
  queued × cancellation, stale preview suppression, and no late output after cancel/new recording.
  With the MouthKeys window focused, press Esc during capture and again during transcription;
  verify the window closes, neither take is delivered, and the desktop shortcut still works.
- Clipboard restoration: text/image/file MIME formats, slow consumers, rich formats, and user copy
  during delivery. Confirm user-copy wins and observe whether your clipboard manager honors hints.
- X11, Sway, Hyprland, GNOME/KDE Wayland: validate the actual AT-SPI/window backend and virtual-key
  tool in use. Missing field/compositor support must copy instead of inventing a destination.
- Spoken Send: phrase/literal/sentence cases, configured modifier, terminal Return, half-second cancel,
  continued-speech disarm, newer-job suppression, and held-key release/overlapping shortcuts.
- Panel/tray: no focus theft while typing; light/dark/compact/placement/drag/reset; inline reinsertion,
  failure recovery, tray close/reopen/quit guards, startup/window preference, notifications, and
  taskbar/app-switcher hint off/on independently of tray visibility.
  Trigger shortcuts on displays of different sizes and after disconnecting one; check the whole
  panel stays visible, including with a large offset or after dragging to an edge.
- X11 dictation keys: in an editor and Ghostty, try Enter while recording and during transcription.
  Check one paste, clipboard retained, no submit. Change focus before delivery and check copy only.
  Try Esc during both phases and check dismissal, no late paste, and normal keys afterward.
- Integrated shortcuts: explicit X11 keyboard/mouse grabs or portal consent/denial; multiple chords,
  conflict errors, hold/toggle/automatic, autorepeat, overlapping primary shortcuts, profile binding,
  and terminating/reconfiguring the listener while a gesture remains held.
- Microphones/media/sounds: reorder/exclude/disconnect devices, output selection, actual meter,
  pause/resume only players the app paused, user playback changes, all five sound presets, recording
  sound enable switch, explicit previews while disabled, and custom cue/output routing.
- Lark A1: confirm receiver-source gating, report-descriptor matching, permissions/unplug/replug,
  actual transmitter/battery values, and no settings/firmware writes beyond the documented heartbeat.
- Learning: edit a verified insertion, including selecting then replacing a word; test repeat/cooldown,
  Accept/Dismiss/confirmation-off, focus/new-record/cancel/opt-out, password/terminal/large-field refusal.
  Confirm only accepted words/pairs—not full surrounding field contents—persist as dictionary data.
- Pronunciation/vocabulary: independent real takes, homophones/distractors/noise, embedded spans,
  timing/punctuation preservation, budget warnings, ambiguity abstention, and each supported engine's
  native vocabulary mechanism. Similarity scores are not proof of recognition accuracy.
  Compare native timing versus the optional cached aligner on ONNX/Qwen/Cohere, uncertain-language
  abstention, opt-out memory release, and added CPU latency/RAM; cancel must still suppress delivery.
- AI: explicit Verify/Discover only, local then configured cloud provider, reasoning/streaming,
  per-mode/app/shortcut routes, draft tests, typed/voice cancel, failed/truncated response fallback,
  no desktop output from prompt tryout, exact shell-command/directory review under `command_confirm=on`,
  heuristic review under `destructive`, bounded automatic execution only under configured policy,
  and custom-only/base-composed prompts in normal dictation and both playgrounds.
  Verify explicit keyring save/delete/unlock and endpoint/profile changes; no keyring read on Settings
  open, no secret in backups/logs/command arguments, no fallback to unrelated environment credentials.
- Conversations: new/switch/rename/delete in both modes, typed ↔ voice follow-ups, history-off memory,
  backup/legacy restore, long-context trimming, visible returned-thinking opt-in, cancellation while
  switching sessions, command-result continuation, nonzero exits/timeouts, 20-step boundary, and
  child-process cancellation. With policy `on`, verify each next command needs another confirmation;
  with automatic policies, verify policy transitions, chain limits, and continuation-off behavior.
- Setup/formatting: language→compatible route without implicit download/load, stale tryout callbacks,
  inline regional offers/one-time answers, full symbol/action aliases, preserved prose/paths, actual
  chat-app mentions, smart capitalization after quoted sentences, and autocomplete spacing.
- Expanded assistant/Edit: explicitly opening the focusable panel surface, follow-up chats/results,
  captured-selection review/return controls, stale/new-job refusal, one-shot acceptance and Copy fallback.
- Files: mixed speakers/overlap/brief turns/missed turns, labels/confidence unknowns, TXT/JSON, persistent
  browser copy/delete/restart, private backup roundtrip, and history-off behavior.
- Backup migration: preview a real upstream JSON, inspect unsupported/pending bindings, verify no
  credential reuse or imported AI activation, then explicitly configure/select an imported draft.
  Verify raw/final/history UUIDs, retention budget, and unchanged Linux-only stores without audio bytes.
- Benchmark: representative WAV plus exact reference, recorded hardware/software/precision, cancel,
  private report retention, and unmatched rows staying unknown. Compare only matching fixture/reference
  contexts; sampled RSS and one short fixture do not establish peak RAM or broad recognition quality.
- Pretrained engines: after authorized download/access, evaluate chosen language/model/revision,
  warmup, long dictation boundaries, native cache-aware finalization, resource use, and real accuracy.

The macOS application, Xcode tooling, and tests remain maintained upstream.
