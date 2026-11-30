# Working on this repo

Two halves. **The studio pipeline works and is what gets used.**

The training half has two threads:
- **SMB3 PPO training is on hold** — the agent speedruns without collecting and
  cannot reliably clear World 1-1, and the owner deferred it deliberately. Do not
  restart SMB3 training work unless asked.
- **TetrisTime afterstate RL is ACTIVE** — a learned value network is being
  trained to play Tetris well. This is the current focus. Its architecture,
  what has been verified, and the open blocker (multi-state training destabilises
  the value net) are written up in `AFTERSTATE_RL_HANDOFF.md` — read that before
  touching `rl/afterstate.py`, `rl/simulators/`, or the `TetrisTime` block of
  `games.json`. Standing rules for it: keep it a learned AI/RL agent (not a fixed
  heuristic), and keep everything game-specific in `games.json`.

## The one command

Paid single-narrator studio exports and the three-local-model narration option
are documented in `ELEVENLABS_SETUP.md` and `STUDIO_USER_GUIDE.md`. They use
`studio.py`; no additional entry-point script is required. ElevenLabs requires
an environment API key and explicit `--elevenlabs-allow-paid`. With
`--overlay-videos`, its narrated exports caption the spoken text and preserve
the two clean exports. Tests use mocked service responses; live paid synthesis
has not been verified. The automatic ensemble consumes replay integration data
and events alongside automatically sampled local visual observations.

```bash
python studio.py --game SuperMarioBros3-Nes-v0
```

Play until the window closes. Everything after is automatic and lands in one
self-contained folder under `studio_out/`. The run prints TWO paths and
nothing else -- the folder, and `UPLOAD_BRIEF.md` inside it -- because
everything it used to dump on the terminal is in the folder:

| File | What |
|---|---|
| `*_16x9_clean.mp4` | 1920×1080, no text — YouTube |
| `*_9x16_clean.mp4` | 1080×1920, no text — TikTok / Reels / Shorts |
| `*_16x9.mp4` `*_9x16.mp4` | only with `--overlay-videos` (cannot be combined with `--no-captions`) — the same two with title, watermark and captions burnt in |
| `*_narrated.mp4` | only with `--voice` — commentary over the overlay videos, or over the clean ones without `--overlay-videos` |
| `*_source.mp4` | the raw capture everything is rendered from |
| `*.bk2` | the replay — the folder is self-contained because of this |
| `overlays.json` | every word and style rule, editable, re-renderable |
| `narration.wav` | only with `--voice` — the spoken track on its own |
| `UPLOAD_BRIEF.md` | paste into Claude and it walks the upload -- the copy, the rules, and Windows-side paths for the files to attach |
| `paste.txt` | the same copy as three upload forms, to retype by hand |
| `metadata.json` `captions.txt` `narration.txt` `events.csv` | captions are written unless `--no-captions`, with or without `--overlay-videos` |

Retry the writing without replaying — it renders **into the same folder**:

```bash
python studio.py --game <id> --from-mp4 ./studio_out/<folder>/<slug>_source.mp4
```

Rebuild just the brief for a folder from an earlier run:

```bash
python studio.py --brief ./studio_out/<folder>
```

Re-render after editing wording or style, in seconds, no emulator:

```bash
python restyle.py ./studio_out/<folder> --list
python restyle.py ./studio_out/<folder>
```

## Where things live

- `studio.py` — orchestrates: play → scan events → write → render → speak
- `play_engine.py` — unified pygame interactive gameplay engine (P1/P2 human, AI model, pads, cold boot)
- `render_bk2.py` — unified emulator replay renderer to MP4 with reward shape correction
- `writer.py` — every prompt and the two non-API writer backends: ChatGPT
  through the authenticated Codex CLI, and local Ollama. `auto` tries them in
  that order; no separately billed writer API exists.
- `overlays.py` — all rendering; both studio and restyle go through `render_spec`
- `tts.py` — local Chatterbox/Chatterbox Turbo speech and voice cloning, and the ducking mux
- `restyle.py` — re-render from an edited `overlays.json`
- `games.json` — verified RAM addresses per game, with the evidence for each
- `train.py` — the GENERIC trainer: one CLI for any game, with everything
  game-shaped (button map, save state, episode end, reward terms) read from
  `games.json`. Two algorithms, chosen by the game's `training.algorithm`: `ppo`
  (stable-baselines3) and `afterstate` (see below). `--describe` prints a game's
  whole setup; `--no-data-json` ignores retro's integration file; `--unittest`
  saves visual before/decision/contact/result screenshots of afterstate
  placements (see `AFTERSTATE_RL_HANDOFF.md`).
- `rl/` — what train.py is built on: `vars.py` reads any variable encoding out
  of `games.json`, `env.py` turns a game's declared reward TERMS into a Gym env
  (and builds the grid observation used by the afterstate trainer),
  `features.py` holds the per-game hooks for values that must be computed
  (Tetris's holes/bumpiness) rather than simply read. The **afterstate** trainer
  lives in `rl/afterstate.py` (value net, agent, TD loop, `--unittest`) and
  `rl/simulators/grid_placement.py` (the generic drop simulator + the reward,
  driven entirely by the game's `afterstate` block in `games.json`);
  `rl/macro.py` turns a chosen (rotation, column) into the button taps that
  execute the placement. **`AFTERSTATE_RL_HANDOFF.md` is the orientation doc for
  all of this**, including the current open blocker.
- `train_smb3_legacy.py` — the original SMB3-only trainer, kept verbatim. Its
  tuned wrappers (auto-advance, stuck/backtrack, sprite observations) are not
  all expressible as declarative terms yet, and other modules still import
  `ACTION_TABLE` from it
- `tools/` — RAM discovery and inspection utilities (`find_game_vars.py`, `audit_ram.py`, etc.),
  `tools/probe_pad.py` (the unified gamepad diagnostic: OS/WSL `/dev/input` permission audit,
  SDL enumeration, then a live button/axis/auto-fire probe), and `tools/import_fixer.py`
  (matches ROMs in `ROMs/` against stable-retro's hash databases, headered or not, and imports them)
- `tools/progression/` — the showcase tool, separate from the studio pipeline
  and from training: it plays checkpoints headless and composes them into one
  1080p grid, N checkpoints across by M start states down, each panel frozen on
  its end with GAME OVER or CAP REACHED. It is GAME-AGNOSTIC — `runners.py`
  dispatches on the game's `algorithm` (afterstate placements, or PPO button
  streams), the numbers burnt on a panel are the game's own `report_stats`, and
  the crop comes from the real frame size plus `observation.grid` if the game
  declares one. `video.py --help` has a Tetris and a Mario invocation.
  `--labels` names the columns, `--no-stats` takes the burnt-in counters off,
  `--cols` reflows the panels into any shape, `--chart` closes on a stats card
  built from those same games (`chart.py`), and `--voice` writes and speaks a
  narration about the game and the training rather than the gameplay
  (`narrate.py`) -- off by default, like the studio pipeline's. CosyVoice 3 is
  the default progression narrator and runs in a separate Python 3.10
  environment; install it once with `bash tools/install_cosyvoice.sh`.
  `short.py`
  turns a completed run into a 9:16 elimination film: every game remains in a
  bottom roster, the next true game-over is spotlighted, finished games dim,
  and the final survivor receives an honest crown card. Capped games are
  censored survivors rather than deaths; truncated panels are refused.
  `video.py --short` builds that vertical film automatically after the long
  film and writes `short_9x16.mp4` into the same run folder; use
  `--short-seconds` to set its total length.
  For the simpler cached-footage package, use `story.py --run <completed-run>
  --out-dir <new-folder>`: two fixed same-start boards, a two-host long film,
  narrated short, seven-second result card only in the long film, moving outro,
  and upload copy. See `PROGRESSION_STORY.md` for the full command and retry path.
  CosyVoice turns now undergo local transcript checks with bounded retries;
  this catches wrong words but does not certify natural delivery.
  The owner rejected that two-game long film and the local voices. The current
  approved silent showcase uses `story.py --edit-plan
  tools/progression/examples/tetris_v54_showcase.json`: two strongest same-start
  games in the short, all five best recorded games in the long, cumulative
  counters beyond HUD rollover, and explicitly chosen source windows. See the
  first section of `PROGRESSION_STORY.md`. Do not silently return to first-state
  sampling or label competitors "less practice / more practice".
  ElevenLabs is now an explicit optional voice backend: `--voice-model elevenlabs`
  with two Voice IDs (not WAVs), and `--voice` for the edit-plan mode. It uses
  joint dialogue generation, cached timestamp responses, and a free-account guard.
  Never put ELEVENLABS_API_KEY in tracked files or upload reference voices without
  permission. Free-generated audio is audition/noncommercial only. Setup and
  the audition command are in PROGRESSION_STORY.md. Do not claim live verification
  until an authenticated audition actually succeeds.

## Facts that cost real effort to establish

Re-deriving these wastes a session. Breaking them reintroduces bugs the owner
already reported.

**Captions are anchored by event INDEX, never by model timestamps.** The
prompt numbers the timeline `[0] [1] [2]`; the model returns
`{"event": 3, "text": "..."}` and `event_time()` computes the second. Asking a
model when something happened produced captions on the wrong moments — it only
has the numbers in the prompt and it approximates.

**There is no caption lead, and there must not be one.** Every value the event
scan reads changes on the frame the thing happens, `lives` included — it
decrements as Mario dies, not at the end of the death animation. A previous
version subtracted 0.5–3s per event kind on the opposite theory; it put every
caption about a second early and the owner reported it. `caption_offset` in
`studio.json` is the only timing knob and is 0.

**One RAM value, two different events — three cases, all fixed, all easy to
reintroduce:**

- The power byte `0x00ED` is cleared on a hit, on death, AND on level exit.
  `filter_power_noise` discards drops near a death or a clear, and near the end
  of the tape. The clear is now logged at the card grab, and the power byte is
  not wiped until the course finishes unloading ~6s later, so the clear's
  window there is wider (`CLEAR_OUTRO_WINDOW`) than a death's.
- **A course clear is READ from `0x00C4`, not inferred from position.** The
  byte is 0 all level and 255 for the ~5.5s a clear sequence runs. It was
  verified on FOUR recordings: it rose at the exact frame Mario touches the
  end-of-course card, 1.6-2.0s BEFORE the COURSE CLEAR banner is drawn — the
  earliest honest moment. `games.json` records the frame numbers. Inferring a
  clear from a position collapse was measurably WRONG: on those same
  recordings it called a pipe entry a clear and logged nothing for three
  genuine clears. `split_collapses` now uses the flag; the SMB3 ROM's victory
  routine at CPU `$8FE3` is what sets bytes like this.
- The old position heuristic is the FALLBACK only, for a game with no
  `course_clear` address. A collapse means a level ending or a pipe, and the
  level TIMER separates them: it only counts down during play and resets UP
  when a new level starts. `classify_collapses` does this, and it is guesswork
  — see above for how wrong it was on SMB3.
- A power drop to tier 0 is not the same as raccoon → big. `shrink` vs
  `powerdown`.

**All on-screen text -- captions, title, watermark -- is black on an OPAQUE white plate, not a drop shadow or outline.** A white shadow
was tried and failed on this exact game: World 1-1's sky is near-white, the
shadow vanished into it, and black glyphs were left with nothing separating
them from the background. The plate (`box` on, `box_color` white, `borderw` 0)
is legible over any frame. The title and watermark were left on outline + faint shadow when captions moved to the plate; a rendered 16:9 frame showed the title merging into the game's SCORE row. The plate is fully opaque (`white`, not `white@0.88`): at 0.88 the score still ghosted through. Change it in `overlays.py` `DEFAULT_STYLE`.

**The closing ASK lands on the moment the course is cleared**, held ~2.5s
longer than a joke (`CLOSING_BONUS`), and is written to be plain and literally
a question — not a pun. It used to appear five seconds before the tape ended,
which put it in the score tally or on the world map, seconds after anything
worth watching had stopped. `writer.closing_time` places it; a run with no
clear falls back to `duration - CLOSING_ROOM`.

**Text is sized off the SHORT edge of the frame**, not the width — for 9:16 the
short edge is the width, for 16:9 it is the height. Sizing off width made one
setting render 1.8× larger in landscape than in vertical.

**Text placement is aspect-aware.** In 9:16 the blurred bands leave room
outside the picture; in 16:9 the picture fills the height and captions must
overlay, above the console status bar (`HUD_TOP`), never through it.

**Press Start 2P is fixed-cell**, about one em per character, so caption LENGTH
decides rendered size far more than `size_div` does. Keep caption lines near 40
characters. `layout_text` wraps to two lines and verifies every word survived —
an earlier version silently dropped the end of a line that nearly fit.

**`fontfile=` paths must be escaped** for `\ : , [ ] ; '` — Ubuntu ships
variable fonts as, literally, `Ubuntu[wdth,wght].ttf`, and `[` `]` `,` are
filtergraph structure.

**The TTS speaker must stay FIXED.** CosyVoice 3 is the progression default and
uses one clean authorized reference WAV per host. Original Chatterbox can use
its built-in voice; Chatterbox Turbo also needs a reference. Use the same
authorized reference throughout a run; changing it between arbitrary lines
makes the narrator sound like a different person. Podcast mode uses two
references, one fixed WAV per host. An optional same-name `.txt` beside a
CosyVoice WAV supplies its exact transcript for higher-fidelity zero-shot
cloning; without it CosyVoice uses instruction-conditioned podcast delivery.

**The spoken commentary is OFF by default.** It is the least finished part of the pipeline and the owner has parked it; `--voice` turns it on. Without it no script is even requested, which saves one of the three model calls a run makes. Everything below still applies when it is on.

**The spoken track is one continuous monologue WITH the lines that name a
moment held back to it.** Both extremes failed: pinning every line to an event
sounded like captions read aloud, and pure end-to-end speech drifted out of
sync with the footage. Script entries carry an optional `event` index; anchored
lines wait for their moment while the trivia between them flows continuously.
`tts.space_clips` reports how much silence it had to insert waiting, which is
the signal that the script needs more said between the anchors.

**Ollama runs WITH reasoning on.** `think` was set false to stop Qwen3 putting
its chain of thought in front of the JSON, before `_strip_thinking` existed —
which meant a thinking model was being judged with thinking disabled. The
answer is read from `response`, falling back to `thinking` when the first is
empty.

**Speech is measured, never estimated, and never allowed to outlast the
footage.** Synthesised speech is reliably slower than words-per-minute
arithmetic, so a line that cannot finish before the video ends is dropped.
Room is reserved for the closing ask so it always lands.

**Duck the game audio with a plain gain, not a compressor.** A
`sidechaincompress` keyed off the narration never opened and the music stayed
at full volume. A fixed `volume=0.25` is measurable after the fact — verified
at −12.1 dB against an expected −12.0.

**Never hard-slice text to a character limit.** `text[:40]` put "Which level
should he try to actually fi" on screen. `trim_words` cuts at a space, and the
cap is generous because the renderer already wraps and shrinks to fit.

**Sanitise anything a model returns before it is spoken or drawn.** Backends
without constrained decoding hand back field names alongside values, and the
voice read "tone amused" out loud. `clean_spoken` strips it.

**A USB gamepad needs `--gamepad`, and needs to be attached to WSL first.**
`stable_retro.examples.interactive` — what `--players 1` uses by default —
is KEYBOARD ONLY, so a pad is silently ignored. `--gamepad` routes single
player through the pygame window instead, which reads both. Separately, WSL2
cannot see a USB device at all until `usbipd-win` attaches it from Windows.

## The writer backends

There are exactly two, and neither uses a separately billed API:

| Backend | Uses | Constrained JSON |
|---|---|---|
| `chatgpt` (default) | the existing ChatGPT subscription through `codex exec` | yes — Codex `--output-schema` |
| `ollama` | a local model; no account and no usage bill | yes — Ollama `format` |
| `auto` | ChatGPT first, then Ollama | per the tier it lands on |

A named backend is pinned and never falls through. `auto` is the only setting
that may switch, and its complete cascade is `chatgpt,ollama`.

Install and authenticate the Codex CLI **inside WSL** once:

```bash
curl -fsSL https://chatgpt.com/codex/install.sh | sh
codex login --device-auth
codex login status            # must say: Logged in using ChatGPT
```

The ChatGPT writer runs from an empty temporary directory, with an ephemeral
session and a read-only sandbox. It cannot inspect or modify the repository.
`tools/doctor.py` verifies both the installation and login before a recording.

## Tuning, in order of how often it is wanted

| Want | Change |
|---|---|
| Tone of everything | `VOICE` in `writer.py` — one system prompt, all three artifacts |
| Caption style specifically | the worked examples in `captions()` — models copy samples harder than they follow adjectives |
| Colour, size, position | `style` in `studio.json`, or per-caption in a staged `overlays.json` |
| The progression voice's identity | `--voice-name host1.wav,host2.wav` — clean authorized WAVs; CosyVoice 3 is the default |
| The studio voice's identity | `voice_reference` in `studio.json` — a clean authorized WAV, or empty for Chatterbox's built-in voice |
| The voice's emotion | `voice_exaggeration` in `studio.json` — 0.5 is the natural starting point |
| Local writer quality/speed | `writer_model` (Ollama model) |
| One video's wording | edit `overlays.json`, run `restyle.py` |

## House rules

- **Verify against the artefact, not the code.** Nearly every bug here was
  found by rendering a frame and looking, or by measuring audio levels — not by
  reading. Render and check.
- **Never invent a RAM address or a timing constant.** `games.json` records the
  evidence for every address, and `KNOWN_BAD_ADDRESSES` in `train_smb3_legacy.py` records
  the ones that were tried and disproven. Several bugs came from numbers that
  were guessed and then asserted as fact.
- **A model failure must never cost a recording.** Availability of the writer,
  the fonts and the TTS is checked BEFORE a frame is played; the event scan and
  the speech are non-fatal and run after rendering.
- Model output is untrusted: cap caption length, drop out-of-range event
  indices, re-sort.

## Known open

- **TetrisTime afterstate RL — multi-state training destabilises the value net.**
  Training from a single empty state (`level0_2p`) is stable and reaches ~43
  placements / ~8 lines by 80k. Training from the owner's full set of ~32 start
  states (empty + deep mid-game `rs_*` wells) makes the value net diverge (loss
  climbs, the trained policy drops below near-random). Lowering the learning rate
  and curating to shallow states both help only partially. This is the active
  blocker; full write-up, evidence, and what's been ruled out are in
  `AFTERSTATE_RL_HANDOFF.md`.
- SMB3 PPO training: the agent under-collects and cannot reliably clear World 1-1.
  Reward weights, sprite observation and a ? block detector are all in; the
  binding constraint is that PPO cannot reinforce behaviour its own rollouts
  never contain. Behaviour cloning from collection demos plus the current
  weights is the untried combination.
- SMB3 is alternating two-player, so `--players 2` records the AI doing
  nothing. Co-op and versus formats need a genuinely simultaneous game.
- `ACTION_TABLE` has no `RIGHT+B+A`, so the agent cannot make a running jump,
  and consecutive jump actions merge into one held press (no release frame).
- Uploading is manual by design: only TikTok supports post-privately-then-
  review with an unaudited client. See `studio.py --print-upload-plan`.

Interactive play must never reset the emulator on integration terminated/truncated
signals. The game's own continue/game-over screens remain playable and recording
stays continuous. Studio rejects ambiguous multiple new replay segments rather
than exporting only the last. For --from-mp4, a same-stem replay takes precedence;
multiple unmatched siblings must not supply guessed event evidence.

## Automatic session resume

Studio saves the emulator position on normal window close or Ctrl+C, before
video processing. Saves live in `studio_out/save_states/<game>/<players>p/`,
ordered by UTC timestamp in their filenames, with a copy named
`session_end.state` beside the recording. The next play resumes the newest
save for that game and player count. No save means power-on. `--fresh` starts
from power-on without deleting old saves; `--boot-screen` is a compatibility
alias. An explicit `--state NAME` overrides automatic resume and cannot be
combined with either fresh-start flag. Abrupt process termination or power
loss cannot save. Use --fresh only for the first chapter, then omit it to
continue the next chapter in a new recording.
