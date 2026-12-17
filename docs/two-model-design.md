# Two models for Kumbha: a planner and a fast decider

A design sketch, not built yet. The idea comes from
[Freefall](https://github.com/walidboulanouar/freefall) (MIT), an open-source voice and screen agent.
This note says what Freefall does, what Kumbha already has, and how Kumbha could adopt the idea in four steps.

## What Freefall does

Freefall splits the work between two models.

- **The planner** (a big model) writes the plan as plain text, **one command per line**:
  `open "Safari"`, `click 412 88`, `type "hello"`, `done "Opened it"`.
  The brain runs each line **as soon as that line is complete**, while the model is still writing the next
  one (`brain/loop.py`). A guard makes sure a line that arrives twice runs once (`brain/stream_guard.py`).
- **The decider** (a small, fast model) answers only short, typed questions (`decide/base.py`). There are
  five, each with a fixed wording:

  | Question | Kind | Used for |
  |---|---|---|
  | `addressed_to_agent` | yes/no probability | Is this bit of speech meant for the assistant, or background talk? |
  | `target` | pick one option | "Click **that**": which element on screen? |
  | `step_done` | yes/no probability | Did the last action have the expected effect? |
  | `risk` | score 0–4 | Is this action irreversible: sending, deleting, paying, entering a password? |
  | `needs_replan` | yes/no probability | Did the screen change so the plan is now wrong? |

  Each question has a time limit (8 s at most, much less in practice). If the decider is slow or fails, an
  offline rule set answers instead (`decide/local.py`, mostly word lists). If the decider answers with
  nonsense, the safety check **asks the user** instead of guessing ("fails closed").
- **An instant grammar** (`instant.py`) handles phrases like "scroll down" or "new tab" with no model at all.
- **A safety gate** (`safety/gate.py`) checks every line in this order:
  1. hard deny rules,
  2. always-confirm rules,
  3. the decider's risk score,
  4. a floor: a target whose own name is a risky word always asks.

  A low score never overrides 1, 2 or 4. The gate starts judging a line while the line before it is still
  running.

## What Kumbha already has

Kumbha does most of this already, in a different shape:

| Freefall | Kumbha today |
|---|---|
| Instant grammar | `brains.route()` regexes: volume, brightness, calls, power, weather, news, dates, maths |
| Offline rule decider | `route()`, `_DISTRESS`, `_POWER`, `CLAIMS_DONE`, `PROMISES` |
| `addressed_to_agent` | `Speaker.is_echo`, `HALLUCINATIONS` in `assistant.transcribe`, `normalize_wake`, `parse_switch` |
| Planner | `OllamaBrain` (qwen3:4b-instruct): JSON tool calls, up to 5 rounds |
| Safety gate | `Tools.guarded()`: the typed password for shutdown, restart and sign-out |
| `step_done` | `CLAIMS_DONE` + `NO_ACTION_NOTE`: catches "done" when no tool ran, but not a tool that ran and failed |

Kumbha's tools are API-level (`open_app`, `set_volume`, `window`), not pixel clicks, so `target` and
`needs_replan` matter much less. The other three fit Kumbha's real problems well.

## The design

```
 mic -> Whisper -> text --+--> decider: for_kumbha? intent? ----+
                          |                                     |
                          +--> instant grammar (no model) ------+--> gate --> tools
                          |                                     |     ^
                          +--> planner (qwen3:4b), one line ----+     |
                               at a time, streamed                    |
                                                  decider: risk? -----+
                                     tools --> decider: step_done? --> spoken reply
```

### 1. A `Decider` with Kumbha's own questions

A new `src/kumbha/decide.py` with Freefall's contract: `decide(questions, text, state) -> answers`, each
answer a probability, a choice or a score. The questions:

- **`for_kumbha`** (yes/no): is this transcript meant for Kumbha? Fed the last thing Kumbha said, it can
  replace a lot of the echo and noise lists. This matters most in Ravana's conversation mode, which listens
  without a wake word.
- **`intent`** (one of: command, question, chat, follow-up, stop, switch): what kind of request is this? It
  replaces the fuzzy parts of `route()` and `parse_switch`.
- **`risk`** (score 0–4) for each tool call. Today only `power` is guarded. With a risk score, `phone_call`,
  closing a window with unsaved work, and every future file or terminal tool get checked too. Anything that
  deletes or removes stays behind the password, as planned.
- **`step_done`** (yes/no) after an action. Without screenshots it judges from the tool result plus a
  quick look at the windows (`tools.find_window`): "open Spotify" ran, but is a Spotify window there? That
  stops Kumbha saying "Done" when the app never opened.

Three backends, picked by `KUMBHA_DECIDER` in `.env`:

| Backend | What it is | Speed |
|---|---|---|
| `rules` | today's regexes wrapped as answers. The default and the fallback | instant |
| `ollama-small` | a tiny model on the same Ollama server (for example `qwen3:0.6b`), answering in JSON with Ollama's `format` schema | to be measured |
| `gemini-lite` | optional, for when Ollama isn't installed | network |

The rules from Freefall carry over:
- Each question gets a short time limit, and `rules` answers when it runs out.
- A malformed answer to `risk` asks the person instead of guessing.
- A risky word always asks, whatever the score.

### 2. The planner writes one action per line

Instead of JSON tool calls in one reply, qwen3:4b writes simple lines:

```
open "Spotify"
volume 30
say "Spotify's open and the volume is at thirty."
done
```

With Ollama's `stream: true`, each line runs as soon as it's complete. That helps in two ways:
- The first action starts before the model finishes writing.
- A small model writes plain lines more reliably than nested tool JSON.

On the second point: the benchmark found qwen3:4b making ~10 tool calls for "take a screenshot", which
Kumbha now fixes in code.

Kumbha's existing limits stay the same, now counted per line: at most 5 actions in the first answer, 2 new
ones per later round, and a repeated line ends the list. A port of `StreamGuard` handles text that arrives
twice.

### 3. A bigger instant grammar

Grow `route()` into Freefall-style instant commands that run with no model:
- "volume 30", "louder", "mute"
- "next song", "pause"
- "lock the PC"
- "open Notepad"
- "minimise this"
- "again"

These go through the same gate, so the safety rules apply. On a cold start (~44 s for the first Ollama load)
they work at once.

### 4. The gate

One `gate(line) -> allow | confirm | deny`, run on every line, whether it comes from the planner or the
instant grammar:

1. Hard deny: anything not in the tool list, and arguments that fail validation.
2. Always ask: `power` (typed password); future delete, remove and uninstall tools (password).
3. The decider's `risk` score: at 3 or above Kumbha asks out loud ("Call Amma now?") and `for_kumbha`
   plus `intent` read the spoken yes or no.
4. Floor: risky words in the arguments ("delete", "format", "send") ask even on a low score.

The password stays typed in the card, never spoken, never sent to a model. The gate starts judging line two
while line one runs, as Freefall's does.

## The GPU budget (RTX 5060 Laptop, 8 GB)

| Piece | Approx. VRAM |
|---|---|
| qwen3:4b-instruct (planner) | 3.9 GB (measured) |
| qwen3:0.6b (decider) | ~0.8 GB (to check) |
| faster-whisper medium.en | ~1.5–2 GB (to check) |
| Total | ~6.5 GB |

It should fit. Ollama needs `OLLAMA_MAX_LOADED_MODELS=2` so both models stay loaded.

## How to build it, step by step

Each step is tested with the existing benchmarks before the next one starts: `bench_real.py` (27 real
commands) and `switch_asr.py` (66 spoken switches).

1. **Decider with the `rules` backend.** Wrap today's regexes; nothing changes in behaviour. Add `risk` to the
   gate for `phone_call` and `window close`. Add `step_done` with the window check for `open_app`.
2. **`ollama-small` backend.** Pull `qwen3:0.6b`, ask `for_kumbha` and `intent` as JSON, and measure. Keep
   it only where it beats `rules` on the benchmarks. Speed to measure: under ~150 ms warm would be good.
3. **Line-streamed planner.** The line format, `StreamGuard`, running each line as it arrives. Compare the
   time to the first action against today's tool calls.
4. **Later: screen awareness.** Screenshots plus Windows UI Automation (the accessibility tree) would give
   Kumbha `target` ("close **that** one") and a visual `step_done`. That needs a vision model and is a
   bigger step.

## What not to copy

- Pixel clicking and the full screen stream: Kumbha's API tools are safer and faster for what it does today.
- Freefall's cloud deciders: Kumbha stays local-first.

## Credits

Freefall is MIT-licensed. If code is ported, not just the ideas, keep its copyright notice with the ported
parts and add it to the README's credits.
