# LlamaServer performance baseline

**Why this file exists.** Performance statements about this server must be
*measured on device*, not inferred by reading the code. On 2026-10-18 an
in-session coding agent read `LlamaInference.swift` and reported several
architecture limits that the device's own logs directly contradict (see
[Claims the logs disprove](#claims-the-logs-disprove)). Numbers below are from
that device's logs, with the reproducing query for each.

Anything not measured here is labelled **open question**. Add rows as they are
measured; do not replace a measurement with a theory.

## Latest results: Qwen4-35B-A3B on device (2026-12-23)

Model `Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf`, `scripts/bench.py`
(prompts 210 / 7,567 / 15,960 / 31,960 tokens, 128 generated, `temperature: 0`),
q4_0 KV, batch 1,024, prefetch ON, YaRN off, snapshots on disk, one rep, one
client. Full per-case data, phase timings and caveats are in
[Qwen4-35B-A3B 2026-12-23: all four configurations, full data](#qwen4-35b-a3b-2026-12-23-all-four-configurations-full-data)
and [the 262k re-run](#qwen4-35b-a3b-mtp-on-at-262144-context-re-run-on-7619c36-2026-12-23).

| run | MTP | full expert bank | bank | context | kv slack | build | outcome |
|---|---|---|---|---|---|---|---|
| A | OFF | **OFF** | 2,160 MB | 132k | 1,937 MB | `d4e2788` | 4/4 |
| B | OFF | **ON** | 4,051 MB | 132k | 46 MB | `d4e2788` | 4/4 |
| C | ON | OFF | 1,958 MB | 262k | 26 MB | `d4e2788` | **crashed in case 3** (acceptance 0–19%) |
| D | ON | OFF | 2,160 MB | 132k | 608 MB | `7619c36` | 4/4 |
| E | ON | OFF | 1,958 MB | 262k | 26 MB | `7619c36` | 4/4 |

Generation (t/s) and prefill (t/s):

| prompt | gen A | gen B | gen C | gen D | gen E | prefill A | prefill B | prefill C | prefill D | prefill E |
|---|---|---|---|---|---|---|---|---|---|---|
| 210 | 8.24 | 7.88 | 4.96 | 9.40 | 8.87 | 39.7 | 33.2 | 36.0 | 38.8 | 39.0 |
| 7,567 | 7.05 | 8.41 | 5.12 | 9.41 | 8.97 | 134.4 | 124.1 | 121.6 | 127.1 | 123.9 |
| 15,960 | 7.99 | 8.06 | — | 8.83 | 8.93 | 130.3 | 117.3 | — | 122.8 | 115.9 |
| 31,960 | 6.95 | 8.15 | — | 9.33 | 8.66 | 129.5 | 126.0 | — | 122.4 | 112.9 |
| **mean gen** | 7.56 | 8.12 | — | **9.24** | 8.86 | | | | | |
| gen vs A | | +7% | | **+22%** | +17% | | | | | |

MTP acceptance (D / E): hit rate 63–81% / 65–78%, accepted depth 1.08–1.42 /
1.05–1.23 of a possible 2, 2.1–2.4 tokens per round.

**Conclusions** (single samples; gaps under ~5% are inside the ~30% thermal
swing recorded for this device):

1. **MTP ON is the best generation setting**: +22% mean at 132k (D) and +17% at
   262k (E) over the plain baseline, for 5–13% lower prefill.
2. **Full bank ON (B)** gives +7% generation for −9% prefill and leaves only
   46 MB kv slack; MTP ON gives more generation without that memory cost.
3. **262k context costs ~4% generation and 3–8% prefill** versus 132k with MTP
   on (E vs D), growing with prompt length; still usable.
4. **Run C's crash and near-zero draft acceptance are not root-caused**: the
   identical 262k config on `7619c36` (E) ran clean. The `n_embd_out` change in
   `7619c36` is a no-op for this model, so the crash is either fixed by another
   change in that build or intermittent; watch for a recurrence (`ENGINE.md`).
5. **Not measured**: full bank together with MTP, repeats (`--repeats 3`), MTP
   OFF on `7619c36`.

## Rig

Baseline rig for the tables below unless a section says otherwise (2026-10-18):

| | |
|---|---|
| Device | A19 Pro GPU (`ggml_metal_init: picking default device: Apple A19 Pro GPU`) |
| Build | `llamaserver-470957a` (every response carries `system_fingerprint`) |
| Model | `Qwopus3.5-4B-Coder-MTP-Q4_K_M.gguf` (4B, Q4_K_M) |
| Model source | [Jackrong/Qwopus3.5-4B-Coder-MTP-GGUF](https://huggingface.co/Jackrong/Qwopus3.5-4B-Coder-MTP-GGUF), base [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) — see [`STACK.md`](STACK.md) |
| Context | 131,072 tokens (hybrid SSM+attention, `can_shift=false`) |
| KV cache | q8_0, **17,408 B/token**, 8 of 32 layers, head_dim K=256 V=256 |
| Long context | YaRN x4.0 (`orig 32768`) |
| MTP | enabled, two-context speculative, output slots 2, `maxDraft` 1 |
| Load | 13.05 s (`backend init 9.60 + model load 2.34 + context 0.92 + mtp 0.19`) |

Traffic: pi (17 tools), 2026-10-18 12:22–12:57, single client, prompt growing
23.7k → 48.5k tokens across 15 turns.

## How to measure

Repeatable sweep (reads the loaded model's own load block, including whether MTP
is enabled, unsupported, or off, and parses the matching stats line):

```bash
python3 scripts/bench.py --contexts 200,8000,16000,32000
```

See [`BENCH.md`](BENCH.md) for the options, the MTP classification, and the
measurement rules. Raw logs, when a specific turn needs reading:

```bash
curl 'http://<device>:8443/logs?name=inference&tail=6000&backups=1'   # engine internals
curl 'http://<device>:8443/logs?name=server&tail=4000&backups=1'      # request lifecycle
```

Then read, per turn:

- `generated N tokens (prefill=…, gen=…, …t/min, finish=…, cache now N)` — throughput.
- `KV snapshot restored (R tokens, prompt P); decoding P-R new` — how much was reused.
- `MTP stats: … ; draft Xms/rd + verify Yms/rd + … = wall Zms/rd` — where the round time went.

Rules for a usable number:

1. **One client at a time.** The inference queue is serial; concurrent requests contaminate the measurement.
2. **Compare like with like.** Generation speed depends on context length (below), so quote the context size with every t/s figure.
3. **Thermals matter more than you think.** Back-to-back turns at ~47k context measured `verify-gpu 148.81 ms/rd`; the same 48k context after a 28-minute idle measured `103.49 ms/rd` — a 30% swing with no code change.
4. **A/B must be paired.** For configuration comparisons (MTP on/off, KV quant), run the *same* prompt shapes in both configs, alternating, and state the order. Two unpaired runs prove nothing.
5. **The `prefill=` rate is over the decoded tokens**, not the prompt length (fixed 2026-10-18 — it used to divide the full prompt by the delta time and printed `15431.54t/s` for a 113-token decode). Read the `(X of Y, Z reused)` part before quoting it.

## Measured baseline

### Prompt phase ("prefill")

Decode of new prompt tokens; `prefill=` seconds enclose the prompt decode (and
the snapshot **save**, see below), not the snapshot restore.

| case | prompt | decoded | seconds | t/s |
|---|---|---|---|---|
| cold conversation, no usable snapshot | 23,699 | 23,699 | 78.48 | **302** |
| short prompt | 464 | 464 | 1.34 | 347 |
| short prompt | 56 | 56 | 0.33 | 171 |
| reuse, large turn | 26,049 | 2,357 | 11.32 | 208 |
| reuse, large turn | 35,074 | 3,307 | 20.70 | 160 |
| reuse, small turn | 47,557 | 532 | 4.42 | 120 |

Roughly **170–350 t/s** for genuinely new tokens, i.e. a cold 24k-token agent
prompt costs ~80 s. That is the single most expensive thing the server does.

The rate also falls with context: 344 t/s for 8,577 decoded tokens at an 8.9k
context → 271 at 17.7k → 205 at 26.6k → 184 at 35.4k (the A/B runs below, which
also show MTP-on paying roughly 9% more here than MTP-off).

#### Snapshot restore after the whole-prompt boundary fix

Measured 2026-11-15 on build `llamaserver-28222b3`: 9B `Qwopus3.5-9B-Coder-MTP`,
q4_0 KV, MTP on, context 48,640, raw `/v1/completions` prompt (no assistant
primer), `max_tokens=1`, greedy.

| case | prompt | decoded | prefill | end-to-end wall |
|---|---|---|---|---|
| cold, no usable snapshot | 14,184 | 14,184 | 62.78 s (226 t/s) | 62.92 s |
| identical prompt repeated | 14,184 | 1 | **0.21 s** | 0.42 s |
| same prompt + 10 tokens | 14,194 | 11 | **0.50 s** | 0.72 s |

Log: `KV snapshot restored (14183 tokens, prompt 14184); decoding 1 new` and
`… prompt 14194); decoding 11 new`, with zero `KV snapshot unusable … full
decode` lines. Before the fix both non-cold cases matched the whole-prompt blob
one token short and fell into `full decode`: 65.25 s for 15,653 tokens in the
2026-11-14 log (`lcp 15627/15628` and `lcp 15653/15653`). The saved blob was
183,799,420 bytes either way.

### Generation

MTP on, `gen=` measures from the first sampled token (after the prompt GPU sync).

| context | tokens | seconds | t/s |
|---|---|---|---|
| 23.7k | 69 | 4.06 | 17.0 |
| 35.1k | 70 | 4.75 | 14.7 |
| 47.0k | 499 | 50.78 | 9.8 |
| 48.3k (cool) | 41 | 3.35 | 12.2 |
| 48.5k (cool) | 204 | 16.06 | 12.7 |

Roughly **10–17 t/s**, falling with context. Long generations dominate the
wall clock of an agent turn (the 499-token turn took 51 s to generate).

### The real cost: the verify pass, and it scales with context

`MTP stats` per round (one draft decode + one 2-token verify decode):

| approx. context | draft-gpu | **verify-gpu** | sample | emit | host | **wall/round** | emitted/round |
|---|---|---|---|---|---|---|---|
| 0.4k | 9.75 | 51.49 | 0.79 | 0.06 | 0.11 | 64.45 | 2.00 |
| 26k | 13.80 | 96.29 | 1.48 | 0.11 | 0.06 | 113.59 | 1.97 |
| 32k | 15.61 | 113.68 | 1.51 | 0.11 | 0.03 | 132.83 | 2.00 |
| 44k | 11.51 | 141.21 | 1.43 | 0.15 | 0.11 | 156.50 | 1.89 |
| 47k | 11.25 | 148.81 | 1.23 | 0.29 | 0.30 | 163.98 | 1.61 |
| 48k (cool) | 11.88 | 103.49 | 1.01 | 0.22 | 0.31 | 118.88 | 1.51 |

(all figures ms/round)

- **`verify-gpu` is 80–90% of every round** and grows with context
  (51 → 149 ms/round as context grew 0.4k → 47k). At 48k the verify pass
  attends over a KV of 48,450 × 17,408 B ≈ **843 MB**, plus ~2.5 GB of weights
  per pass. Reducing context or KV bytes is the only lever on this number.
- Host/CPU work is **negligible**: `draft + verify + sample` CPU is ~3 ms/round,
  `host` ~0.3 ms/round. Micro-optimising the Swift decode loop cannot help.
- Depth 1 emits 1.5–2.0 tokens/round; acceptance (`hits`) tracked 36–100% and
  fell as context grew.

### MTP depth 1: paired on/off A/B (2026-10-18, build `46c215d`)

Identical prompt sequences in both configs (`temperature: 0`, so speculative
decoding must be exact — **all 7 comparable turns emitted byte-identical text**,
as it must), one engine restart between the runs. `t/s` is the engine's own
`gen=` figure; `ms/tok` is the per-round wall divided by tokens emitted per
round (on) versus the per-step wall (off).

| context | MTP on t/s | off t/s | on/off | on ms/tok | off ms/tok | on/off |
|---|---|---|---|---|---|---|
| 43 | 27.84 | 22.19 | 1.25 | 35.3 | 44.6 | 0.79 |
| 164 | 23.64 | 22.03 | 1.07 | 42.3 | 45.0 | 0.94 |
| 294 | 22.60 | 21.90 | 1.03 | 43.6 | 45.1 | 0.97 |
| 8,864 | 21.41 | 19.75 | 1.08 | 46.7 | 49.8 | 0.94 |
| 17,711 | 18.10 | 16.33 | 1.11 | 53.8 | 60.2 | 0.89 |
| 26,558 | 15.23 | 14.41 | 1.06 | 63.8 | 68.2 | 0.94 |
| 35,405 | 13.91 | 12.90 | 1.08 | 70.0 | 76.2 | 0.92 |

- **Generation: MTP depth 1 wins, ~+6–11% at 9k–35k context** (and up to +25%
  when the whole context is tiny). Acceptance settles at a flat **2.03
  tokens/round (100% hits)** from ~9k up, and the draft pass is a constant
  ~11–13 ms/round; the win is the 2-row verify sharing one weight read.
- **Prefill: MTP loses ~9%** (344 vs 376 t/s at 8.9k, 184 vs 204 at 35.4k). The
  MTP path also decodes each prompt chunk into the draft context
  (`mirrorPromptChunkIntoDraft`, no logits — MTP-only work). This is *not*
  thermal drift: the same run was *faster* per generated token while slower per
  prefill token, which throttling cannot produce.
- Net for the pi agent loop (2–3k-token delta prefill + 200–500 generated tokens
  at ~35k context) the two roughly cancel: ~1.7 s lost on prefill, ~1.7 s
  gained on generation. MTP helps long generations; it hurts cold prompts.
- The MTP-off run was the only one to reach the long end: 44,252 → 11.47 t/s,
  52,961 → 10.32, and the top turns at ~53k → 9.82 / 10.41 / 9.69 t/s
  (`gpu-wait` 80–97 ms/step).

**Thermal bracket (second MTP-on run, 2026-10-18 14:56).** The first pair ran
14:06 vs 14:28, so a re-run of the identical first five turns checks how much of
the difference was drift. Both runs then sat right after a fresh app start:

| context | MTP on t/s | off t/s | on/off | MTP on prefill t/s | off prefill t/s | on/off |
|---|---|---|---|---|---|---|
| 43 | 28.36 | 22.19 | 1.28 | — | — | — |
| 164 | 24.49 | 22.03 | 1.11 | 368.1 | 364.3 | 1.01 |
| 294 | 24.25 | 21.90 | 1.11 | 259.4 | 261.0 | 0.99 |
| 8,864 | 22.64 | 19.75 | 1.15 | 363.0 | 375.8 | **0.97** |
| 17,711 | 18.99 | 16.33 | 1.16 | 283.4 | 295.5 | **0.96** |

The bracket moves *both* numbers: the first MTP-on run was ~5% down on
everything (it followed a long session), so the honest read is **generation
+11–16%, prefill −4%**. The prefill penalty is real but about half what the
first pair suggested, and the generation win is larger. Same byte-identical
text and the same flat 2.03 tokens/round.

The paired numbers supersede the earlier unpaired note in the repo
(`MTP-on 18.3/17.5` vs `off 19.9/19.7` t/s, context unrecorded), which had
suggested MTP was a loss.

### MTP depth 2: re-test (2026-10-20)

The draft depth was raised to **2** (`mtpMaxDraft`, build `3e56c47`) and then
measured against depth 1 on the same harness — result below. The depth-1
figures earlier in this file are the baseline, not the raised configuration.

The earlier depth-2 run (2026-10-18) measured ~9–13% **slower** than plain
decoding, but that run billed both GPU waits to `sample` (the draft's and the
verify's) — `MtpPhaseStats` now splits `draft-gpu` and `verify-gpu`, and a
deeper chain adds exactly that kind of work (one more chained draft decode per
round). It also compared against a different build and day, so the 2026-10-20
paired run below supersedes it.

Protocol: identical prompts, `temperature: 0`, one install per config, context
quoted. The reused-prefix repeat below shows why a single run cannot settle a
±5% question.

**Measured 2026-10-20, paired** (builds `e192d3e` = depth 2 and `7980625` =
depth 1 — the same code, only the constant differs; ctx 160,512, KV q8_0,
`temperature: 0`, 256-token generations, a distinct header per size so each
case prefills from scratch, same case order on both builds):

| prompt | d1 t/s | d2 t/s | Δ | d1 emit/rd | d2 emit/rd | d1 draft-gpu | d2 draft-gpu | d1 verify-gpu | d2 verify-gpu | d1 wall/rd | d2 wall/rd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 48 | 26.16 | 26.59 | +1.6% | 1.69 | 2.04 | 9.7 ms | 19.2 ms | 52.1 ms | 55.6 ms | 64.8 ms | 77.0 ms |
| 6,883 | 20.89 | 21.90 | +4.8% | 1.73 | 2.16 | 10.9 ms | 21.2 ms | 69.8 ms | 75.8 ms | 83.3 ms | 99.0 ms |
| 13,957 | 16.55 | 17.16 | +3.7% | 1.74 | 2.12 | 12.2 ms | 22.2 ms | 90.4 ms | 98.5 ms | 105.2 ms | 123.2 ms |
| 21,028 | 14.80 | 14.43 | −2.5% | 1.73 | 2.08 | 13.5 ms | 24.4 ms | 101.9 ms | 117.1 ms | 117.7 ms | 144.2 ms |

Depth 1 accepts 0.69–0.74 drafts/round (its single draft lands in ~70% of
rounds); depth 2 accepts 1.04–1.16, so the **second link lands in ~35–43% of
rounds**. That buys ~+20% emitted tokens per round, paid for by ~+19% wall per
round: +10 ms of `draft-gpu` (the chained draft, roughly constant) and
+3.5–15 ms of `verify-gpu` (the third verify row, growing with the KV the
verify attends over).

So depth 2 is ahead at three of the four sizes and only −2.5% at 21k, where the
wider verify has grown to +15 ms/round. Those gaps are near single-run thermal
noise: a repeat of the 21k case with a reused prefix (21,021 of 21,028 tokens
reused) measured `verify-gpu` 74–84 ms/round instead of 102 ms — up to ~20% from
clock state alone.

**Verdict: keep depth 2.** It emits ~20% more tokens per round for ~19% more
wall, which is a net +1.6–4.8% generation at 48–14k prompt tokens, and a −2.5%
wash at 21k (inside the run-to-run spread above, so not evidence that depth 2
loses there — just that its advantage fades as the third verify row grows). A
workload dominated by ≥20k contexts sees no benefit; below that depth 2 is the
better setting.

Prefill is unaffected by depth (296–400 t/s at 6.9k–21k) — the prompt is
mirrored into the draft context once either way.

### 9B coder model: MTP **active** (2026-11-15)

Different model from the 4B rig above: the app reported `Qwopus3.5-9B-Coder-MTP.gguf`
via `GET /v1/models`, so these numbers are not comparable to the 4B tables
one-for-one — they are the 9B baseline. **MTP was active for every case**, not
requested-but-unavailable and not off: every case parsed an `MTP stats:` line
(`path=mtp`) with a live draft pass (`draft-gpu` 30–44 ms/round) and ~2 tokens
emitted per round. The plain path would have printed `plain stats:` with
`gpu-wait` instead.

Build `llamaserver-241e47e`, `temperature: 0`, `--max-tokens 128`, single client,
one run per size, no GPU reset. `scripts/bench.py --contexts 200,8000,16000,32000`,
2026-11-15 15:05–15:12 (fresh server restart immediately before).

| target | prompt | reused | prefill s | prefill t/s | gen s | gen t/s | emit/rd | draft-gpu | verify-gpu | wall/rd |
|---|---|---|---|---|---|---|---|---|---|---|
| 200 | 210 | 0 | 1.00 | 209.6 | 8.56 | **14.9** | 1.97 | 30.7 ms | 93.9 ms | 131.7 ms |
| 8,000 | 7,567 | 0 | 32.67 | 231.6 | 9.51 | **13.4** | 2.17 | 32.2 ms | 121.7 ms | 161.2 ms |
| 16,000 | 15,960 | 0 | 93.36 | 170.9 | 14.76 | **8.7** | 2.10 | 40.8 ms | 193.6 ms | 242.0 ms |
| 32,000 | 31,960 | 0 | 212.87 | 150.1 | 15.65 | **8.2** | 2.21 | 43.8 ms | 218.0 ms | 269.8 ms |

All `finish=length`; every case reports `system_fingerprint=llamaserver-241e47e` in
the response and its own `generated …` line in the inference log.

- **Prefill 150–232 t/s** for genuinely new tokens (the 210-token case is the
  slowest per token, short-prompt overhead): 7,567 tokens in 32.7 s,
  15,960 in 93.4 s, 31,960 in **212.9 s** — a cold 32k prompt costs ~3.5 minutes.
- **Generation 8.2–14.9 t/s**, falling with context: 13–15 t/s at ≤7.6k, 8.2–8.7
  t/s at 16k–32k. Compared with the 4B at similar contexts (~17 t/s at 24k,
  ~15 t/s at 35k), the 9B is roughly half the generation rate.
- **The verify pass is 71–81% of every round** (94 ms → 218 ms as context grows
  0.2k → 32k), i.e. the same bandwidth/context scaling as the 4B, just heavier:
  wall/round 132 → 270 ms. MTP emits ~2.0–2.2 tokens/round throughout
  (`hits` 66–77%, i.e. 0.97–1.21 accepted drafts/round).
- **Caveat on the printed engine block.** The load block for *this* model was
  lost: logging stopped writing after 23:50 the previous day and was cleared/
  restarted before the run, so `bench.py` printed the config of an earlier
  `Qwopus3.5-9B-v3.Q4_K_M.gguf` load (62,144 tokens, MTP off). That header — and
  the 9,216 B/token q4_0 KV figure — describes that earlier load, not this one.
  What is verified for this run: the `MTP stats:` lines above (MTP active), the
  build fingerprint, and that a 31,960-token prompt plus 128 generated tokens
  fit (`cache now 32087`), so context is **≥ 32k**; the exact context and KV
  bytes/token were not re-read. Reload the model before the next run so the
  load block is captured.

### 9B MTP **off**: plain path, same sweep (2026-11-15, second run)

Same build, same model, same sweep sizes and `--max-tokens 128`, ~13 minutes
after the MTP-on run, with the model **reloaded** after turning MTP off. This
reload captured a clean load block (`bench.py` printed it, and the case stats
are `plain stats:` with no draft pass):

| | |
|---|---|
| model | `Qwopus3.5-9B-Coder-MTP.gguf` (MTP off is a setting, not a model swap) |
| context | **159,488** (requested 262,144, reduced by the memory budget) |
| batch | **512** |
| KV | q4_0, 9,216 B/token |
| YaRN | x5.0 (orig 32768) |
| decode path | **plain** (`gpu-wait`/`wall` are per **step**, 1 token) |

| target | prompt | reused | prefill s | prefill t/s | gen s | gen t/s | gpu-wait | wall/step |
|---|---|---|---|---|---|---|---|---|
| 200 | 210 | 0 | 0.95 | 221.4 | 10.45 | **12.2** | 76.7 ms | 81.7 ms |
| 8,000 | 7,567 | 0 | 30.99 | 244.2 | 11.21 | **11.4** | 82.5 ms | 87.6 ms |
| 16,000 | 15,960 | 0 | 88.01 | 181.3 | 15.42 | **8.3** | 115.4 ms | 120.5 ms |
| 32,000 | 31,960 | 0 | 194.80 | 164.1 | 16.77 | **7.6** | 125.8 ms | 131.0 ms |

All `finish=length`, `system_fingerprint=llamaserver-241e47e`, no GPU reset.

#### MTP on vs off, same day

| prompt | gen on t/s | gen off t/s | Δ gen | prefill on t/s | prefill off t/s | Δ prefill | on ms/tok | off ms/tok |
|---|---|---|---|---|---|---|---|---|
| 210 | 14.95 | 12.25 | **+22.0%** | 209.6 | 221.4 | −5.4% | 66.9 | 81.7 |
| 7,567 | 13.45 | 11.42 | **+17.8%** | 231.6 | 244.2 | −5.1% | 74.3 | 87.6 |
| 15,960 | 8.67 | 8.30 | **+4.5%** | 170.9 | 181.3 | −5.7% | 115.2 | 120.5 |
| 31,960 | 8.18 | 7.63 | **+7.2%** | 150.1 | 164.1 | −8.5% | 122.1 | 131.0 |

`on ms/tok` = MTP wall/round ÷ tokens emitted per round; `off ms/tok` = the
plain wall/step.

- **Generation: MTP on wins every size, +4.5–22%.** The gain is largest at short
  context and shrinks as the context grows, because the verify pass widens with
  the KV (see the on-run table above) while the draft pass stays ~31–44 ms/round.
- **Prefill: MTP on is 5–8.5% lower**, in line with the 4B's −4% and the same
  cause (the prompt is also mirrored into the draft context). Caveat: this is
  **not** a clean MTP-only delta — the off run loaded with batch 512 and a
  159,488 context, the on run had (unverified) batch 1024 and ~63k context, so
  batch size contributes to this column.
- **MTP costs context headroom.** With MTP off the same 9B request reaches
  159,488 tokens (clamped from 262,144); the MTP-on run's exact context was
  never captured. Do not quote an MTP-on long-context limit for the 9B until it
  is measured.

Protocol limits: this is a same-day sequential pair, not a strict paired A/B —
different loads, different batch/context, and each run built its own prompts
(`reused=0` in both). Thermal drift across ~13 minutes is not controlled. The
direction matches the 4B's paired results, but treat the exact percentages as
indicative.

### CPU-path changes: no measurable generation gain (2026-11-11)

`1c05e35` (before) vs `42f47ef` (after the per-token/stream/tool-filter work),
same model/config: MTP on (depth 2), **262,144 ctx, KV q4_0**, batch 1024,
`temperature: 0`, same 19,019-token prompt. Each build was freshly loaded, ran the
prompt once with `max_tokens=1` for the snapshot, then idled 90 s before five
223-token runs. First three runs, engine `gen=`:

| build | t/s | wall/rd | verify-gpu | CPU draft+verify+sample |
|---|---|---|---|---|
| `1c05e35` | 25.57 / 25.36 / 23.75 | 105.4 / 106.2 / 113.4 ms | 75.6 / 75.2 / 80.5 ms | 7.10 / 7.31 / 7.95 ms |
| `42f47ef` | 25.95 / 25.12 / 24.45 | 103.8 / 107.3 / 110.3 ms | 72.9 / 76.7 / 79.4 ms | 7.49 / 6.95 / 7.00 ms |

Medians are **25.36 vs 25.12 t/s** (within run-to-run noise; `42f47ef` is
slightly lower). The CPU component is ~0.3 ms/round lower on `42f47ef`; the
round is still 73–80% GPU verify. The apparent 17.9 → 25 t/s change seen earlier
was thermal/clock state, not the build: the same `1c05e35` produced 15.5–25.7 t/s
in one session as `verify-gpu` moved 137 → 75 ms. Do not expect generation t/s
from Swift-side per-token work; the reasons to keep these changes are bounded
tool-envelope memory and cheaper stop matching.

### Qwen4-35B-A3B streaming MoE prefill (2026-12-19)

Baseline `llamaserver-07735a5` (fork pin `b13141`) vs fixed
`llamaserver-fe3a5c1` (fork pin `b13142`, fork commit `152e44b8b`), same day,
same model/config, one client, app foreground, `scripts/bench.py --max-tokens 64`.

| | |
|---|---|
| model | `Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf` (40 MoE layers, 256 experts) |
| context | **132,144** tokens (requested 132,144; budget 7,680 MiB) |
| KV | q4_0, **5,760 B/token** |
| batch | 1,024 (`device expert cache 4051 MB`) |
| expert cache | Device expert cache ON, **Full expert bank ON** (4,051 MB bank), prefetch ON (cap 4) |
| MTP / YaRN | off / off |
| path | plain, all `finish=length`, 64 generated tokens |

| build | prompt | prefill s | prefill t/s | gen t/s |
|---|---|---|---|---|
| `07735a5` (b13141) | 210 | 69.67 | 3.01 | 9.3 |
| `07735a5` (b13141) | 7,567 | 822.87 | 9.20 | 9.1 |
| `fe3a5c1` (b13142) | 210 | 7.54 | 27.85 | 6.71 |
| `fe3a5c1` (b13142) | 7,567 | 59.67 | **126.81** | 10.89 |

Same-day fixed-build repeat sweep (`--repeats 3`; prompt 210/220 and
7,567/7,991/7,992 tokens, all `reused=0`):

| prompt | prefill s | prefill t/s | gen t/s |
|---|---|---|---|
| 210 | 6.12 | 34.3 | 12.5 |
| 7,567 | 59.54 | 127.1 | 12.5 |
| 220 | 4.88 | 45.1 | 11.1 |
| 7,991 | 62.71 | 127.4 | 8.4 |
| 220 | 4.82 | 45.7 | 9.2 |
| 7,992 | 66.49 | 120.2 | 8.6 |

Medians (n=3): **45.1 t/s prefill at 210–220 tokens** and **127.1 t/s prefill
at 7,567–7,992 tokens** (gen medians 11.1 / 8.6 t/s, falling across repeats as
the device warms). Prefill is **9.2× faster at 210 tokens** and **13.8× faster
at 7,567 tokens** than the `b13141` baseline; generation is not a clean
comparison (thermal drift and cold-bank state: the first post-launch request
generated 6.7 t/s, later runs reached 12.5 t/s).

Protocol limits: the baseline is a single run recorded earlier the same day
(only the 210- and 7,567-token cases completed); it is not an alternating
paired A/B. The fixed build's three repeats are back-to-back, so its generation
column drifts down while prefill stays 120–127 t/s. No GPU reset or decode
failure appeared in the logs; `reused=0` on every case.

Cause: for ubatches wider than 32 tokens the MoE cache slot maps are bypassed,
so `b13141` still copied cache-hit experts piecemeal from the warm 4 GB bank and
read the gaps with direct I/O, reusing the 32-slot staging ring with a backend
synchronize per piece. `b13142` skips `copy_experts()` for those batches and
uploads each contiguous run of used experts as one direct-I/O range, with one
backend synchronize per staging wave. The full bank is untouched during prefill
and remains available for single-token decode.

#### Full expert bank ON vs OFF on `b13142` (same day)

Same build `fe3a5c1`, `--repeats 3`, Device expert cache ON, prefetch ON, q4_0 KV:
ON uses the 4,051 MB bank at 132,144 context; OFF is the default 32-slot cap,
2,160 MB bank at 132,214 context (requested context differs by 70 tokens,
unintended but negligible; OFF ran ~10 minutes after ON).

| case | bank ON (4,051 MB, 132,144 ctx) | bank OFF (2,160 MB, 132,214 ctx) |
|---|---|---|
| 210–220 tokens: prefill median | 45.1 t/s (4.82–6.12 s) | 46.1 t/s (4.71–5.12 s) |
| 210–220 tokens: gen median | 11.1 t/s (9.18–12.49) | 7.6 t/s (6.96–7.86) |
| 7,567–7,992 tokens: prefill median | 127.1 t/s (120.2–127.4; 59.54–66.49 s) | **137.7 t/s** (135.8–138.3; 54.70–58.85 s) |
| 7,567–7,992 tokens: gen median | 8.6 t/s (8.4–12.5) | 8.5 t/s (7.57–8.87) |

Prefill did not need the full bank: OFF stayed as fast or ~8% faster at 8k,
consistent with large-batch prefill bypassing the bank entirely. Generation at short
context was lower OFF, but the runs were sequential (ON first, OFF later), not
interleaved, and generation drifts with thermals, so that difference is not a
clean bank effect. OFF frees ~1.9 GB (`holding back 2416 MB` vs `4307 MB`,
`kv slack 1937 MB` vs `46 MB`). No errors or GPU resets.

#### Expert read-ahead ON vs OFF on `b13142` (same day)

Same build `fe3a5c1`, full 4,051 MB bank ON, `--repeats 3`. ON is the 132,144
context run above; OFF is 132,214 context (70 tokens more) at 13:54, after the
bank-OFF run. All sequential, same client, app foreground.

| case | read-ahead ON (132,144 ctx) | read-ahead OFF (132,214 ctx) |
|---|---|---|
| 210–220 tokens: prefill median | 45.1 t/s (4.82–6.12 s) | 48.5 t/s (4.52–5.15 s) |
| 210–220 tokens: gen median | 11.1 t/s (9.18–12.49) | 10.1 t/s (8.36–10.37) |
| 7,567–7,992 tokens: prefill median | 127.1 t/s (120.2–127.4; 59.54–66.49 s) | 136.1 t/s (132.3–136.4; 55.58–60.40 s) |
| 7,567–7,992 tokens: gen median | 8.6 t/s (8.4–12.5) | 9.0 t/s (8.74–9.15) |

Read-ahead ON vs OFF shows **no clear effect** on either prefill or generation
in these runs; both keep the post-fix prefill regime (~132–138 t/s at 8k in the
later runs, minimum 120 t/s). The comparison is not clean: the ON run was the
first after the baseline tests and earlier in the thermal sequence, and the
contexts differ by 70 tokens. All six requests were `finish=length`,
`reused=0`, with no errors or GPU resets.

### Qwen4-35B-A3B streaming MoE: 32-slot bank, batch 1024, disk snapshots (2026-12-21)

Build `llamaserver-299f1e1` (fork pin `b13143`), `scripts/bench.py --repeats 2
--max-tokens 128`, one client, app foreground, one thermal sequence (rep 0
then rep 1). `reused=0` and `finish=length` on every case; no decode failures
or GPU resets in the log.

| | |
|---|---|
| model | `Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf` (40 MoE layers, 256 experts) |
| context | **132,214** tokens (requested 132,214; budget 7,680 MiB) |
| KV | q4_0, **5,760 B/token** |
| batch | 1,024 (`device expert cache 2160 MB`, `holding back 2416 MB`, kv slack 1,937 MB) |
| expert cache | Device expert cache ON, full expert bank **OFF** (2,160 MB, 32-slot cap), prefetch ON (cap 4) |
| snapshots | automatic prompt snapshots: **disk** (no in-memory reserve) |
| MTP / YaRN | off / off |
| path | plain, all `finish=length`, 128 generated tokens |

| rep | target | prompt | prefill s | prefill t/s | gen s | gen t/s | `gpu-wait` ms | `decode` ms | `wall` ms |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 200 | 210 | 5.28 | 39.8 | 17.56 | 7.3 | 8.2 | 128.8 | 137.2 |
| 0 | 8000 | 7,567 | 55.81 | **135.6** | 16.68 | 7.7 | 8.1 | 122.1 | 130.3 |
| 0 | 16000 | 15,960 | 120.43 | 132.5 | 15.52 | 8.2 | 7.7 | 113.5 | 121.2 |
| 0 | 32000 | 31,960 | 241.00 | 132.6 | 18.51 | 6.9 | 9.0 | 135.5 | 144.6 |
| 1 | 200 | 220 | 4.94 | 44.6 | 16.77 | 7.6 | 8.4 | 122.4 | 131.0 |
| 1 | 8000 | 8,013 | 59.49 | 134.7 | 16.32 | 7.8 | 8.2 | 119.3 | 127.5 |
| 1 | 16000 | 15,967 | 124.48 | 128.3 | 18.83 | 6.8 | 9.1 | 137.9 | 147.1 |
| 1 | 32000 | 31,959 | 246.33 | 129.7 | 19.10 | 6.7 | 9.1 | 140.0 | 149.2 |

Medians (n=2): prefill **42.2 t/s** at 210–220 tokens, **135.1** at 7.5–8k,
**130.4** at 16k, **131.2** at 32k; gen **7.5 / 7.8 / 7.5 / 6.8 t/s**.

- **Prefill** is linear after 7.5k at **7.4–7.7 ms/token** (129.7–135.6 t/s). A
  210–220-token prompt costs 4.94–5.28 s of which the token work is only
  ~1.6 s: a ~3.5 s fixed cost per cold prompt (a small batch still routes
  nearly every expert in every layer, so its expert I/O matches a full
  ubatch). This reproduces the 2026-12-19 32-slot run (46.1 t/s at 210–220;
  137.7 t/s at 7.5–8k) and the 2026-12-20/21 live agent rates (110–146 t/s on
  large chunks).
- **Generation** spends 93–95% of the step in `llama_decode` (113.5–140.0 ms),
  `gpu-wait` 7.7–9.1 ms (6–7%), `sample` 0.1 ms. The step is flat to ~16k and
  ~15–25 ms higher at 32k (rep 0: 121.2 → 144.6 ms), and rep 1 runs slower
  than rep 0 at 16k/32k (16k gen 8.2 → 6.8 t/s): thermal drift within the
  sweep, not a config effect.
- **Partial 4,051 MB bank run** (`--label bank4051-b1024-disk`, same build,
  batch 1024, disk snapshots, single rep, interrupted by the user after case
  2): 210 tokens prefill 6.54 s (32.1 t/s), gen **8.12 t/s** (`decode`
  113.9 ms); 7,567 tokens prefill 62.89 s (120.3 t/s), gen **9.39 t/s**
  (`decode` 97.5 ms). It is **not** a paired A/B — the 2,160 MB run above
  started ~1 h later after idle. Direction matches 2026-12-19 (bigger bank:
  faster generation, ~8–12% lower prefill at 8k), not proof.

### Qwen4-35B-A3B re-run on build `d4e2788` (2026-12-23)

Build `llamaserver-d4e2788` (fork pin `b13146`, MTP-aware MoE caches),
`scripts/bench.py --label perf-test` (one rep, 128 tokens), USB forward, one
client, app foreground. Run started 10:52 local, ~16 min, no decode failures or
GPU resets. Thermal state not controlled; single sample, not an A/B.

| | |
|---|---|
| model | `Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf` |
| context | **132,214** tokens (requested 132,214) |
| KV | q4_0, **5,760 B/token** |
| batch | 1,024 (fast prefill true, kv slack 1,937 MB, swa_window 0, swa_full on) |
| full expert bank | **OFF (disabled)**: experts stream from disk through the 2,160 MB cache; compare only against other full-bank-OFF runs |
| expert cache | device expert cache ON (2,160 MB Metal bank, 32 pinned 2 MiB read slots, direct I/O, 8 threads), prefetch ON (cap 4), holding back 2,416 MB |
| snapshots | automatic prompt snapshots: **disk** |
| MTP / YaRN | off / off |
| path | plain, all `finish=length`, `reused=0` |

| target | prompt | prefill s | prefill t/s | gen s | gen t/s | `gpu-wait` ms | `decode` ms | `wall` ms |
|---|---|---|---|---|---|---|---|---|
| 200 | 210 | 5.29 | 39.7 | 15.53 | 8.2 | 7.6 | 113.6 | 121.3 |
| 8000 | 7,567 | 56.32 | 134.4 | 18.17 | 7.0 | 8.8 | 132.9 | 141.9 |
| 16000 | 15,960 | 122.48 | 130.3 | 16.02 | 8.0 | 7.7 | 117.4 | 125.2 |
| 32000 | 31,960 | 246.76 | 129.5 | 18.41 | 7.0 | 8.6 | 135.0 | 143.8 |

Reproduces the 2026-12-21 run within noise (prefill 129.5–135.6 t/s at ≥7.5k,
gen 6.7–8.2 t/s), so the `b13146` pin did not change the non-MTP path. Gen
varies ±1 t/s between sizes with no context trend (thermal drift, as before).
Result JSON: `.superpowers/bench/results/20261223-025224-*.json` (not
committed).

### Qwen4-35B-A3B full expert bank ON vs OFF on `d4e2788` (2026-12-23)

Same build, model, context and sweep as the section above, run back to back
(OFF at 10:52, ON at 11:12 after a reload; same day, same order, one rep each,
one client, thermals not controlled). The only intended difference is the
**full expert bank**.

| | OFF (previous section) | **ON** |
|---|---|---|
| full expert bank | **OFF (disabled)** | **ON (enabled)** |
| expert cache | 2,160 MB Metal bank, holding back 2,416 MB | **4,051 MB** Metal bank, holding back 4,307 MB |
| kv slack | 1,937 MB | **46 MB** |
| unchanged | context 132,214, batch 1,024, q4_0 (5,760 B/token), prefetch ON (cap 4), 32 pinned 2 MiB read slots, snapshots on disk, MTP off, YaRN off | same |
| result JSON | `20261223-025224-*.json` | `20261223-031204-*.json` (`--label fullbank-on`) |

| prompt | prefill t/s OFF → ON | gen t/s OFF → ON | `decode` ms OFF → ON | `wall` ms OFF → ON |
|---|---|---|---|---|
| 210 | 39.7 → 33.2 (−16%) | 8.2 → 7.9 (−4%) | 113.6 → 117.8 | 121.3 → 126.9 |
| 7,567 | 134.4 → 124.1 (−8%) | 7.0 → **8.4** (+20%) | 132.9 → 109.1 | 141.9 → 118.9 |
| 15,960 | 130.3 → 117.3 (−10%) | 8.0 → 8.1 (+1%) | 117.4 → 115.5 | 125.2 → 124.1 |
| 31,960 | 129.5 → 126.0 (−3%) | 7.0 → **8.2** (+17%) | 135.0 → 114.3 | 143.8 → 122.7 |

ON prefill seconds: 6.33 / 60.99 / 136.09 / 253.71; gen seconds: 16.24 / 15.22 /
15.89 / 15.70. Every case `finish=length`, `reused=0`, no errors.

- **Generation:** ON is flat at 8.1–8.4 t/s (`wall` 119–127 ms) at every
  size, where OFF swings 7.0–8.2 and is slower at 8k and 32k. The mean is
  +10% (8.2 vs 7.5 t/s); the 16k case shows no gain, and that OFF point
  was its fastest.
- **Prefill:** ON is slower at every size, by 3–10% at ≥7.5k and 16% at 210
  tokens, in line with the earlier finding that a bigger bank trades prefill
  for generation. The 16k point (117.3) is the lowest of any run of this
  model today, so part of it is likely thermal noise.
- **Cost:** the bank leaves only 46 MB kv slack (vs 1,937 MB), so memory
  headroom is minimal; watch for GPU resets or allocation failure at long
  context.
- Single pair, not repeated: differences under ~5% are inside the thermal
  noise recorded for this device (~30% swing). Repeat with `--repeats 3`
  before quoting the prefill deltas.

### Qwen4-35B-A3B MTP ON, partial run on `d4e2788` (2026-12-23, **incomplete**)

`scripts/bench.py --label mtp-on`, started 13:17 local. **Not comparable to the
two sections above**: more than MTP changed. Only 2 of 4 cases finished; case 3
(16k tokens) failed with `Remote end closed connection without response` and the
server did not answer afterwards (app crashed or was suspended; cause unknown,
log not retrievable). Per `Stability` rules this is not a full measurement.

| | |
|---|---|
| context | **262,144** (requested 262,144) — earlier runs used 132,214 |
| KV | q4_0, **6,336 B/token** (5,760 target + 576 draft nextn); kv slack 26 MB |
| full expert bank | **OFF** (1,958 MB Metal bank + 55 MB draft cache, 32 draft slots/nextn layer, holding back 2,269 MB) |
| MTP | **ON**: two-context speculative, max draft 2, output slots 3, draft batch 64 |
| unchanged | batch 1,024, prefetch ON (cap 4), snapshots on disk, YaRN off |

| prompt | prefill s | prefill t/s | gen t/s | path |
|---|---|---|---|---|
| 210 | 5.84 | 36.0 | **4.96** | mtp |
| 7,567 | 62.22 | 121.6 | **5.12** | mtp |
| 15,960 | — | — | — | request failed |
| 31,960 | — | — | — | not run |

Versus the MTP-off, full-bank-OFF run (gen 8.2 / 7.0 t/s at 210 / 7.6k;
prefill 39.7 / 134.4 t/s), MTP generation is **~38–27% slower** and prefill
~9% slower at 7.6k. Likely contributors, none isolated: the draft pass on a
streamed-MoE model, the smaller 1,958 MB bank, and the doubled 262k context.
Needs a paired rerun (MTP on/off at the same context and bank) before any claim.
**Crash cause is unknown.** An earlier note here blamed row sizing (`n_embd`
vs `n_embd_out`); that was wrong for this model (both are 2048, see `ENGINE.md`
→ *The draft context must see the prompt*). The crash was on a 262,144
context with 26 MB kv slack; the 132,214 re-run below completed.

### Qwen4-35B-A3B MTP ON vs OFF on 132k context (2026-12-23, build `7619c36`)

`scripts/bench.py --label mtp-on-7619c36`, started 13:56 local, one rep, one
client, app foreground. All four cases finished, `finish=length`, `reused=0`,
no crash. Paired with the MTP-OFF / full-bank-OFF run on `d4e2788` (10:52, same
day, ~3 h apart, thermals not controlled, single sample).

| | MTP OFF (`d4e2788`) | **MTP ON** (`7619c36`) |
|---|---|---|
| MTP | **OFF** | **ON**: two-context, max draft 2, output slots 3, draft batch 64 |
| full expert bank | **OFF** | **OFF** |
| expert cache | 2,160 MB bank, holding back 2,416 MB | 2,160 MB bank + 55 MB draft cache (32 slots/nextn layer), holding back 2,472 MB |
| kv slack | 1,937 MB | **608 MB** |
| KV | q4_0, 5,760 B/token | q4_0, **6,336 B/token** (5,760 target + 576 draft) |
| unchanged | context 132,214, batch 1,024, prefetch ON (cap 4), snapshots on disk, YaRN off | same |

| prompt | prefill t/s OFF → ON | gen t/s OFF → ON | wall ms/step OFF → ON¹ |
|---|---|---|---|
| 210 | 39.7 → 38.8 (−2%) | 8.2 → **9.4** (+15%) | 121.3 → 256.9/round |
| 7,567 | 134.4 → 127.1 (−5%) | 7.0 → **9.4** (+34%) | 141.9 → 226.8/round |
| 15,960 | 130.3 → 122.8 (−6%) | 8.0 → **8.8** (+10%) | 125.2 → 237.6/round |
| 31,960 | 129.5 → 122.4 (−5%) | 7.0 → **9.3** (+33%) | 143.8 → 232.5/round |

¹ MTP `wall` is per speculative **round** (not per token), so it is not
comparable to the plain per-step figure.

MTP stats: draft-gpu 14.6–15.1 ms, verify-gpu 10.2–11.8 ms per round; rounds
53–61 per 128 tokens; accepted depth **1.42 / 1.12 / 1.08 / 1.17** (draft hit
rate 64–81% of rounds, from `hits`/`rounds`, no round without a draft).

- **Generation:** ON is +10–34% (mean 9.2 vs 7.55 t/s), and flat at 8.8–9.4
  t/s across 210–32k tokens. Accepted depth is only ~1.1–1.4 of a possible 2.
- **Prefill:** ON is 2–6% slower: the draft context mirrors every prompt chunk.
- **Cost:** kv slack drops from 1,937 to 608 MB (draft KV + draft expert cache).
- Single pair, ~3 h apart; differences of ~5% (prefill) are inside thermal
  noise. The OFF gen range (7.0–8.2) alone swings ±8%, so the +10% at 16k is
  within noise and the +33–34% at 7.6k/32k is the clearer gain.


### Qwen4-35B-A3B 2026-12-23: all four configurations, full data

One model (`Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf`), same four prompts
(targets 200 / 8,000 / 16,000 / 32,000; actual 210 / 7,567 / 15,960 / 31,960),
128 generated tokens, `temperature: 0`, `finish=length`, `reused=0`, one rep,
one client, snapshots on disk, YaRN off, prefetch ON (cap 4), batch 1,024.
Result JSONs are in `.superpowers/bench/results/` (not committed).

**Configurations** (the only things that differ):

| id | A: baseline | B: full bank ON | C: MTP ON, 262k (**crashed**) | D: MTP ON, 132k |
|---|---|---|---|---|
| started (local) | 10:52 | 11:12 | 13:17 | 13:56 |
| build | `d4e2788` | `d4e2788` | `d4e2788` | `7619c36` |
| result JSON | `20261223-025224` | `20261223-031204` | `20261223-051707` | `20261223-055654` |
| MTP | **OFF** | **OFF** | **ON** | **ON** |
| full expert bank | **OFF** | **ON** | **OFF** | **OFF** |
| expert bank (Metal) | 2,160 MB | 4,051 MB | 1,958 MB (+55 MB draft) | 2,160 MB (+55 MB draft) |
| holding back | 2,416 MB | 4,307 MB | 2,269 MB | 2,472 MB |
| context | 132,214 | 132,214 | **262,144** | 132,214 |
| KV B/token | 5,760 | 5,760 | 6,336 | 6,336 |
| kv slack | 1,937 MB | **46 MB** | 26 MB | 608 MB |
| outcome | 4/4 cases | 4/4 cases | **2/4, server died in case 3** | 4/4 cases |

**Prefill** (identical measurement in all runs):

| prompt | A prefill s / t/s | B prefill s / t/s | C prefill s / t/s | D prefill s / t/s |
|---|---|---|---|---|
| 210 | 5.29 / 39.7 | 6.33 / 33.2 | 5.84 / 36.0 | 5.41 / 38.8 |
| 7,567 | 56.32 / 134.4 | 60.99 / 124.1 | 62.22 / 121.6 | 59.54 / 127.1 |
| 15,960 | 122.48 / 130.3 | 136.09 / 117.3 | — (crashed) | 129.95 / 122.8 |
| 31,960 | 246.76 / 129.5 | 253.71 / 126.0 | — | 261.17 / 122.4 |

**Generation, plain path** (A and B; ms per decode step; `sample` 0.08–0.20,
`emit` 0.01–0.02, `other` 0 in every case):

| prompt | | gen s | gen t/s | `gpu-wait` | `decode` | `wall` |
|---|---|---|---|---|---|---|
| 210 | A | 15.53 | 8.24 | 7.60 | 113.63 | 121.34 |
| 210 | B | 16.24 | 7.88 | 8.90 | 117.84 | 126.89 |
| 7,567 | A | 18.17 | 7.05 | 8.78 | 132.95 | 141.94 |
| 7,567 | B | 15.22 | 8.41 | 9.69 | 109.07 | 118.91 |
| 15,960 | A | 16.02 | 7.99 | 7.70 | 117.37 | 125.19 |
| 15,960 | B | 15.89 | 8.06 | 8.41 | 115.47 | 124.10 |
| 31,960 | A | 18.41 | 6.95 | 8.64 | 135.02 | 143.82 |
| 31,960 | B | 15.70 | 8.15 | 8.24 | 114.33 | 122.67 |

**Generation, MTP path** (C and D; ms per speculative **round**, so `wall` is
not comparable to the plain per-step `wall`; 128 tokens emitted per case):

| prompt | | gen s | gen t/s | rounds | rounds with ≥1 accepted | hit % | accepted drafts | depth | tok/round | `draft` | `verify` | `draft-gpu` | `verify-gpu` | `sample` | `wall` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 210 | C | 25.80 | 4.96 | 127 | 0 | **0** | 0 | **0.00** | 1.01 | 5.62 | 174.50 | 13.84 | 8.92 | 0.26 | 203.17 |
| 210 | D | 13.62 | 9.40 | 53 | 43 | 81 | 75 | 1.42 | 2.42 | 18.19 | 211.34 | 14.97 | 11.83 | 0.54 | 256.91 |
| 7,567 | C | 24.99 | 5.12 | 105 | 20 | **19** | 22 | **0.21** | 1.22 | 9.02 | 204.35 | 14.37 | 10.11 | 0.13 | 238 |
| 7,567 | D | 13.61 | 9.41 | 60 | 42 | 70 | 67 | 1.12 | 2.13 | 12.50 | 188.91 | 14.58 | 10.24 | 0.51 | 226.79 |
| 15,960 | D | 14.49 | 8.83 | 61 | 39 | 63 | 66 | 1.08 | 2.10 | 13.60 | 197.19 | 15.11 | 11.07 | 0.55 | 237.57 |
| 31,960 | D | 13.72 | 9.33 | 59 | 43 | 72 | 69 | 1.17 | 2.17 | 13.76 | 192.36 | 15.13 | 10.80 | 0.38 | 232.49 |

(`tok/round` = 128 / rounds, `hit %` = rounds with ≥1 accepted draft / rounds;
every round attempted a draft, `no_draft` = 0. `verify` is the whole verify
phase and `verify-gpu` its GPU part; MTP `emit` 0.01–0.03, `host` 0.01–0.04.)

**Summary: effective ms per generated token** (`gen_s` / 128) and rates
versus baseline A:

| prompt | A baseline | B full bank ON | D MTP ON (132k) | B vs A gen | D vs A gen | B vs A prefill | D vs A prefill |
|---|---|---|---|---|---|---|---|
| 210 | 121.3 ms, 8.24 t/s | 126.9 ms, 7.88 t/s | 106.4 ms, **9.40 t/s** | −4% | **+14%** | −16% | −2% |
| 7,567 | 141.9 ms, 7.05 t/s | 118.9 ms, 8.41 t/s | 106.3 ms, **9.41 t/s** | +19% | **+33%** | −8% | −5% |
| 15,960 | 125.2 ms, 7.99 t/s | 124.1 ms, 8.06 t/s | 113.2 ms, **8.83 t/s** | +1% | **+11%** | −10% | −6% |
| 31,960 | 143.8 ms, 6.95 t/s | 122.7 ms, 8.15 t/s | 107.2 ms, **9.33 t/s** | +17% | **+34%** | −3% | −5% |
| mean | 133.1 ms, 7.56 t/s | 123.1 ms, 8.12 t/s | 108.3 ms, **9.24 t/s** | +7% | **+22%** | −9% | −5% |

**Findings**

- **MTP ON (D) is the fastest generation** at 8.8–9.4 t/s, +22% mean over A and
  +14% over B, at a prefill cost of ~5% (the draft context mirrors every prompt
  chunk). B (full bank) is +7% mean generation for −9% prefill and leaves only
  46 MB kv slack, so D buys more generation with 608 MB slack.
- **Draft acceptance in D is moderate**: depth 1.08–1.42 of a possible 2, hit
  rate 63–81%, 2.1–2.4 tokens per round. A round costs ~227–257 ms (`draft`
  + `verify`, ~82–84% of it verify), versus ~121–144 ms for one plain step.
- **Run C's acceptance was broken**: 0% at 210 tokens and 19% at 7.6k
  (depth 0.00 / 0.21; ≈1 token per round, so MTP was pure overhead: 4.96 /
  5.12 t/s, 40–27% **slower** than plain). D at 132k hits 63–81%. C and D
  differ in context (262k vs 132k), bank (1,958 vs 2,160 MB), kv slack (26 vs
  608 MB) **and** build (`d4e2788` vs `7619c36`), so the cause of the low
  acceptance (and of C's crash at 16k) is not isolated. The only code change
  between them (`n_embd_out` sizing) is a no-op for this model
  (`n_embd_out == n_embd == 2048`). The 262k re-run on `7619c36` (section
  *MTP ON at 262,144 context*, run E) completed without a crash and with
  65–78% acceptance, so context size alone is not the cause.
- **Noise**: single sample per case, A→B→D span ~3 h with thermals
  uncontrolled (~30% swing recorded for this device). A's gen at 7.6k and
  32k (7.05 / 6.95) is its low end; A's own range is 6.95–8.24 t/s. Gaps under
  ~5% (all prefill deltas except 210 tokens, B vs A at 16k) are within noise.
- **Not measured**: full bank **and** MTP together; repeats (`--repeats 3`);
  an MTP-OFF run on `7619c36` (A and B are on `d4e2788`, so build and MTP
  are confounded in D vs A, though only the MTP engine path differs between
  the builds).

### Qwen4-35B-A3B MTP ON on 132k context (adaptive read-ahead, quick run on `c72045a`)

Date: 2026-12-23, started at 16:45 local. The run used `scripts/bench.py --contexts 200,8000 --repeats 2 --label quick-b13148-c72045a` and wrote result JSON `20261223-084507`. It was cut short at the user's request: no 16k or 32k cases. There was one client, and the app stayed in the foreground. Every case finished with `finish=length` and `reused=0`.

| setting | value (same as run D unless noted) |
|---|---|
| build | `llamaserver-c72045a`, fork **`b13148`** (adaptive per-layer read-ahead and adaptive MTP depth are new) |
| MTP | **ON**: two-context, max draft 2, `MtpDepthController` ended on depth 2 |
| full expert bank | **OFF** |
| expert cache | 2,160 MB bank + 55 MB draft cache |
| kv slack | 608 MB |
| other settings | context 132,214, batch 1,024, q4_0 KV at 6,336 B/token, prefetch ON with **max 4**, YaRN off, snapshots on disk |

| prompt | prefill s / t/s | gen s / t/s | rounds | hit % | accepted | depth | tok/round | `draft` | `verify` | `draft-gpu` | `verify-gpu` | `wall` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 210 | 5.62 / 37.4 | 14.33 / 8.93 | 62 | 67 | 67 | 1.08 | 2.06 | 15.96 | 190.16 | 14.02 | 10.57 | 231.20 |
| 7,567 | 59.96 / 126.2 | 13.39 / 9.56 | 60 | 75 | 69 | 1.15 | 2.13 | 11.93 | 186.26 | 14.40 | 10.07 | 223.18 |
| 220 | 5.05 / 43.6 | 13.75 / 9.31 | 62 | 67 | 65 | 1.05 | 2.06 | 9.99 | 186.77 | 14.17 | 10.38 | 221.79 |
| 7,991 | 64.16 / 124.5 | 12.95 / 9.88 | 56 | 80 | 71 | 1.27 | 2.29 | 11.33 | 194.01 | 14.63 | 10.86 | 231.25 |

The `draft`, `verify`, `draft-gpu`, `verify-gpu` and `wall` columns are milliseconds per speculative round.

**Medians compared with run D (`7619c36`, one rep):**

| prompt | prefill t/s | gen t/s |
|---|---|---|
| ~200 | 38.8 → 40.5 | 9.40 → 9.1 |
| ~8,000 | 127.1 → 125.4 | 9.41 → 9.7 |

The differences are about 3% in either direction, which is within thermal noise. So neither adaptive read-ahead nor adaptive depth produced a measurable change at max 4.

**Read-ahead, from the fork's `ubatch <= 8` lines (cumulative over the run):**

| measure | value |
|---|---|
| hits / misses | 114,231 / 19,578 |
| hit rate | 85.37% |
| uploaded | 19,363 MiB |
| read ahead | 1,188 |
| read ahead used | **733 (61.7%)** |
| adaptive cap | min 1, mean 3.4, max 4, over 38 layers |

- Read-ahead loaded 6% as many experts as the cache missed, so at most it saved about 3.7% of misses. That is why it does not move generation speed.
- Precision is above the 60% threshold for growing the cap, but the cap is pinned at the app's ceiling of 4. Next: run the same two cases with **Read-ahead max = 16** (measured below).

### Qwen4-35B-A3B MTP ON full sweep on `c72045a` (2026-12-23)

`scripts/bench.py --label sweep-c72045a`, started 12:36 local, one rep,
128 tokens, result `20261223-123612-*.json`. Same config as the quick run above
(build `c72045a`, fork `b13148`, MTP on, full bank off, 2,160 MB + 55 MB draft
bank, kv slack 608 MB, context 132,214, q4_0 6,336 B/token, batch 1,024,
prefetch cap 4, snapshots on disk, YaRN off). One client, app foreground, all
four cases `finish=length`, `reused=0`, path `mtp`, no decode failures or GPU
resets. The load block's `MTP enabled` line was not in the log tail, so engine
classification was `unknown`; every case's `MTP stats:` line confirms `mtp`.

| prompt | prefill s / t/s | gen s / t/s | ms/token | rounds | hit % | accepted | depth | tok/round | `draft` | `verify` | `draft-gpu` | `verify-gpu` | `wall`/round |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 210 | 5.66 / 37.1 | 15.09 / 8.48 | 117.9 | 70 | 77 (54) | 57 | 0.81 | 1.83 | 12.25 | 183.54 | 8.36 | 11.02 | 215.60 |
| 7,567 | 59.30 / 127.6 | 13.74 / 9.31 | 107.3 | 65 | 81 (53) | 64 | 0.98 | 1.97 | 9.37 | 181.16 | 9.72 | 10.77 | 211.41 |
| 15,960 | 122.65 / 130.1 | 13.82 / 9.26 | 108.0 | 58 | 77 (45) | 69 | 1.19 | 2.21 | 13.09 | 199.09 | 14.60 | 10.90 | 238.31 |
| 31,960 | 259.35 / 123.2 | 13.46 / 9.51 | 105.2 | 60 | 70 (42) | 68 | 1.13 | 2.13 | 12.37 | 187.12 | 14.18 | 10.09 | 224.40 |

`draft`, `verify`, `draft-gpu`, `verify-gpu` and `wall` are ms per speculative
round; `emit` 0.02–0.03 and `host` 0.02–0.04 in every case; `sample` 0.35–0.59.

- **Generation is flat at 8.5–9.5 t/s** across 210–31,960 prompt tokens
  (ms/token 105–118), reproducing run D (8.83–9.41) and run E (8.66–8.97).
  Depth is lower than the quick run's 1.05–1.27 (0.81–1.19 here, 1.83
  tokens/round at 210), so the 210-token case is ~5% below D.
- **Prefill is 37.1 / 127.6 / 130.1 / 123.2 t/s** at 210 / 7.6k / 16k / 32k,
  within noise of D (38.8 / 127.1 / 122.8 / 122.4) and E
  (39.0 / 123.9 / 115.9 / 112.9); the 16k point is the best recorded for this
  model so far.
- Single sample, one rep, thermals uncontrolled (~30% swing recorded); not a
  paired A/B. Read-ahead max 16 was not tested (requires an app-side setting
  change).

### Qwen4-35B-A3B MTP ON with Read-ahead max = 16 on `c72045a` (2026-12-23)

Read-ahead max was raised from the default **4** to **16** in the app's Server
settings and the model was reloaded (log: `prefetch on (cap 16)`; adaptive cap
`min 1, mean 6.3–7.5, max 16 over 38 layers`). Same build/config as the quick
run above otherwise. `scripts/bench.py --contexts 200,8000 --repeats 2 --label
readahead-16`, started 12:51 local, result `20261223-125103-*.json`; one client,
app foreground, all cases `finish=length`, `reused=0`, path `mtp`.

| target | prompt | rep | prefill s | prefill t/s | gen s | gen t/s | `draft-gpu` | `verify-gpu` | `wall` |
|---|---|---|---|---|---|---|---|---|---|
| 200 | 210 | 0 | 5.40 | 38.9 | 14.81 | 8.64 | 8.13 | 10.89 | 221.05 |
| 8000 | 7,567 | 0 | 59.54 | 127.1 | 15.02 | 8.52 | 8.19 | 10.90 | 211.51 |
| 200 | 220 | 1 | 5.66 | 38.9 | 14.14 | 9.05 | 8.05 | 10.38 | 199.18 |
| 8000 | 7,991 | 1 | 61.42 | 130.1 | 13.90 | 9.21 | 7.75 | 9.67 | 190.44 |

Medians (n=2): 200 → prefill **38.9 t/s**, gen **8.8 t/s**; 8,000 → prefill
**128.6 t/s**, gen **8.9 t/s**. Versus cap 4 (`b13148` quick run medians
40.5 / 125.4 prefill and 9.1 / 9.7 gen): prefill is within ±3%, generation is
3–8% lower, i.e. cap 16 shows **no measurable gain** and sits inside the
thermal band.

Read-ahead counters (cap 4 from the quick run; cap 16 snapshots taken mid-run,
so compare ratios, not totals):

| measure | cap 4 | cap 16 |
|---|---|---|
| adaptive cap min / mean / max | 1 / 3.4 / 4 | 1 / 6.3–7.5 / **16** |
| read ahead (experts) | 1,188 | 2,107 |
| used / read ahead | 733 (61.7%) | 1,065 (**50.5%**) |
| direct I/O MiB | 126,534.57 | 76,368.22 |
| hits / misses shown | 114,231 / 19,578 (85.37%) | 91,368 / 16,413 (84.77%) |

A larger cap loads more speculative experts at a lower hit precision (61.7% →
50.5%); it still feeds only a few percent of misses, so generation does not
move. Cap 4 stays the default. Not tested: caps 8 and 24, and a fresh paired
cap-4 re-run immediately alongside this one (these two runs are sequential, not
interleaved).

### Qwen4-35B-A3B Large prefill batch 2048 on `c72045a` (2026-12-23)

`scripts/bench.py --contexts 200,8000,16000 --repeats 2 --label
largebatch-2048-mtp`, started 14:12 local, result `20261223-141200-*.json`.
One client, app foreground, all cases `finish=length`, `reused=0`, path `mtp`;
no errors or GPU resets. Engine unchanged from the cap-16 run except **Large
prefill batch (MoE, 2048)** was enabled: `batch 2048`, context 132,214, KV q4_0
6,336 B/token, MTP on, read-ahead max 4, full bank OFF. Because the 2,048
micro-batch raises the compute reserve from 3,800 to 5,600 MiB, the target
device bank drops from 2,160 MB to **945 MB** (14 slots; draft cache still
55 MB, kv slack **24 MB**).

**Measured scheduler buffers on this load** (llama.cpp `sched_reserve` debug
lines, build `c72045a`):

| context | MTL0 + CPU | total |
|---|---|---|
| target batch 2048, 132,214 ctx | 2,144.85 + 211.66 MiB | **2,356.51 MiB** |
| target batch 1024, same ctx | 1,073.69 + 106.78 MiB | 1,180.47 MiB |
| draft batch 64, same ctx | 94.01 + 8.44 MiB | 102.45 MiB |

The old 4,400 MiB 2,048 reserve (3,600 MiB system) was a linear extrapolation
and over-reserved the target by ~2.0 GiB. The constants are now
`targetCompute2048Bytes = 2,600 MiB` and `systemTargetCompute2048Bytes =
2,400 MiB` (draft reserve unchanged at 1,200/1,120 MiB; it still covers the
measured 102.45 MiB draft workspace). With those values the 132,214-context
MTP-on plan keeps `batch 2048`, the **32-slot 2,160 MB target bank** + 55 MB
draft cache, and **608 MB** KV slack — the same memory layout as batch 1024.
Measured on `5544e0e` in the next section: prefill 158.4 t/s at 8k with
generation unchanged at 9.7 t/s.

| prompt | prefill s / t/s | gen s / t/s | ms/token | rounds | hit % | depth | `verify` | `wall`/round |
|---|---|---|---|---|---|---|---|---|
| 210 | 5.48 / 38.3 | 17.35 / 7.38 | 135.5 | 69 | 78 | 0.84 | 229.64 | 251.5 |
| 7,567 | 47.14 / 160.5 | 19.69 / 6.50 | 153.8 | 64 | 79 | 1.00 | 280.77 | 307.6 |
| 15,960 | 104.34 / 153.0 | 15.73 / 8.14 | 122.9 | 53 | 83 | 1.40 | 265.57 | 296.7 |
| 220 | 5.20 / 42.4 | 16.53 / 7.74 | 129.1 | 60 | 73 | 1.12 | 247.20 | 275.6 |
| 8,006 | 55.05 / 145.4 | 16.73 / 7.65 | 130.7 | 70 | 77 | 0.81 | 216.65 | 239.1 |
| 15,965 | 110.18 / 144.9 | 16.62 / 7.70 | 129.8 | 72 | 75 | 0.76 | 209.10 | 230.9 |

Medians (n=2): 200 → prefill **40.3 t/s**, gen **7.6 t/s**; 8,000 → prefill
**153.0 t/s**, gen **7.1 t/s**; 16,000 → prefill **148.9 t/s**, gen **7.9 t/s**.

Compared with the batch-1024 full sweep on the same build/config earlier the
same day (prefill 37.1 / 127.6 / 130.1 t/s; gen 8.48 / 9.31 / 9.26 t/s at
210 / 7,567 / 15,960):

- **Prefill is 9–20% faster**: 8k 127.6 → 153.0 t/s (+20%), 16k 130.1 → 148.9
  t/s (+14%); 210 tokens +9%. Halving the 1,024-token chunk count reduces
  repeated expert streaming.
- **Generation is 10–24% slower**: 8k 9.31 → 7.1 t/s (−24%), 16k 9.26 → 7.9
  t/s (−15%), 210 8.48 → 7.6 t/s (−10%). Cause is visible: target cache
  **2,160 → 945 MB** (32 → 14 slots), hit rate drops to **61.8–62.5%** from
  84.8–86.6% (`misses 66,547` over the 6 cases vs `19,578` over 4), and
  `verify` rises to 209–266 ms/round vs 181–199 ms. Draft-kernel work also
  rises (`draft` 3.4–6.2 ms, `draft-gpu` 7.7–13.8 ms).
- Read-ahead counters (cap 4) show the same thing from the other side:
  precision rises to 68.7–68.9% (used 1,517/2,203 and 2,003/2,915) on the
  much smaller bank, but misses dominate.
- Net for a 128-token reply: prefill + generation wall is 67–72 s at 8k vs
  73 s baseline (+2–9% faster), and 120–127 s at 16k vs 136 s (+7–12% faster);
  break-even against the slower generation is around ~700–1,000 generated
  tokens at 16k. For long generations batch 1024 / 32-slot is better; for
  cold long prompts with short replies 2,048 is better.
- Not measured: MTP off with 2,048 (where the 32-slot bank still fits by the
  plan tests), and interleaved repeats to separate the thermal swing. The
  tightened 2,048 reserve (32-slot bank + MTP on) is measured in the next
  section (*Large prefill batch 2048 with the measured reserve*).

### Qwen4-35B-A3B Large prefill batch 2048 with the measured reserve (`5544e0e`, 2026-12-24)

Date: 2026-12-24, started at 08:40 local. The run used `scripts/bench.py --contexts 200,8000 --repeats 2 --label quick-batch2048-5544e0e` and wrote result JSON `20261224-004028`. It is a short run: no 16k or 32k cases. There was one client, and the app stayed in the foreground. Every case finished with `finish=length`, `reused=0` and path `mtp`, with no errors.

| setting | value |
|---|---|
| build | `llamaserver-5544e0e` (fork `b13148`) |
| Large prefill batch | **ON** (`batch 2048`) |
| MTP | **ON**: max draft 2, adaptive depth |
| full expert bank | **OFF** |
| read-ahead max | 4 |
| context | 132,214 |
| KV | q4_0, 6,336 B/token |

The 2,048 reserve is now measured instead of extrapolated, so the log line reads `batch 2048 [kv slack 608 MB] … device expert cache 2160 MB, device draft expert cache 55 MB`. That is the same 32-slot bank as batch 1,024. On the 14-slot `c72045a` run above it was 945 MB, with 24 MB of slack. `sched_reserve` measured the target at 2,144.85 MTL0 + 211.66 CPU MiB, the same as the 2026-12-23 measurement.

| prompt | prefill s / t/s | gen s / t/s | rounds | hit % | accepted | depth | tok/round | `draft` | `verify` | `draft-gpu` | `verify-gpu` | `wall` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 210 | 5.62 / 37.4 | 14.83 / 8.63 | 73 | 69 | 54 | 0.74 | 1.75 | 11.03 | 173.02 | 8.31 | 10.37 | 203.11 |
| 7,567 | 47.52 / **159.2** | 13.22 / **9.68** | 71 | 78 | 57 | 0.80 | 1.80 | 6.51 | 161.23 | 8.00 | 10.08 | 186.16 |
| 220 | 5.38 / 40.9 | 13.48 / 9.49 | 71 | 73 | 56 | 0.79 | 1.80 | 6.93 | 164.33 | 8.22 | 10.16 | 189.91 |
| 7,991 | 50.71 / **157.6** | 13.13 / **9.75** | 60 | 75 | 67 | 1.12 | 2.13 | 10.97 | 184.27 | 12.92 | 10.08 | 218.82 |

The `draft`, `verify`, `draft-gpu`, `verify-gpu` and `wall` columns are milliseconds per speculative round.

Cache counters at 08:42 (`ubatch <= 8`):

| measure | value |
|---|---|
| hits / misses | 91,600 / 15,034 |
| hit rate | **85.90%** (14-slot run: 61.8–62.5%) |
| read ahead used | 606 of 1,021 (59.4%) |
| adaptive cap | mean 3.2, max 4 |

`MtpDepthController` ran mostly at depth 1 during the first three cases (`d1 213 rd`, `d2 62 rd` by the end), which is why `depth` is below 1 there. It returned to depth 2 for the last case.

**Medians compared with batch 1,024:**

| prompt | batch 1,024 (`c72045a`, quick run, 2026-12-23) | batch 2,048, 14 slots (`c72045a`) | **batch 2,048, 32 slots (`5544e0e`)** |
|---|---|---|---|
| ~200 prefill / gen t/s | 40.5 / 9.1 | 40.3 / 7.6 | **39.1 / 9.1** |
| ~8,000 prefill / gen t/s | 125.4 / 9.7 | 153.0 / 7.1 | **158.4 / 9.7** |
| ~8,000 prefill + 128-token gen wall | 75.2 s | 67–72 s | **62.3 s** |

- **Prefill at 8k is +26%** (125.4 → 158.4 t/s), matching the earlier 2,048 gain.
- **Generation no longer pays for it**: 9.7 t/s at 8k and 9.1 t/s at 200, equal to batch 1,024. The hit rate is back to about 86% because the bank is 32 slots again.
- The end-to-end time for an 8k prompt with a 128-token reply is **17% shorter** (75.2 → 62.3 s). The 200-token case is unchanged, within noise.
- n=2 per target, one session, thermals not controlled. Not measured: 16k and 32k prompts, 262,144 context with batch 2,048 (the reserve is only 243.5 MiB above the 132k measurement), and MTP off with batch 2,048.

### Expert slot reuse: offline replay of device routes (2026-12-24)

**Keep the original ClassLRU default.** These are simulated demand uploads, not
flash reads, app throughput or a live read-ahead comparison. Fork `3f6ce7255`:
`python scripts/moe-cache-tune.py --compare-policies 2160.64453125 trace.mct ...`.
Each file starts cold. No CPU share, no read-ahead, no draft traffic. The
32-slot **budget** is 2,265,600,000 bytes. The 200K device log at 09:10:28
shows **1,365 physical slots over 24 iq2_s layers and 910 over 16 iq3_xxs
layers**, not 32 per layer. The separate one-layer q4_K draft bank has 32.

| Qwen4-35B-A3B routes | routed tokens | default MiB/token | refresh class at eviction | stronger frequency protection |
|---|---:|---:|---:|---:|
| 200K run prefix (screening) | 1,002 | 30.551 | 30.679 (+0.42%) | 29.837 (-2.33%) |
| 12 other captures | 15,365 | 50.473 | 50.578 (+0.21%) | 50.916 (+0.88%) |
| All, weighted by token count | 16,367 | 49.253 | 49.360 (+0.22%) | 49.626 (+0.76%) |

Source: `20261224-011027-0000` from the `9f977e1` 200K run below (MTP on,
batch 2048, **full expert bank OFF**, read-ahead max 4 at capture). Only the
first 1,477,296 bytes through the last complete 40-layer round were replayed;
the live file ended mid-record. Other complete, nonempty `20261223` traces:
`121322-0000`, `125041-0000`, `141120-0000`, `145617-0000` through `0008`.
These are not 13 independent workloads. MCT1 does not identify topic changes,
record prediction logits or equate routed tokens with emitted tokens.

Native planner `9a6d39038` matched Python upload bytes on all 13 files for
baseline and stronger protection (`age / 2^(1.5 * class)`): 32,794 vs 32,030
misses on the 200K prefix, 850,340 vs 856,771 over 3,766,758 distinct
layer/ubatch demands overall. Live decay lost on 12/13 files and stays
replay-only. Stronger protection won on 5/13 and is opt-in only.

**Next, unmeasured:** build with fork `9a6d39038` or later, leave
`LLAMA_MOE_CACHE_FAVOR_HOT` off, and pair the same prompts on the phone with
`LLAMA_MOE_CACHE_PREFETCH_GUARD=0` vs `1` and adaptive read-ahead enabled.
Compare demand misses, read-ahead used/checked, uploaded bytes per emitted
token and generation t/s. The installed `b13148` cannot run this comparison.

### Qwen4-35B-A3B 200K context (204,800) with batch 2048 and 32 slots (`9f977e1`, 2026-12-24)

Date: 2026-12-24, started at 09:11 local. The run used `scripts/bench.py --contexts 200,8000,32000 --repeats 2 --label ctx200k-b2048-mtp-32slot` and wrote result JSON `20261224-011141`. There was one client, and the app stayed in the foreground. Every case finished with `finish=length`, `reused=0` and path `mtp`, with no errors or crash. It is the first run with the new 128K/200K context picker set to **200K**.

| setting | value |
|---|---|
| build | `llamaserver-9f977e1` (fork `b13148`) |
| context | **204,800 (200K)** |
| Large prefill batch | **ON** (`batch 2048`) |
| MTP | **ON**: max draft 2, adaptive depth |
| device expert cache | **ON**: 2,160 MB = **32 slots**, plus a 55 MB draft cache |
| full expert bank | **OFF** |
| read-ahead | ON, max 4 |
| KV | q4_0, 6,336 B/token |
| kv slack | **170 MB** (the planner predicts 170.1 MiB; 608 MB at 132k) |
| YaRN | off |

**Compute buffers measured at 200K** (`sched_reserve`) compared with 132k:

| buffer | 132,214 | 204,800 | Δ |
|---|---|---|---|
| target MTL0 (n_tokens 2048) | 2,144.85 | 2,146.23 | +1.4 |
| target CPU | 211.66 | 283.45 | +71.8 |
| draft MTL0 + CPU (n_tokens 64) | 102.45 | 141.61 + 11.69 = 153.30 | +50.9 |
| **total, MiB** | 2,458.96 | **2,582.98** | **+124 (~1.8 KB per context token)** |

The reserve is 3,800 MiB, so about **1,217 MiB stays unused at 200K**. The context-dependent compute is much smaller than the QSA-mask estimate (about 4 KB per token for each mask), and the Metal buffer is almost flat. Extrapolated to the planner's 32-slot limit (232,704 tokens), the growth is only about +50 MiB. Memory is not the risk at 200K.

| prompt | prefill s / t/s | gen s / t/s | rounds | hit % | accepted | depth | tok/round | `draft` | `verify` | `draft-gpu` | `verify-gpu` | `wall` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 210 | 6.18 / 34.0 | 14.50 / 8.83 | 69 | 78 | 58 | 0.84 | 1.86 | 11.99 | 179.31 | 8.51 | 10.09 | 210.11 |
| 7,567 | 49.72 / **152.2** | 12.73 / **10.05** | 75 | 65 | 53 | 0.71 | 1.71 | 10.74 | 140.72 | 8.70 | 9.48 | 169.74 |
| 31,896 | 240.61 / **132.6** | 15.34 / 8.34 | 63 | 68 | 65 | 1.03 | 2.03 | 30.44 | 188.44 | 14.33 | 9.86 | 243.51 |
| 220 | 8.45 / 26.0 | 10.72 / 11.94 | 59 | 72 | 68 | 1.15 | 2.17 | 10.58 | 147.58 | 15.28 | 8.08 | 181.71 |
| 8,013 | 59.67 / 134.3 | 13.16 / 9.72 | 71 | 74 | 56 | 0.79 | 1.80 | 7.75 | 158.21 | 9.55 | 9.50 | 185.40 |
| 31,909 | 227.77 / **140.1** | 14.28 / 8.97 | 63 | 77 | 64 | 1.02 | 2.03 | 13.36 | 190.15 | 11.94 | 10.58 | 226.62 |

The `draft`, `verify`, `draft-gpu`, `verify-gpu` and `wall` columns are milliseconds per speculative round.

Expert cache counters (`ubatch <= 8`):

| measure | value |
|---|---|
| hits / misses at 09:18 | 151,962 / 25,175 |
| hit rate | **85.79%** (84.63% at 09:17) |
| read ahead used | 883 of 1,494 (59.1%) |
| adaptive cap | mean 3.1, max 4 |

**Medians compared with earlier runs:**

| prompt | 132k, batch 1,024 (run D, `7619c36`, n=1) | 132k, batch 2,048 (`5544e0e`) | **200K, batch 2,048 (`9f977e1`)** | 262k, batch 1,024, 29 slots (run E, n=1) |
|---|---|---|---|---|
| ~200 prefill / gen t/s | 38.8 / 9.40 | 39.1 / 9.1 | **30.0 / 10.4** | 39.0 / 8.87 |
| ~8,000 prefill / gen t/s | 127.1 / 9.41 | 158.4 / 9.7 | **143.2 / 9.9** | 123.9 / 8.97 |
| ~32,000 prefill / gen t/s | 122.4 / 9.33 | — | **136.3 / 8.7** | 112.9 / 8.66 |
| ~8,000 prefill + 128-token gen wall | — | 62.3 s | **67.7 s** (62.5 / 72.9) | — |

- **200K runs stable with all 32 slots.** It held the same hit rate as 132k (about 86%), and all 6 cases completed.
- **Generation is unchanged** from 132k: 9.9 t/s at 8k and 8.7 t/s at 32k, within noise. 32k is 9.3 t/s at 132k batch 1,024 and 8.66 t/s at 262k with 29 slots.
- **Prefill at 32k is 136 t/s**, +11% over run D (batch 1,024 at 132k) and +21% over run E (262k).
- **Prefill at 8k is 143 t/s, 10% below the 132k batch-2,048 run.** The two repeats spread widely (152 and 134), and the 200-token cases spread 34 vs 26 t/s. That suggests thermal or noise effects rather than a context cost; it was not paired A/B.
- n=2 per target, one session, thermals not controlled. Not measured: a prompt longer than 32k at 200K, and MTP off at 200K.

### Qwen4-35B-A3B MTP ON at 262,144 context: re-run on `7619c36` (2026-12-23)

Same configuration as run C above (which crashed), now on build `7619c36`:
`scripts/bench.py --label mtp-262k-7619c36`, started 14:11 local, result
`20261223-061146-*.json`, one rep, one client. **All four cases finished**,
`finish=length`, `reused=0`, no errors or GPU resets. Call this run **E**.

| | |
|---|---|
| build | `llamaserver-7619c36` |
| context | **262,144** (requested 262,144) |
| KV | q4_0, 6,336 B/token (5,760 target + 576 draft nextn) |
| MTP | **ON**: two-context, max draft 2, output slots 3, draft batch 64 |
| full expert bank | **OFF**: 1,958 MB Metal bank + 55 MB draft cache (32 slots/nextn layer), holding back 2,269 MB |
| kv slack | **26 MB** |
| unchanged | batch 1,024, prefetch ON (cap 4), snapshots on disk, YaRN off |

| prompt | prefill s | prefill t/s | gen s | gen t/s | ms/token | rounds | hit % | accepted | depth | tok/round | `draft` | `verify` | `draft-gpu` | `verify-gpu` | `sample` | `wall`/round |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 210 | 5.38 | 39.0 | 14.42 | 8.87 | 112.7 | 57 | 78 (45) | 70 | 1.23 | 2.25 | 15.66 | 211.01 | 14.73 | 11.21 | 0.43 | 253.06 |
| 7,567 | 61.06 | 123.9 | 14.26 | 8.97 | 111.4 | 61 | 65 (40) | 66 | 1.08 | 2.10 | 11.34 | 196.78 | 14.88 | 10.39 | 0.39 | 233.83 |
| 15,960 | 137.66 | 115.9 | 14.34 | 8.93 | 112.0 | 58 | 72 (42) | 70 | 1.21 | 2.21 | 14.19 | 206.17 | 15.29 | 10.94 | 0.50 | 247.15 |
| 31,960 | 283.02 | 112.9 | 14.78 | 8.66 | 115.5 | 62 | 70 (44) | 65 | 1.05 | 2.06 | 12.80 | 200.49 | 14.61 | 10.02 | 0.45 | 238.40 |

(`hit %` = rounds with ≥1 accepted draft / rounds, count in brackets; every
round attempted a draft, `no_draft` = 0.)

Comparison (gen t/s, prefill t/s; A = MTP off / bank off at 132k, D = MTP on
at 132k, E = MTP on at 262k):

| prompt | gen A | gen D | gen E | E vs A | E vs D | prefill A | prefill D | prefill E | E vs A | E vs D |
|---|---|---|---|---|---|---|---|---|---|---|
| 210 | 8.24 | 9.40 | 8.87 | +8% | −6% | 39.7 | 38.8 | 39.0 | −2% | +1% |
| 7,567 | 7.05 | 9.41 | 8.97 | +27% | −5% | 134.4 | 127.1 | 123.9 | −8% | −3% |
| 15,960 | 7.99 | 8.83 | 8.93 | +12% | +1% | 130.3 | 122.8 | 115.9 | −11% | −6% |
| 31,960 | 6.95 | 9.33 | 8.66 | +25% | −7% | 129.5 | 122.4 | 112.9 | −13% | −8% |
| mean | 7.56 | 9.24 | 8.86 | **+17%** | −4% | | | | | |

- **The crash did not reproduce**, with the same context, bank, draft cache
  and 26 MB kv slack as run C. The change between C and E is the build
  (`d4e2788` → `7619c36`); the only code change is `n_embd_out` row sizing,
  which is a no-op for this model (`n_embd_out == n_embd == 2048`). So either
  that change is not what mattered (e.g. other differences in the build, or
  the crash is intermittent) or the crash needs a trigger this run did not
  hit. **Not root-caused.** Run C's acceptance was 0% / 19% (depth 0.00 /
  0.21); E's is 65–78% (depth 1.05–1.23), the same as D at 132k.
- **262k costs ~4% generation and 3–8% prefill versus 132k** (E vs D), growing
  with prompt length: prefill 112.9 t/s at 32k versus 122.4. The generation
  gap is within the ~5% noise band except at 32k (−7%). The 262k context is
  otherwise usable: E is still +17% mean generation over the plain 132k
  baseline A.
- **Same caveat as before:** one sample per case, runs ~3 h apart from A,
  thermals uncontrolled (~30% swing recorded). Repeat with `--repeats 3`
  before quoting the 262k-vs-132k deltas.

### KV cache and prefix reuse

Reuse works, including across the periodic context recreate:

| time | prompt | restored | **new decoded** |
|---|---|---|---|
| 12:23:39 | 26,049 | 23,692 | 2,357 |
| 12:25:01 | 38,239 | 35,067 | 3,172 |
| 12:26:20 | 47,032 | 44,354 | 2,678 |
| 12:55:44 | 48,131 | 48,065 | **66** |
| 12:57:28 (after recreate at 12:55:57) | 48,450 | 48,337 | **113** |

The delta is exactly the new turn's content (a 3,307-token delta *is* a 250-line
file read). Without recreate survival, the 12:57:28 turn would have re-decoded
48,450 tokens — ~2.7 minutes at the measured 302 t/s — instead of 3.1 s.

Mechanism: Qwen3.5 is hybrid, `can_shift=false`, so `llama_memory_seq_rm` cannot
trim a suffix; reuse goes through a serialized sequence-state blob
(`savePromptSnapshot`/`restorePromptSnapshot` →
`llama_state_seq_save_file`/`load_file`), held
across the recreate by `ReuseSurvival`.

### Snapshot cost (per turn)

Measured 2026-11-14 on build `ac4133e`, 4B hybrid Q4_K_M, with a paired
on-device A/B: one turn extends the prompt by a fixed chunk (live cache reused,
save skipped) and the next repeats the prompt verbatim (snapshot restored, chunk
re-decoded, new snapshot written). Both decode the same number of tokens, and
`prefill=` includes the save but not the restore, so the delta is the save.

| context | snapshot blob | save (S − L median) |
|---|---|---|
| ~2k tokens | 71.5 MB | +0.01 s (n=6, noise) |
| ~8k tokens | ~127 MB | +0.01 s (n=3) |
| ~16k tokens | 196.9 MB | +0.11 s (n=4) |
| ~24k tokens | 289.5 MB | +0.23 s (n=4) |

The blob is linear at **~9.24 KB/token + ~53 MB** on this model.

**Live reuse only fires for append-only prompts.** On `/v1/completions` a
strict extension logs `KV live cache reused fully` + `KV snapshot save skipped`
and prefill drops to 0.08–0.11 s with no disk I/O. A chat turn can never take
that path: the hybrid snapshot is the *stable prefix*, ending before the
trailing assistant primer (`stablePrefixLength`). The next prompt replaces those
~7 primer tokens with the replayed assistant message, so the live cache diverges
at the primer boundary and is not a whole prefix (measured: snapshot 1610,
prompt 1617, next prompt 1656, restore 1610). This is structural, not a bug.

**Per-turn save is still the right policy for chat.** The alternative — save
only on recreate — leaves the tail growing for up to 10 generations. Measured at
24k, an extra 189 tail tokens costs **+0.49 s** (2.6 ms/token), so a 10-turn
window would average 0.4 s/turn (27-token growth) to 0.7 s/turn (50-token
growth) of re-decode, against 0.23 s to save every turn. The save-skip therefore
helps append-only clients only; for chat the previous blob is the fallback and
the per-turn write is the cheaper option. The earlier ~1.2 s / 664–897 MB figure
was for the q8_0 KV config (≈17 KB/token); this q4_0 build moves ≈9.2 KB/token
and saves in 0.01–0.23 s over 2k–24k.

**Hybrid bounds fix (confirmed 2026-11-14):** on the deployed 4B hybrid model
`seq_pos_min` is the *recurrent* tail (`posMin ≈ posMax`), not 0, so every
generation used to clear the target cache. The publish/live-reuse guards now
ignore `posMin` when `n_swa == 0` (full attention), where only the end bound
(`posMax + 1 == resident`) is meaningful; a hybrid model with a sliding window
keeps the strict guard. Truncated generations also do one trim instead of two
(the recurrent rollback is single-use). On device this restored target
preservation (`KV preserved across MTP generation … seq_pos_max …`); as above,
that is necessary for append-only live reuse but does not change the chat path.

### 262,144 context: what it costs

The model's GGUF window is 262,144, and the YaRN factor is derived from the
context being built (×4 at 131,072, ×8 at 262,144) — see `docs/MEMORY.md`.

Measured on device:

| config | result |
|---|---|
| q8_0, MTP on (build `e192d3e`) | clamped to **160,512** by the memory budget |
| q4_0, MTP off (build `f6793a4`) | **loads at 262,144**, YaRN off |

KV at the full window: **4,352 MiB** for q8_0 (17,408 B/token) and **2,304 MiB**
for q4_0 (9,216 B/token charged). Coherence at 256K is unmeasured (open
question 5), and a snapshot write (when the save policy runs) extrapolates from
the measured 9.24 KB/token + 53 MB to **~2.5 GB at the full window** — measure
both before using the long end in anger.

## Stability: a GPU reset invalidates a run

Both A/B runs hit `kIOGPUCommandBufferCallbackErrorInnocentVictim` (the GPU was
reset by something outside the process). `DecodeRetry` retried once; one run
recovered, the other did not — so the MTP-on run stopped at 44k while the off
run completed to 53k. The fault is environmental, not config-specific. Memory
was tight throughout: rss 5.3–5.6 GB against the 6 GiB per-process ceiling
(`docs/MEMORY.md`), climbing across the run.

Recognise it in a log by `llama_decode failed — recreating context to recover`
followed by `ggml_metal_graph_compute: backend is in error state … recreate the
backend to recover` and `llama_decode: failed to decode, ret = -3`. Two
consequences: a run containing one is not a measurement, and after a
*persistent* fault the engine answers 500 to every request until the app is
restarted — the recovery rebuilds the `llama_context` while llama.cpp asks for
the **backend** (`llama_backend_free`/`llama_backend_init` are exported by the
vendored framework but unused).

Note also that a failed non-streaming generation logs nothing in
`llamaserver.log` (only `generation OK` prints on success), so the request line
just stops; the evidence lives in the inference file's error lines.

## Claims the logs disprove

These were stated by an agent that read the code but did not measure. Each is
contradicted by the device's own logs — treat this section as the corrective
record.

| Claim | Reality |
|---|---|
| "Hybrid models **cannot reuse KV** — `llama_memory_clear` wipes the cache, forcing full prompt re-decode" | False. Reuse is the normal path: `KV snapshot restored (48337 tokens, prompt 48450); decoding 113 new`. What's unavailable is the *cheap* `seq_rm` suffix trim; the snapshot replaces it. `llama_memory_clear(_, false)` runs on the fallback/recreate paths, not per request. |
| "Token limit **wastes 1 decode** per step — the last token is decoded but never sampled" | False, backwards. The generation loop breaks *before* the useless decode (`if generated >= limit { break }`). |
| "MTP is **slower** (2 decode cycles per output token)" | False, measured. A paired A/B (see above) puts depth 1 at **+6–11% generation** at 9k–35k context with byte-identical output; the draft pass is ~11 ms/round against a flat 2.03 tokens/round. |
| "**Cannot be improved** without changing the serial decode+sample model" | False. The measured bottlenecks — KV bytes per token, snapshot round-trip, delta re-decode — are all addressable without touching the decode loop. |
| "Serial queue / async GPU + CPU sample per token" are the bottleneck | True as facts, but not the bottleneck here: CPU time is ~3 ms/round vs 95–150 ms of GPU verify wait. |

## Open questions / next measurements

1. ~~**MTP on/off at long context**~~ — **answered** 2026-10-18 (depth 1:
   +6–11% generation at 9k–35k, ~9% slower prefill) and **2026-10-20** (depth 2:
   +1.6–4.8% at 48–14k prompt tokens, −2.5% at 21k). The 44k–53k end is still
   one-sided: the depth-1 MTP-on run died of a GPU reset there.
2. **KV q4_0** — this model qualifies (`head_dim 256 % 32 == 0`, flash-attn
   forced). Halves the KV (843 MB → ~466 MB at 48k) and the snapshot; measure
   the t/s gain and the quality cost.
3. ~~**Snapshot round-trip removal**~~ — **answered** 2026-11-14 (build
   `ac4133e`). Live-cache reuse fires only when the whole live cache is a prefix:
   append-only `/v1/completions` (`KV live cache reused fully` + `KV snapshot
   save skipped`, prefill 0.08–0.11 s, no I/O). A chat replay replaces the
   assistant primer, so its live cache is never a whole prefix and the snapshot
   is restored every turn. Per-turn save costs 0.01 s at 8k, 0.11 s at 16k,
   0.23 s at 24k (blob 9.24 KB/token + 53 MB); save-on-recreate would instead
   re-decode an average 0.4–0.7 s/turn of accumulated tail (measured 2.6 ms per
   tail token at 24k), so the per-turn save stays. See "Snapshot cost".
4. **Is the verify pass bandwidth-bound or compute-bound?** ~3.3 GB of traffic
   per 164 ms round ≈ 20 GB/s — far below the SoC's peak, so attention compute
   or kernel overhead is likely involved. Needs a profiler.
5. **Is 262,144 coherent?** Loading it is answered: q4_0 reaches 262,144
   (measured). Still open: compare output against the ×4/131,072 config on the
   same long prompt, and measure snapshot size/time at the top of the range.
6. **9B MTP-on config and a batch-controlled A/B.** The 2026-11-15 MTP-on run
   has verified throughput and `path=mtp` lines, but its load block was lost to
   a logging freeze, so its exact context/batch are open; the MTP-off reload
   used batch 512 at 159,488 context. Reload with MTP on to capture the block,
   then repeat both configs at one batch size with identical prompts.

## Log-line semantics

- `KV snapshot restored (R tokens, prompt P); decoding P-R new` — prefix reuse applied.
- `generated N tokens (prefill=<s>s <t/s>t/s (X of Y, Z reused), gen=…, …t/min, finish=…, cache now N) preview='…'`
  - `prefill` seconds = `[genStart, prefillEnd]`: the prompt decode (including the MTP draft-context mirror) **plus the snapshot save**, excluding the snapshot restore.
  - `prefill` t/s = **decoded** tokens (`X`) / seconds. Before 2026-10-18 this divided the full prompt length and printed impossible rates (e.g. `33116.58t/s`); any log captured before that build must be re-derived by hand.
  - `gen` = first sampled token → generation end, so it excludes the prompt tail.
- `MTP stats: … ; draft <ms>/rd + verify <ms>/rd + sample <ms>/rd; draft-gpu … + verify-gpu … + emit … + host … = wall …` — per-round phase averages. Keep the part before `;` unchanged (parsers match it).
- `plain stats: emitted=N; gpu-wait … + sample … + host … = wall … (N steps); decode … + emit … + other …` — the non-MTP path. The prefix before `;` is unchanged from earlier builds; `decode` is `llama_decode` call time, `emit` is `consumeToken`/stream output, and `other` is the rest of `host`.
