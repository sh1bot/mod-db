# Transcription pipeline: decision tests

Experiments needed to settle the open design decisions for
frequency-mismatch-robust transcription, in dependency order.
Each test states the decision it settles, the protocol, the
metrics, and the criterion. Record outcomes in the decision log
at the end; a test is done when its decision is recorded, not
when it has merely been run.

Current settled design (not under test): transcribe everything
at nominal rate, VAD off by default, `no_speech_prob` as the
search-time speech filter, provenance (`vad`/`temperature`/
`beam_size`) on every transcript row, legacy rows NULL.

External cross-reference caveat (2026-12-14): Mod Sample
Master's transcripts are consistent with feeding raw sample
bytes to Whisper as if already 16 kHz (equivalent factor
16000/8287 ≈ 1.93 against nominal-rate transcription) —
exact on the Afrikan Buzz variant intended at 2.25×, garbage
on yoafrica's beganafrica intended at 0.63×. Their index is
therefore evidence for high-rate speech only; absence there
says nothing about low-rate speech, and it must not be used
as a negative label when calibrating triggers (test 4) or
assembling evaluation sets (tests 3/5).

Prerequisites for tests 1–2 and 4: pull the latest snapshot,
open the DB once with the new code to migrate it, count legacy
rows (`WHERE vad IS NULL`), decide legacy empties (delete before
restart vs targeted redo afterwards), and run the crash test in
restart configuration:
`both --db mods.db --limit 100 --temperature 0`.

## 1. Turbo rate-sweep confirmation (beganafrica)

- **Decision:** does the Whisper-small result hold on
  large-v3-turbo — exact transcript 0.4×–0.8×, best
  `no_speech_prob` at the module rate 0.63×, VAD off?
  Gates the restart configuration and the grid factor range.
- **Protocol (GPU machine):**
  ```
  python3 mod-sample-db.py rate-sweep --db mods.db --sha b6cd64e7 \
      --factors 1.25,1,0.9,0.8,0.63,0.5,0.4,0.33 --temperature 0
  ```
  Optionally repeat with `--vad` to confirm VAD still breaks
  0.5×/0.4× on turbo.
- **Metrics:** text and `no_speech_prob` per factor.
- **Criterion:** exact text over a contiguous factor range
  containing 0.63, nsp minimum inside it, nsp clearly separated
  from garbled factors (small-model separation was 0.03–0.105
  correct vs 0.26–0.58 garbled). If turbo's range is much wider
  upward, the grid needs fewer downward factors; if narrower,
  spacing tightens.
- **Cost:** minutes.

## 2. Temperature A/B (ladder vs 0, VAD off)

- **Decision:** restart configuration, and whether
  `--temperature 0` becomes the default. The 5.3 samples/s /
  ~59h estimate was measured VAD-on with the ladder; VAD-off
  exposes all non-speech to the ladder.
- **Protocol (GPU machine, DB copies so the real DB is
  untouched; `transcribe` only, so classify cannot confound):**
  ```
  sqlite3 mods.db ".backup ab-ladder.db"
  sqlite3 mods.db ".backup ab-temp0.db"
  python3 mod-sample-db.py transcribe --db ab-ladder.db --limit 1000
  python3 mod-sample-db.py transcribe --db ab-temp0.db --limit 1000 \
      --temperature 0
  ```
  Compare wall time, then transcript differences:
  ```sql
  ATTACH 'ab-temp0.db' AS b;
  SELECT COUNT(*) AS compared, SUM(a.text <> b.text) AS text_differs,
         SUM(a.text = '' AND b.text <> '') AS ladder_empty_only,
         SUM(b.text = '' AND a.text <> '') AS temp0_empty_only
  FROM transcripts a JOIN b.transcripts b ON b.sample_sha = a.sample_sha
  WHERE a.vad = 0 AND a.temperature IS NULL AND b.temperature = 0;
  ```
- **Caveats:** the `--limit` slice is the next modules
  alphabetically (a cluster, not a representative sample) — the
  paired comparison and wall-time ratio are valid, absolute
  samples/s does not extrapolate. Second arm runs warm-cache;
  rerun reversed only if the ratio is close.
- **Criterion:** if temperature 0 is materially faster and
  text differences are confined to high-nsp rows, restart with
  it and consider making it the default. If the ladder rescues
  real speech (low-nsp text the greedy pass misses), keep the
  ladder and pay for it.
- **Cost:** 2×1000 samples plus two DB copies of disk.

## 3. Packed grid vs independent grid

- **Decision:** is packed-grid rescue (rate variants
  concatenated into one 30s window, single decode) trustworthy
  alone, or does every packed transcript need independent
  confirmation? Repeat-counting is already ruled out (decoder
  collapses repeats); joint rescue is the mechanism under test.
- **Protocol:** assemble known speech samples whose intended
  rate is off nominal (beganafrica plus any found by test 5),
  and non-speech controls (instruments, loops, silence-ish).
  Include an upward-rate case (Afrikan Buzz slot 26, intended
  2.25×, exact at 1.5×–2.5× on small) alongside beganafrica
  (0.63×): the grid under test must span both directions,
  roughly 0.4×–2.5×, not the downward-only 0.8/0.63/0.5/0.4
  originally sketched. For each: (a) independent grid,
  temperature 0, VAD off; (b) same variants packed with 0.5s
  silence separators, one decode. Sandbox-feasible with
  Whisper small; confirm the winner on turbo.
- **Metrics:** packed text vs independent consensus text;
  packed window nsp vs best independent nsp (dilution was
  0.148 vs 0.030 on beganafrica); hallucinated text rate on
  non-speech packs; wall time per sample both ways.
- **Criterion:** packed accepted alone if it matches consensus
  on speech and stays empty/high-nsp on controls. If packed
  hallucinates on controls or dilutes nsp past usefulness,
  packed becomes a screen and independent runs confirm.
- **Cost:** an afternoon of scripting; minutes of model time
  per sample set.

## 4. Rescue-trigger calibration

- **Decision:** rescue-pass trigger thresholds and size.
  Candidate trigger: first-pass failure (empty or nsp above
  threshold) plus independent speech evidence (PANNs speech
  label above threshold, or meaningful multi-file name).
- **Protocol:** after the first few thousand restart rows,
  query nsp distribution, text-bearing fraction, PANNs
  `%speech%` label scores against transcript outcome, and
  name attestation against outcome. Spot-check transcripts
  near candidate thresholds by ear.
- **Metrics:** note correct-rate nsp varies widely by sample
  (0.030 beganafrica vs 0.306 Afrikan Buzz variant, small
  model) — thresholds fitted to clean samples will miss
  backed/reverbed speech. Fraction `f` of samples triggered (rescue cost
  multiplier), trigger precision (fraction triggered that are
  really speech), miss rate below threshold.
- **Criterion:** thresholds where precision is high enough that
  rescue cost stays bounded (packed: ~1 extra window per
  triggered sample) and spot-checks find little real speech
  below the trigger.
- **Cost:** queries plus listening; needs restart rows first.

## 5. Grid coverage (factor range and spacing)

- **Decision:** grid factors — range and spacing. Whether an
  upward factor is needed is settled: the same spoken line
  exists intended at 0.63× (yoafrica beganafrica, exact
  0.4×–0.8×) and at 2.25× (Afrikan Buzz slot 26, exact
  1.5×–2.5×), so the grid must span roughly 0.4×–2.5×.
  Open: how common each tail is, exact spacing (thirds of an
  octave over that span is ~9 factors; packed-window duration
  is dominated by the downward variants, upward ones are
  short), and whether pattern periods can prune the grid
  per sample.
- **Protocol:** find speech samples with pattern-period
  evidence of intended rate (played period vs nominal 428),
  across modules; rate-sweep each; record intended factor vs
  exact-transcript factor range, in both tails.
- **Metrics:** distribution of intended factors including
  both tails (not lumped above 1.26×); width of the exact
  range per sample; whether thirds-of-an-octave spacing
  always lands a factor inside the exact range.
- **Criterion:** grid covers the observed intended-factor
  distribution with at least one factor in each sample's exact
  range, at a factor count the packed window (test 3) or the
  independent-confirmation budget can afford; prune by
  pattern-period prior if the full grid is too wide.
- **Cost:** pattern analysis scripting plus sweeps; also the
  feasibility probe for pattern-period aggregation as a
  grid replacement.

## 6. Beam width (1 vs 5)

- **Decision:** beam size for first pass and rescue pass.
- **Protocol:** paired slice like test 2, `--beam-size 1` vs
  default 5, temperature 0, VAD off; include known speech so
  accuracy is measurable, not just speed.
- **Metrics:** wall-time ratio; text differences on
  low-nsp rows; nsp shift.
- **Criterion:** beam 1 adopted where text differences are
  confined to high-nsp rows.
- **Cost:** 2× slice; can piggyback on test 2's DB copies.

## 7. Reversed-pair threshold

- **Decision:** reversed-aware grouping design (separate
  `reversed_pairs` table is the current lean) and cosine
  threshold 0.92 vs 0.98.
- **Protocol:** forward-vs-reversed fingerprint pass over a
  sample of the DB (stored fingerprints suffice, reversed
  comparison is `fp[::-1]`); inspect pairs in the 0.92–0.98
  band by ear/waveform, especially symmetric pads and loops.
- **Metrics:** pair counts per band; false-positive rate in
  0.92–0.98; known true pair (beganafrica slots 1/14) scores
  ~1.0.
- **Criterion:** threshold where inspected pairs are
  overwhelmingly true reversals; if 0.92–0.98 is mostly
  symmetric-loop noise, use 0.98 and accept missing
  resampled reversed variants.
- **Cost:** one LSH pass over a subset; listening.

## 8. Name-hint leakage

- **Decision:** whether a hinted retry (`initial_prompt`/
  `hotwords` from multi-file-attested sample names) is safe
  for speech-like failures, or manufactures name-confirming
  transcripts.
- **Protocol:** take non-speech samples with meaningful
  attested names and speech samples with attested names;
  transcribe hinted vs unhinted, temperature 0, VAD off.
- **Metrics:** hint-echo rate on non-speech (transcript
  matching the name), nsp of echoes vs real transcripts,
  rescue rate on speech.
- **Criterion:** hinted retry adopted only if echoes are rare
  or carry nsp high enough to filter, and stored flagged as
  hinted either way.
- **Cost:** small sample set; needs name attestation data
  (`names` output) joined to samples.

## Decision log

| Test | Date | Outcome | Decision |
|------|------|---------|----------|
| 1. Turbo rate-sweep | | | |
| 2. Temperature A/B | | | |
| 3. Packed vs independent | 2026-12-14 (small, sandbox) | Packed exact ×4 repeats on beganafrica (nsp 0.112 vs 0.030 best indep, 5.7s vs 21.6s); packed hallucinated on snare control ("BOOM!" ×4, nsp 0.652) and reversed speech (Arabic script, nsp 0.188) | Packed is a screen, not standalone: needs independent confirmation, stricter nsp threshold, or repeat-text requirement |
| 4. Trigger calibration | | | |
| 5. Grid coverage | 2026-12-14 (partial, small, sandbox) | Same line intended at 0.63× (yoafrica, exact 0.4×–0.8×, best nsp 0.030) and 2.25× (Afrikan Buzz slot 26, exact 1.5×–2.5×, best nsp 0.306); raw-as-16kHz (factor ≈1.93) exact on Buzz, garbage on yoafrica | Upward factors required; grid spans ~0.4×–2.5×. Distribution/spacing still to measure on GPU machine (test 5 proper) |
| 6. Beam width | | | |
| 7. Reversed threshold | 2026-12-14 (sandbox, 317 samples) | 1 pair ≥0.98 (beganafrica fwd/rev 1.0000), zero pairs 0.92–0.98 and 0.85–0.92; 4 time-symmetric samples | 0.92 threshold provisionally safe; validate on larger subset |
| 8. Name-hint leakage | 2026-12-14 (small, sandbox) | No echo on control (nsp 0.92→0.80 with hint); correct hint rescued garbled rate (exact, nsp 0.141); wrong hint no effect on good speech (exact, nsp 0.006) | Hinted retry viable, rows flagged hinted; watch control nsp inflation; confirm on larger set |
