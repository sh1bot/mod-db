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
  For each: (a) independent grid 0.8/0.63/0.5/0.4,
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
- **Metrics:** fraction `f` of samples triggered (rescue cost
  multiplier), trigger precision (fraction triggered that are
  really speech), miss rate below threshold.
- **Criterion:** thresholds where precision is high enough that
  rescue cost stays bounded (packed: ~1 extra window per
  triggered sample) and spot-checks find little real speech
  below the trigger.
- **Cost:** queries plus listening; needs restart rows first.

## 5. Grid coverage (factor range and spacing)

- **Decision:** grid factors — range, spacing, and whether an
  upward factor (>1) is needed. Beganafrica needed 0.4×–0.8×;
  one sample is not a distribution.
- **Protocol:** find speech samples with pattern-period
  evidence of intended rate (played period vs nominal 428),
  across modules; rate-sweep each; record intended factor vs
  exact-transcript factor range. Include samples played above
  nominal if any exist.
- **Metrics:** distribution of intended factors; width of the
  exact range per sample; whether 0.8/0.63/0.5/0.4 spacing
  (roughly thirds of an octave) always lands a factor inside
  the exact range.
- **Criterion:** grid covers the observed intended-factor
  distribution with at least one factor in each sample's exact
  range; add upward factor only if intended factors >1 occur.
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
| 3. Packed vs independent | | | |
| 4. Trigger calibration | | | |
| 5. Grid coverage | | | |
| 6. Beam width | | | |
| 7. Reversed threshold | | | |
| 8. Name-hint leakage | | | |
