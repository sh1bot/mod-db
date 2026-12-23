# mod-sample-db — ProTracker MOD sample database, stage 1

Built from the conversation about a large ProTracker MOD collection:
extract every embedded sample, deduplicate it, and leave hooks for
speech transcription (Parakeet / Whisper) and instrument labelling
(PANNs CNN14, with CLAP as an option) on the GPU box.

## What it does

`mod-sample-db.py /path/to/mods --db mods.db --out samples/`

- Parses tracker modules, not just .mod: **.mod** (ProTracker /
  SoundTracker, 31- and 15-sample, hand-rolled parser in the file),
  **.xm** (FastTracker II), **.s3m** (Scream Tracker 3) and **.it**
  (Impulse Tracker), plus the other tracker formats libxmp
  supports — **.med/.okt** (MED / OctaMED), **.stm**, **.mtm**,
  **.669**, **.far**, **.ult**, **.ptm**, **.rtm**, **.dmf**,
  **.amf**, **.dbm**, **.mdl**, **.psm**, **.ams**, **.dsm**,
  **.gdm**, **.imf**, **.umx** — via the native `libxmp` C library (ctypes
  wrapper in the file; `apt install libxmp4` / the system libxmp).
  libxmp is ~3.4x faster than the pure-Python `trackmod` parse on
  the 16-module test batch (14.4s → 4.3s; XM/S3M 20–100x, IT
  less where stereo samples are IT215-compressed) and is proven
  bit-identical to it by `test_libxmp_equiv.py` (419/419 hashes,
  waveform and spectral fingerprints at cosine 1.0000). `trackmod`
  (`pip install trackmod`, Python 3.12+) is the fallback when
  libxmp is not installed, or for stereo IT samples (libxmp loads
  only the left channel; those fall back to trackmod's read_sample
  for that one sample). Without either, .mod still works and the
  other formats are skipped with a note.
  The libxmp-only formats above are read through libxmp only
  (trackmod cannot read them), so on a machine without libxmp
  they are collected and then skipped with a note. For them the
  header readers do not apply, so the rate is the nominal
  8,287 Hz and the volume is 0.
  **Not supported:** formats libxmp does not recognise, and other
  legacy formats — they are not collected by the walk.
- Extracts each sample once, unlooped (one pass through the loop),
  as 16-bit WAV — at the sample's own rate (MOD ~8,287 Hz, XM/S3M/IT
  up to 44.1 kHz), stereo IT samples downmixed to mono.
- Exact duplicates by SHA-256 — of the raw sample bytes for MOD,
  of 16-bit quantised PCM for XM/S3M/IT (trackmod hands over
  normalised float PCM, not file bytes, so the hash is over that)
  — with every occurrence recorded (which module, which slot,
  sample name, volume).
- Near duplicates by the time-normalised waveform fingerprint only,
  cosine ≥ 0.92 (see "Verified on real MODs" below for why the
  spectral fingerprint is stored but not used for grouping).
  `regroup --db mods.db` re-derives the groups from the stored
  fingerprints without re-scanning, e.g. after a grouping-rule
  change.
- SQLite DB, incremental: a MOD whose SHA-256 is already recorded is
  skipped on re-runs; unchanged samples are never re-extracted.
- Optional `--transcribe` (faster-whisper large-v3-turbo) and
  `--classify` (PANNs CNN14 at 16 kHz, fixed AudioSet labels;
  LAION CLAP zero-shot with `--classify-model clap`) stages,
  with model name and score stored per sample. Both are skipped
  cleanly if their packages aren't installed.

## Verified here (synthetic MODs, no GPU)

3 MODs, 6 unique samples by hash. The vocal sample appeared in 4
forms — exact, amplified ×2.5 and clipped, attenuated ×0.3, and
resampled 1.5× longer — and all 4 grouped together:

| pair | spectral | waveform |
|---|---|---|
| original vs amplified+clipped | 0.971 | 1.000 |
| original vs attenuated | 0.833 | 1.000 |
| original vs resampled 1.5× | 0.198 | 1.000 |
| original vs different bass | -0.168 | 0.002 |
| original vs noise | 0.140 | -0.108 |

The resampled row is the point: the spectral fingerprint alone
would have missed it (0.198), the waveform fingerprint catches it.
A second run over the same tree scanned 0 new MODs (incremental
skip works).

## Verified on real XM/S3M/IT (Mod Archive, 16 modules, 277 samples)

Downloaded 6 .xm, 6 .it and 4 .s3m from Mod Archive's random list.
libxmp loaded all 16 (trackmod as the fallback for stereo IT
samples); the scan recorded 16 modules, 419 slots (136 empty —
instruments with no PCM, e.g. AdLib, or empty slots), 277 unique
samples, 283 occurrences, and 1 near-duplicate pair. WAVs are
written at each sample's own rate (44.1 kHz and 8,363 Hz seen in
the same batch), and a `--similar-wav` round-trip on one of them
finds itself at similarity 1.000. A re-scan of the same 36-module
tree (20 .mod + these 16) with libxmp reproduces the trackmod
result exactly: 36 modules, 575 samples, 582 occurrences, and the
MOD subset's SHA list identical. Without libxmp or trackmod
installed, the same tree still scans its .mod files and skips the
others with a clear `No module named 'trackmod'` note. MOD
regression: the 20-MOD batch still gives exactly 20 mods, 299
samples and the same 4 near-duplicate pairs.

## Verified on real MODs (Mod Archive, 20 MODs, 299 samples)

The synthetic test hid a real-data failure. With the original
either-fingerprint grouping, 78 of the 299 samples landed in
multi-member groups, including groups of 10 and 12 unrelated
samples. Measuring the scores showed the cause: the spectral
fingerprint scores 0.88–0.95 for *unrelated* real samples (their
log-spectra share a common slope), while the waveform fingerprint
scores ~0 for unrelated samples and ≥ 0.93 for true duplicates.
Grouping and `--similar-*` now use the waveform fingerprint
only, and the spectral fingerprint is kept in the DB for
inspection but not used. After the fix, `regroup` gives 4 pairs
(8 samples): two ST-01 drum samples reused across MODs at
similarity 1.000, and two same-song pairs at 0.930 / 0.992.
The synthetic vocal variants still group together (waveform 1.000
for all four forms).

Two bugs were found and fixed by this test: log-spaced spectral
band edges colliding at low bins, and per-band mean removal leaving
only quantisation noise on near-constant spectra.

## What ends up in samples/, and how big is it?

Without `--no-wav`, one 16-bit WAV per *unique* sample — deduplicated,
so a sample reused in 50 MODs is written once, not 50 times. Each
WAV is unlooped (one pass through the loop), at the sample's own
rate (MOD ~8,287 Hz, XM/S3M/IT up to 44.1 kHz), so it is about
16 KB per second of audio at 8 kHz, or roughly twice the raw 8-bit
sample data plus a 44-byte header for MOD samples. The 20-MOD
test batch: 299 unique samples, 4,849,550 raw bytes, 9,712,256 bytes
of WAVs (~9.7 MB).

If that is too much disk, run with `--no-wav` instead:

```
python3 mod-sample-db.py /path/to/mods --db mods.db --no-wav
```

Then `samples/` is never created and nothing audio is written. The
DB still holds everything except the audio itself: hashes,
fingerprints, names, occurrences, groups, and (if you run those
stages) transcripts and labels. Transcription/classification still
work — each sample is extracted in memory just for that one model
call, with no WAV written at all. To hear a sample later,
re-extract it from its source MOD. Note: a later re-run on the same
DB skips MODs already recorded, so it will *not* backfill WAVs for
samples indexed with `--no-wav` — to get WAVs for an existing
`--no-wav` DB, re-scan into a fresh `--db` (new MODs added later do
get WAVs on that first scan).

The scan summary now reports `wav_bytes_if_written`, so a `--no-wav`
run tells you exactly how much disk the WAVs *would* have taken
before you commit to them.

## Interrupting and restarting

Killing the scan at any point is safe: every module is committed
as one transaction, so a kill mid-module rolls that module back
and it is re-scanned cleanly next time; everything already
committed stays committed. Restarting the *scan* phase is
therefore cheap — except for two things that used to be repeated
on every restart, and are now avoided:

- **The walk.** Re-walking a 485,840-file tree took ~29 minutes
  in the run that prompted this. `--walk-cache walk.json` saves
  the module list to a file (atomically, and refreshed every few
  seconds during the walk, so a kill leaves the last complete
  snapshot), and a later run with the same `--walk-cache` loads
  it instead of re-walking. It is a snapshot: modules added after
  the cache was written are not in it — use `--refresh-walk` to
  re-walk and overwrite it.
- **Re-hashing every file.** To check whether a module is already
  in the DB the scan used to read the whole file and hash it,
  for every file, on every restart. `file_index` in the DB now
  memoises path → module hash keyed by size+mtime, so a restart
  re-reads only files that changed or are new. Verified: a
  36-module test tree scanned once, then re-run with the walk
  cache — it loaded the cache, skipped all 36 modules, and
  finished in 0.6s.

## Progress

Three live progress lines, all `\r` + flush, updated at most twice a
second, so no phase runs silently:

```
Finding MODs: 331 dirs, 3030 files, 30 .mod so far (bigtree)
[11/20] 36443_daydrea2.mod   mods=10 skipped=0 new_samples=180 4.6 mods/s
Grouping: seed 256/5000 groups=236 grouped=256 (0.7s)
```

The first covers the directory walk itself — collecting the file
list before any MOD is parsed — which is the long silent phase on
a large tree or a slow NAS mount. The walk runs 8 directory
listings in parallel (threads, `--walk-workers N`, 1 = sequential):
the walk is I/O-latency bound, not CPU bound, so one listing at a
time spends most of its life waiting on the filesystem, and
parallel listings hide most of that latency. A native rewrite of
the walk alone would gain almost nothing — Python's `os.scandir`
is already a C call — parallelism is the fix, in either language.
The second covers the scan, and the third the near-duplicate
grouping pass that runs after it. The scan also prints a timing
breakdown at the end (and the same numbers under `timing` in the
JSON stats): walk, read (file read + SHA-256), lookup (the
stat + file_index/mods checks that decide whether a module is
skipped), parse, the two fingerprints separately (spectral and
waveform), DB, commit, grouping, and a residual "other" for
loop overhead — so a slow scan can be told apart into
read-bound, parse-bound, fingerprint-bound or DB-bound instead
of guessed at. Locally the fingerprints dominate (about 0.5s of
a 0.7s loop for 20 MODs); on slow storage the reads do, which
is why the two fingerprints are timed separately: the spectral
one is computed for every new sample but used by neither
grouping nor search, so its cost is visible on its own line.
The timing prints only at the end of the scan, so a long run
gives you nothing until it finishes — `--limit N` processes
only the first N modules of the (walked or cached) list, for
a bounded timing test. Use a throwaway `--db` for it: the
walk cache still records the full list, and modules past the
limit are untouched, so a later run without `--limit` picks
them up. Two traps: a bounded run against your real DB
measures the skip path, not indexing — the first N modules in
sorted order are already indexed, so it finishes in seconds
with `mods=0` — and the grouping at the end covers the whole
DB, not just this run's modules, so a bounded run still pays
the full grouping cost before it prints anything. `--no-group`
skips the grouping, for timing runs where grouping is not
what is being measured.
Grouping is vectorised (one BLAS product per 256-seed block, not
a Python double loop): 5,000 samples group in 13.5s on this box,
with the same 4 true pairs on the real 20-MOD batch. That exact
form is still O(n^2), so above 3,000 samples grouping switches
to locality-sensitive hashing instead: 192 random hyperplanes in
16 bands of 12 bits, comparing only samples that share a band hash,
in small per-bucket products, skipping a bucket whose members are
already all in one group from an earlier band. Measured on 100,000
synthetic vectors with 180 planted duplicates: recall 0.983 at
cosine 0.92, 1.000 at 0.95 and 0.98, 37M pairs where the exact form
would need 5B, and forcing the LSH path on the real 20-MOD batch
finds exactly the same 4 pairs as the exact form. The LSH path is
approximate by design — about a 2%
miss rate on pairs right at the 0.92 threshold — which is the trade
for not hitting the O(n^2) / OOM wall the photo scanner hit in
December 2026, when its grouping pass died silently after loading
~27,800 sidecars at once. (The earlier 6-band/8-bit shape claimed
~0.99 recall, but that rested on a 0.93 hyperplane-agreement figure;
the correct value is 0.872, giving ~0.91 recall at the threshold,
and at 1.3M samples its 256 buckets per band hold ~5,000 samples
each, so it checks ~47B pairs, about 9 hours; the 16-band/12-bit
shape cuts that to ~13B pairs, about 2 hours, with better recall.) Skipped/broken MODs are reported on stderr.
When no parser can read a file, the skip line also gives
libmagic's (`file`) one-line verdict on it, e.g. `[file: ASCII
text]` — a file libmagic names as text (or another specific
non-module type) is a readme or note collected by name and not a
module worth revisiting, while one it calls a module format or
just `data` is ambiguous and worth a closer look. libmagic is
only a second opinion: the parsers decide, and it has no entry
for several libxmp-only formats.

Compressed modules are expanded before parsing: gzip, zip/deflate,
bzip2, xz, zstd and zlib layers (up to four nested) are detected by
magic bytes, whether the file is named `song.mod` with compressed
contents, `song.mod.gz`, or a standard compressed-tracker name
(`.xmz`/`.s3z`/`.itz`/`.mdz`). Each layer is streamed with a
256 MiB expanded-size cap, so a decompression bomb is recorded as
a failure instead of exhausting memory. The hash recorded in `mods` is over the
*expanded* bytes, so the same module stored plain, gzipped and
zipped is one module. A zip holding several modules is not a
single module and is recorded as a failure, not silently reduced
to one entry; bare archive names (`songs.zip`) are not collected
by the walk at all. Failures are recorded in `failed_modules`
(expanded hash, path, error, libmagic verdict) and skipped by
default on later scans instead of being re-attempted every run;
`--retry-failed` re-attempts them after a parser upgrade, deleting
rows that now parse. The coverage audit is then one query:
`SELECT libmagic, COUNT(*) FROM failed_modules GROUP BY 1`.

One SQLite file (`--db`) plus one WAV per unique sample in `--out`,
named `<sha256[:16]>.wav`. That split is deliberate:

- **The DB is the relational part** — `samples` (one row per unique
  sample, with both fingerprint vectors as BLOBs), `occurrences`
  (which MOD, which slot, sample name, volume), `transcripts`
  (model, language, text, confidence), `labels` (model, label,
  score), `groups` (near-duplicate group id), `mods` (song name,
  path, file hash). A sample reused in 50 MODs is stored once, with
  50 occurrence rows.
- **The WAVs are the audio** — so the DB stays small and portable,
  and any hit can be played back from its `wav_path`. Keep the two
  together; the DB alone is the index, not the archive.
- **Incremental** — a MOD whose SHA-256 is already in `mods` is
  skipped, so re-running over a growing collection only processes
  new files. Back the pair up together (`mods.db` + `samples/`).

## Search

No server, no re-scan — search is SQL over that one file, via the
`search` subcommand:

```
python3 mod-sample-db.py search --db mods.db --text hello
python3 mod-sample-db.py search --db mods.db --label "kick drum" --min-score 0.5
python3 mod-sample-db.py search --db mods.db --name st-01 --mod myfavouritetune
python3 mod-sample-db.py search --db mods.db --group g0003
python3 mod-sample-db.py search --db mods.db --speech-only --min-confidence 0.8
python3 mod-sample-db.py search --db mods.db --similar-wav samples/ab12cd34.wav
python3 mod-sample-db.py search --db mods.db --similar-sha ab12cd34
python3 mod-sample-db.py search --db mods.db --text hello --json
```

Filters combine with AND. `--similar-*` is search-by-example: it
fingerprints the target (from a stored sample or any WAV) and ranks
every sample by its waveform-fingerprint cosine, returning those
≥ `--threshold` (default 0.92), best first — the same
near-duplicate logic as the scan, but for one query sample.

For ad-hoc questions the `sqlite3` CLI works directly on the same
file, e.g. most-reused samples, or all transcripts containing a
word:

```
sqlite3 mods.db "SELECT sample_sha, COUNT(*) c FROM occurrences
  GROUP BY sample_sha ORDER BY c DESC LIMIT 10;"
sqlite3 mods.db "SELECT sample_sha, text FROM transcripts
  WHERE text LIKE '%hello%';"
```

Text search is `LIKE` on the transcript / sample name / song name,
which is fast enough for tens of thousands of samples. If the
collection grows well past that, add an FTS5 table on
`transcripts.text` — the storage format does not need to change.

Verified on synthetic MODs (2 MODs, 5 unique samples): `--text`,
`--label`, `--name`, `--mod`, `--group`, `--similar-wav` and
`--json` all returned the expected hits, including the resampled
vocal variant via `--similar-wav` at similarity 1.000.

## Sample names

Tracker formats name their samples, and the name is stored per
occurrence (the same sound can carry different names in different
modules, and the same name can label different sounds). `names`
counts by the name string: distinct files, total occurrences, and
distinct sample SHAs per name — the SHA count tells you whether
"the same sound called X in many files" (one SHA) or "many
different sounds all called X" (many SHAs):

```
python3 mod-sample-db.py names --db mods.db [--min-files 2] [--json]
```

Default is names attested by at least 2 distinct files, most files
first. Empty and filler names are excluded and the exclusion is
reported, not silent: a name is filler if it is empty or
whitespace-only, contains no alphanumeric character at all (a run
of punctuation, e.g. `---------------------`), or is a generic
placeholder (`untitled`, `unnamed`, `no name`, `noname`, `sample`,
`sound`, `unknown`, `none`, `empty`, `blank`, `n/a`, `na`,
`no sample`, `not named` — case-insensitive). Digits-only names
(`808`, `909`, `303`) are kept, as are author messages; those are
almost always single-file, so `--min-files` keeps them out of the
default report. `--show-filler` lists the excluded names too,
marked as filler. Each name is shown with the source module(s) it
came from — path and song title, `--examples N` of them (default 2,
0 = none) — because a name attested by only one file is judged by
its source, not by its count: singular attestation is not a
failure. The header counts the non-filler names attested by
exactly one file, and `--min-files 1` lists them with their
sources. In `--json` output each source is a `{"path", "song_name"}`
object, and the summary carries `single_file_names`.

## Pattern periods (intended-rate evidence)

```
python3 mod-sample-db.py periods --db mods.db
```

Aggregates MOD pattern data into `sample_periods`: how often each
sample is played at each period, summed over all module
occurrences (a pattern repeated in the order table counts
repeatedly; a period cell with sample number 0 reuses the
channel's last sample). Playback rate is 3546895 / period Hz, so
period 428 is the 8287 Hz nominal rate, 678 is 0.63x and 190 is
2.25x — this is the intended-rate evidence for choosing a
transcription rate and for validating VAD rate peaks. MOD only;
XM/S3M/IT modules are marked done with no rows. Idempotent and
resumable (`period_modules` records aggregated modules);
`--force` clears and re-aggregates. Example — long samples mostly
played at low pitch (candidate low-rate speech):

```sql
SELECT o.sample_name, sp.period, sp.plays
FROM sample_periods sp
JOIN occurrences o ON o.sample_sha = sp.sample_sha
JOIN samples s ON s.sha256 = sp.sample_sha
WHERE sp.period >= 678 AND s.n_samples > 8000
ORDER BY sp.plays DESC LIMIT 40;
```

## Reversed samples (exact matches)

Each sample also stores `reversed_sha256`: the same hash as
`sha256`, computed over the sample reversed in time
(element-wise for 16-bit samples). An exact reversed copy of a
sample therefore joins directly:

```sql
SELECT a.sha256, b.sha256 FROM samples a
JOIN samples b ON a.reversed_sha256 = b.sha256
WHERE a.sha256 != b.sha256;
```

New scans fill it in; existing DBs get it from
`backfill --attribute reversed_sha256` (re-parses each sample's
first occurrence module; samples whose source moved or no
longer hashes to the stored SHA are skipped, never guessed).
Exactness is the point and the limit: a reversed copy that was
also resampled, amplified or trimmed will not join.  For those,
`reversed --db mods.db [--threshold 0.92]` compares each
sample's waveform fingerprint reversed in time against all
forward fingerprints (exact below 3,000 samples, cross-set LSH
above, same bands as grouping), unions in the exact-hash
matches, and rebuilds the `reversed_pairs(sha_a, sha_b, cosine)`
table wholesale.  Time-symmetric self-matches are counted, not
stored.  CPU-only, from stored fingerprints.  Search surfaces
reversed twins: a hit with an exact-hash or fingerprint twin
is followed by the twin as its own hit, annotated
`reversed_of=<sha> cosine=<c>`, with its own names/songs/
transcript; twins already matching directly are not
duplicated, and `--similar-*` remains forward-only.

## Backfill

The scan skips modules already in the DB, so when a new
per-sample attribute is added, samples indexed before it was
added never get it from the scan. `backfill` fills it in
afterwards instead of re-scanning (which would redo the hash,
the two fingerprints, the WAV write and any AI stage for every
sample):

```
python3 mod-sample-db.py backfill --db mods.db [--attribute rate]
```

The pass is module-ordered with the parsed-module cache (each
source module is parsed once), commits per sample, and is
idempotent: a re-run with nothing pending does nothing;
`--force` recomputes. It prints the pending count once the
list is built, then a progress line (`[i/total] backfill
done=N skipped=M (x samples/s)`) every 100 samples plus the
final count. The first attribute is the sample's
native rate, stored as a `rate` column on `samples` — the
first occurrence's header rate (MOD falls back to the 8287 Hz
C-2 nominal rate). The rate is in principle per-occurrence,
but the stored fingerprint already bakes in one rate per SHA
(the scan fingerprints on first sight, from that occurrence's
rate), so per-sample storage follows the assumption the DB
already makes. New scans store the rate directly; existing
DBs gain the column on first connect (a schema-only ALTER
TABLE, cheap even on a large DB) and `backfill` fills it.
To add another attribute, add one entry to `BACKFILL_ATTRS`
in the script: the `samples` column (add it to SCHEMA and
`_migrate_schema` first) and a compute function
`(db, sha, module_cache) -> value or None` that derives only
what the attribute needs.

## Not verified here

The transcription and classification stages are written but not
run — this box has no torch/GPU. Run them on the 3090 box first
on a handful of speech-like samples:
`pip install faster-whisper` then `--transcribe`;
`pip install panns-inference soundfile` then `--classify`
(`pip install transformers soundfile` only if you want the CLAP
backend, `--classify-model clap`). Parakeet TDT 0.6B v3
via NeMo is the faster, more accurate English alternative to
Whisper — swap it in `transcribe_file()` if you prefer it.

Classify's default backend is PANNs CNN14 at 16 kHz, not CLAP:
CLAP's feature extractor was trained at 48 kHz and raises
instead of resampling if the input rate is anything else —
`ValueError: ... was trained using a sampling rate of 48000 ...
and not 8287` for a MOD sample — while an 8,287 Hz sample has
no content above ~4 kHz to recover by upsampling 6x. PANNs'
16 kHz checkpoint (`Cnn14_16k_mAP=0.438`, downloaded from
Zenodo to `~/panns_data/` on first use) needs only a 2x
upsample, and the trade is fixed 527 AudioSet labels instead
of CLAP's free-text prompts. Two things the real-model check
in this sandbox caught: the old checkpoint pickles numpy
objects, so it is loaded with `weights_only=False` (torch
>= 2.6 refuses it otherwise), and `np.interp` returns
float64, which the float32 network rejects — resampling
preserves the input dtype. Clips shorter than ~0.35s are
zero-padded to 1s first, or the network's pooling collapses
the time axis to zero ("Output size is too small"). Verified
with the real checkpoint on CPU against real MOD samples:
music → Music 0.90 / Video game music, piano sample →
Keyboard 0.25 / Piano 0.18; a 0.03s clip classifies after
padding (Music 0.12, honestly low). The CLAP backend is
still there (`--classify-model clap`); it resamples to
48 kHz itself and passes 48000 to the processor, verified
with a stub extractor that rejects any other rate.

Transcribe is deliberately NOT gated on classify results:
the point of the transcript index is spoken-word search, and
a gate would hide every sample it misjudges — quiet speech,
a half-second word, speech under music. Transcribe
everything; Whisper's `no_speech_prob`, stored with each
transcript, is the speech filter at search time
(`--speech-only`). A `--speech-only` transcribe option —
only transcribe samples whose labels include a speech class
above a threshold — would make sense as a future option if
transcribe time ever dominates, but it is not built: it is
not initially helpful, and it trades recall for speed.

One thing that *was* wrong in those stages, found while answering
a question about scan speed: both stages used to load their model
fresh for every sample — a full model load per sample, which at
thousands of samples would have dominated the run. Both now load
once per process and cache the model (verified with a stub
faster-whisper: 2 calls, 1 model instantiation).

A second one, found from a real traceback on 2026-12-06:
faster-whisper 1.2.1 decodes a file path through PyAV and calls
`av.open(..., metadata_errors="ignore")`, which PyAV 19 removed,
so every transcription failed with `TypeError: open() got an
unexpected keyword argument 'metadata_errors'` before a word was
transcribed. The fix is merged upstream but unreleased, and the
quick workaround is `pip install 'av<19'`. The script no longer
needs either: `transcribe_file()` now decodes the WAV itself
(stdlib `wave`, resampled to 16 kHz) and passes a float32 numpy
array to the model, so PyAV is never touched — verified with a
stub model that it receives a 16,000-sample float32 array for
both 44.1 kHz and 8,287 Hz inputs. One follow-on from the same
change: the first version also passed `sampling_rate=16000` to
`transcribe()`, which that method does not accept (it assumes
16 kHz for ndarray input), so it raised `TypeError:
WhisperModel.transcribe() got an unexpected keyword argument
'sampling_rate'`. That argument was removed; the array is 16 kHz
by construction.

## Transcribing / labelling samples already in the DB

The scan only runs `--transcribe` / `--classify` on samples it is
indexing for the first time, so a later scan with those flags
skips already-indexed modules entirely and their samples never
get transcripts or labels. For that, use the DB-driven pass
instead — it walks the DB for samples with no result yet for
that stage, extracts each one's audio (the stored WAV if it
exists, otherwise re-extracted from its source module), runs
the model, and commits one sample at a time, so killing it loses
at most the sample in flight. Re-running it only processes
samples still missing a result, unless `--force` is given:

```
python3 mod-sample-db.py transcribe --db mods.db [--limit 50] [--force]
python3 mod-sample-db.py classify --db mods.db [--limit 50] [--force] [--model pann|clap]
python3 mod-sample-db.py classify --db mods.db --dominant-rate
python3 mod-sample-db.py convert-fingerprints --db mods.db --vacuum
python3 mod-sample-db.py classify-sweep --db mods.db
python3 mod-sample-db.py rescue --db mods.db
python3 mod-sample-db.py reset-capped-sweep --db mods.db [--apply]
python3 mod-sample-db.py export-texts --db mods.db [--out-dir DIR]
python3 mod-sample-db.py audit --db mods.db  # read-only reparse-and-compare
python3 mod-sample-db.py both --db mods.db [--limit 50] [--force] [--classify-model pann|clap]
```

**Resample limit:** resampling refuses (prints an error and
skips that sample or rate) if the result would exceed five
minutes, rather than squeezing the audio into a shorter span
at a different rate than recorded. Sweep/rescue rows made
under the old 60-second squeeze (samples over 21s at their
stored rate) can be cleared with `reset-capped-sweep`
(dry-run unless `--apply`), then re-run with
`classify-sweep --min-duration 21 --max-duration 100000`
followed by `rescue`.

**Combined pass (`both`):** one walk over the pending samples,
one extraction per sample, both models loaded at once (Whisper
large-v3-turbo ~2–2.5 GB in FP16, PANNs CNN14 under 1 GB — about
3 GB together on a 24 GB card) and run on the same in-memory
audio, instead of two passes each re-reading every module. A
sample missing only one stage runs only that one, so `both` is
also the catch-up for a half-finished backlog. `done` counts
samples, not stage results, and the timing summary splits the
model total per stage (`transcribe model …s, classify model …s`).
`classify --dominant-rate` re-classifies at each sample's
dominant pattern-period rate (3546895/period) instead of
nominal — PANNs at nominal rate hears off-nominal speech and
instruments pitch-shifted, same bias as transcription. Only
samples with `sample_periods` rows are pending; labels are
stored as `panns/cnn14-16k@dominant`, top-5 plus speech-family
scores always included so nominal→dominant deltas aren't
censored by top-5 truncation. Requires `periods` first.
Verified with stub models on a 299-sample test DB seeded with
mixed states (5 samples with both stages, 2 labels-only, 1
transcript-only): `both` did exactly the 294 pending samples,
293 transcribe calls and 292 classify calls, ending with all
299 samples having both stages.

**Transcription defaults and speed knobs:** beam 5, VAD off,
fallback ladder on, on `transcribe`, `both`, `rate-sweep`, and the
scan's `--transcribe`. VAD is off by default because Silero strips
slow/low speech — the common case for MOD speech samples played
below nominal rate — deleting or fragmenting exactly what the
index is for; each sample is one transcribe call over the whole
clip instead of one per speech chunk. The cost is more
hallucinated text on pure music or silence, filtered at search
time by the stored `no_speech_prob`. `--vad` re-enables Silero
(`--no-vad` is still accepted and means the default).
`--beam-size 1` is greedy decoding — much less decoder work per
token than beam 5, at a small accuracy cost. `--temperature`
controls faster-whisper's fallback ladder: omitted, decoding
retries at 0.2, 0.4, … 1.0 whenever compression ratio or average
logprob fail their thresholds, which on non-speech is most of the
cost (failing decodes retry up to six times) and makes the stored
transcript partly luck. `--temperature 0` is a single greedy pass
with no retries — faster and deterministic, and especially
relevant with VAD off, where nothing trims non-speech before it
reaches the ladder. Verified with a stub that records the kwargs:
the defaults reach the model as `beam_size=5, vad_filter=False`
with no temperature argument, `--vad` as `vad_filter=True`, and
`--temperature 0` as `temperature=0`. Also verified end-to-end
with Whisper small on CPU: at a failing playback rate the ladder
took 13.9s against 5.1s for `--temperature 0`, with identical text
and `no_speech_prob` — the retries bought nothing — and at the
correct rate `--temperature 0` transcribed exactly.

Every transcript row records its decoding configuration in
`transcripts.vad` (0/1), `transcripts.temperature` (NULL = fallback
ladder) and `transcripts.beam_size`, so rows from different
configurations can be told apart and targeted later. Rows written
before provenance existed have NULL in all three; the columns are
added to an existing DB automatically on first open (guarded
`ALTER TABLE`, no row rewrite). `test_transcribe_options.py`
covers these options end to end with a stub model and synthetic
MODs — no GPU or faster-whisper needed:
`python3 test_transcribe_options.py`. The open design decisions
for frequency-mismatch-robust transcription, and the experiments
that settle them, are in `TRANSCRIPTION-TESTS.md`.

**Diagnosing a missed sample (`rate-sweep`):** a MOD sample's
stored rate is the nominal 8287 Hz, but speech meant to be played
slower is really a much lower rate; resampling from the stored
rate then plays it too fast and too high, and Whisper (or its
VAD) misses it. `rate-sweep` transcribes one sample at several
playback rates and reports the transcript and `no_speech_prob`
at each, so you can see which rate the speech becomes
recognisable at. Nothing is written to the DB:

```
python3 mod-sample-db.py rate-sweep --db mods.db --sha <sha256>
python3 mod-sample-db.py rate-sweep --db mods.db --mod <path> --slot 3
python3 mod-sample-db.py rate-sweep --db mods.db --sha <sha256> --factors 1,0.5,0.25 --beam-size 1 --no-vad
```

Default factors are `1,0.5,0.25,0.125,2` (relative to the stored
rate); a factor below 1 plays the sample slower and lower, above
1 faster and higher. The best factor is the one with the lowest
`no_speech_prob`.

**Running it in parallel with the scan:** yes — that is what it
is for. Run the scan in one terminal and the transcribe/classify
pass in another, in `--limit` batches (e.g. 50 at a time), and
re-run it to pick up samples the scan indexed after the pass
started — its pending list is a snapshot taken when it starts.
The DB is in WAL mode with a 60-second lock timeout, and commits
retry on a locked database, so the two writers take turns
instead of crashing each other; verified with a scan and a stub
transcribe pass running at the same time on the same DB (36
modules, 575 samples, 20 transcripts, no lock errors). The scan
keeps its lock holds short on purpose — the file_index memo is
committed at once, and all fingerprint/WAV/model work for a module
happens before the transaction that inserts it opens, so the lock
is held only for the inserts. The scan is CPU-bound (fingerprinting) and the AI is GPU-bound, so
they mostly use different hardware — expect the scan to slow
somewhat from the shared CPU/disk, not to stall.

Verified with a stub faster-whisper on a 36-module --no-wav test
DB (so every sample had to be re-extracted from its source
module): 5 transcribed, then a second run transcribed the next
5, not the first 5 again.

**Pipelining:** the pass is not a sequential extract → model →
commit loop. A producer thread extracts the next samples' audio
on its own DB connection (SQLite connections are not shared
across threads; WAL lets it read while the main thread writes)
into a bounded queue (depth 4), while the main thread runs the
model. Audio is passed to the model in memory
(`transcribe_audio` / `classify_audio`) — no temp WAV is
written and read back per sample, in the pass or in the scan's
inline stages. Verified with a stub model: with extraction
at 0.2s/sample and the model at 0.3s/sample, 5 samples took
1.72s against a 2.50s sequential time (pipelined floor 1.70s),
so the extraction is fully hidden behind the model. The
in-memory audio is provably the same as the file path:
`transcribe_audio` on an array and `transcribe_file` on the
WAV written from it feed the model arrays differing by at
most 3e-05 (WAV quantisation).

**Progress and crash marker:** the progress line shows achievement
as well as throughput — `text=` counts transcripts with text this
run, `speech=` samples PANNs labels as speech at score ≥ 0.3
(Whisper's `no_speech_prob` is exactly 0.0 on every text row in
the large-v3-turbo/FP16/temperature-0/VAD-off configuration, so it
cannot grade speech presence there; PANNs lands at ~3.6%) — and
names the sample in flight (`current=<sha> transcribe
<module> slot=<n> '<name>'`), updated before each model call. The
same information is written atomically to `<db>.current` before
each model call and removed on a clean finish, so a native crash
(CUDA abort, GPU falling off the bus) leaves the last sample
attempted identifiable; the next run reports the leftover marker
at startup. That distinguishes a deterministic crasher sample
from a transient GPU failure.

**Timing breakdown:** every pass prints a summary at the
end, and the same numbers are in the JSON it prints:
wall time and samples/s, model total, first call separately
(it includes the model load) and the steady-state average
per sample, total extraction time (overlapped with the
model when prefetching, so it does not add to the wall
time), total commit time, total DB-write time (INSERTs/
DELETEs, excluding the commit), and the 5 slowest samples with
their audio length — so a slow run can be told apart into
model-bound, long-sample-bound, or overhead-bound at a
glance. For `both` it also reports per-stage skips — how many
pending samples already had a transcript or labels, so that
stage was not run for them — so a classify-only batch does not
read as a full `both` batch at a flattering samples/s.

**Module-ordered pass:** pending samples are processed
grouped by source module, and parsed modules are cached
(LRU, 16 entries, validated by file size/mtime), so each
module is read once per pass instead of once per sample —
on slow storage the read, not the model, is the bottleneck.
The summary also reports queue wait: the time the main
thread spent stalled waiting for extraction, i.e. how much
of the wall the pipeline failed to hide.

**Writer thread:** results go to a background writer thread
(its own DB connection) over a bounded queue (32), so the
main thread never blocks on SQLite — that matters when the
scan is writing to the same DB concurrently, since the scan
holds the write lock for a whole module at a time and a
single INSERT here can take ~0.5s waiting on the lock. The
writer commits per sample, as before, and acknowledges each
committed result back, so `done` counts committed results,
not queued ones; a kill loses at most the results still
queued and a re-run redoes exactly the samples still
missing a result. The summary reports writer wait: the time
the main thread spent stalled handing results to the writer
(queue full) plus waiting for it to drain at the end. (For
an in-memory DB there is no second connection, so writes
stay inline on the main thread.)

## Known limits

- The waveform fingerprint assumes variants start at the same
  point (no trimming / offset). A trimmed copy will score low on
  it; catching that needs cross-correlation with a lag search —
  not implemented yet.
- A sample pitched up/down *in the MOD* (different period, same
  sample data) is the same bytes, so it deduplicates exactly;
  only data-level resampling needs the fingerprint.
- Very short samples (< ~30 ms) have too little spectrum/waveform
  to fingerprint reliably; they still deduplicate exactly.
