#!/usr/bin/env python3
"""mod-sample-db.py -- build a database of tracker module samples.

Stage 1 (this file, no model downloads, no GPU):
  parse tracker modules, extract the embedded samples, write them
  out as 16-bit WAVs, and deduplicate them.

  Formats:
  * .mod  -- ProTracker / SoundTracker, hand-rolled parser in this
             file (parse_mod).  Keeps the exact raw 8-bit bytes, so
             exact dedup is by the file bytes themselves.
  * .xm / .s3m / .it -- FastTracker II, Scream Tracker 3, Impulse
             Tracker, via the native `libxmp` C library
             (parse_libxmp, ctypes; ~3.4x faster than the
             pure-Python trackmod parse on the 16-module test
             batch, 14.4s vs 4.3s — XM/S3M 20-100x, IT less
             where stereo samples are IT215-compressed).
             The sample rate, name and volume come from the file
             headers (IT c5speed, S3M c2spd, XM finetune+relative
             note), and stereo IT samples fall back to trackmod's
             read_sample for that one sample (libxmp loads only
             the left channel).  `trackmod` (pip install trackmod,
             Python 3.12+) is the fallback when libxmp is not
             installed or a module will not load through it; it
             reads the format from the file contents, not the
             extension, and gives each sample as normalised float
             PCM with its own rate, so stereo samples are downmixed
             to mono and 16-bit samples are kept at 16-bit
             precision for the exact hash (int16 quantised PCM, not
             the file bytes).  Compressed IT samples are
             decompressed by whichever parser reads them; AdLib/OPL
             instruments (no PCM at all) have no sample to extract
             and are skipped.  If neither parser is available,
             .xm/.s3m/.it files are skipped with a note.
  * The other tracker formats libxmp supports, read through
             libxmp only (trackmod cannot read them): .med/.okt
             (MED / OctaMED), .stm (Scream Tracker 2), .mtm,
             .669, .far, .ult, .ptm, .rtm, .dmf, .amf, .dbm,
             .mdl, .psm, .ams, .dsm, .gdm, .imf, .umx.  On a
             machine without libxmp they are collected and then
             skipped with a note.  The header readers do not
             apply to these formats, so the rate is the nominal
             8287 Hz and the volume is 0 (see _libxmp_sample).
  * Amiga/ST prefix form: "mod.song", "xm.song", "s3m.song",
             "it.song" — and the same for every other format in
             MODULE_EXTS ("med.song", "okt.song", ...).  The
             format is the prefix, not the extension.  The walk
             collects these the same as the extension form, and
             a "mod." prefix goes through parse_mod first, so
             its samples hash identically to a ".mod" copy of
             the same file.
  * NOT supported: formats libxmp does not recognise, and other
             legacy formats — they are not collected by the walk
             at all.

  * exact duplicates: SHA-256 of the raw sample bytes (MOD) or of
    the quantised PCM (XM/S3M/IT, see above)
  * near duplicates (resampled / amplified / attenuated / clipped):
    the time-normalised waveform fingerprint only, cosine >=
    --near-threshold (default 0.92).  Two fingerprints are stored:
    (a) a time-normalised log-spectral fingerprint and (b) the
    waveform fingerprint.  (a) was the original grouping signal, but
    on real MODs it is degenerate: unrelated samples score 0.88-0.95
    on it (their log-spectra share a common slope), so a 0.92
    threshold grouped 78 of 299 real samples, including groups of
    10 and 12 unrelated ones.  The waveform fingerprint scores ~0
    for unrelated samples and >= 0.93 for true duplicates, and it
    already catches every synthetic variant (gain, clipping,
    resampling 1.5x all scored 1.000), so (a) is kept in the DB for
    inspection only and is NOT used for grouping or similarity
    search.  See `regroup` to re-derive groups from stored
    fingerprints without re-scanning.

Stage 2 (optional, on the GPU box -- needs installs, skipped cleanly here):
  --transcribe : faster-whisper, large-v3-turbo (Parakeet TDT 0.6B v3
                 via NeMo is the faster/better-English alternative;
                 swap the backend in transcribe_file() if you prefer it)
  --classify   : PANNs CNN14 at 16 kHz, fixed AudioSet labels
                 (LAION CLAP zero-shot available with
                 --classify-model clap: free-text prompts, 48 kHz)
  Both stages run on every newly indexed sample, and both record
  their model name + score in the DB, so a re-run with a
  different model does not silently overwrite old results.
  Transcribe is deliberately not gated on classify: the point
  of the transcript index is spoken-word search, and a gate
  would hide every sample it misjudges.  Whisper's
  no_speech_prob, stored with each transcript, is the speech
  filter at search time (see --speech-only).

The DB is SQLite, incremental: a MOD file whose SHA-256 is already
recorded is skipped on re-runs.  Re-running never re-extracts or
re-fingerprints an unchanged sample.  New per-sample attributes
added later are filled in by `backfill`, not by re-scanning
(see below).

Usage:
  python3 mod-sample-db.py /path/to/mods --db mods.db --out samples/
  python3 mod-sample-db.py /path/to/mods --db mods.db --out samples/ --transcribe
  python3 mod-sample-db.py /path/to/mods --db mods.db --out samples/ --classify

  # search the database built above (no re-scan):
  python3 mod-sample-db.py search --db mods.db --text hello
  python3 mod-sample-db.py search --db mods.db --label "kick drum" --min-score 0.5
  python3 mod-sample-db.py search --db mods.db --name st-01 --mod myfavouritetune
  python3 mod-sample-db.py search --db mods.db --similar-wav samples/ab12cd34.wav
  python3 mod-sample-db.py search --db mods.db --group g0003 --json

  # re-derive near-duplicate groups from the stored fingerprints
  # (e.g. after a grouping-rule change) without re-scanning:
  python3 mod-sample-db.py regroup --db mods.db [--threshold 0.92]

  # count sample names across modules: which names are attested
  # by more than one file (and whether the same name means the
  # same sound or many different ones).  Empty and filler names
  # are excluded; see `names --help` for the filler rule:
  python3 mod-sample-db.py names --db mods.db [--min-files 2] [--json]

  # fill a derived per-sample attribute for samples already in
  # the DB that lack it (the scan skips already-indexed modules,
  # so a new attribute never reaches them from the scan): the
  # pass re-parses each source module once and computes only
  # that attribute — no re-hash, no re-fingerprint, no WAV, no
  # AI.  Idempotent; --force recomputes:
  python3 mod-sample-db.py backfill --db mods.db [--attribute rate]

  # run the AI stages over samples ALREADY in the DB (the scan
  # only runs them on first-indexed samples, so a later run with
  # --transcribe would skip already-indexed modules entirely):
  python3 mod-sample-db.py transcribe --db mods.db [--limit 50]
  python3 mod-sample-db.py classify --db mods.db [--limit 50]
  # both stages in one pass, one extraction per sample, both
  # models loaded at once (~3 GB VRAM together): a sample
  # missing only one stage runs only that one:
  python3 mod-sample-db.py both --db mods.db [--limit 50]

  # diagnose a sample Whisper misses: transcribe it at several
  # playback rates (a MOD sample's stored rate is the nominal
  # 8287 Hz, but speech meant to be played slower is really a
  # much lower rate) and report the transcript and
  # no_speech_prob at each.  Nothing is written to the DB:
  python3 mod-sample-db.py rate-sweep --db mods.db --sha <sha256>
  python3 mod-sample-db.py rate-sweep --db mods.db --mod <path> --slot 3
  # transcription defaults: beam 5, VAD off (Silero strips
  # slow/low speech; --vad re-enables it), fallback ladder on
  # (--temperature 0 for a single greedy pass with no hotter
  # retries on failed decodes).  --beam-size 1 is greedy
  # decoding.  Available on transcribe, both, rate-sweep, and
  # the scan's --transcribe; see _transcribe_float16k for the
  # accuracy trade-offs.

Storage is one SQLite file (the --db) plus one WAV per unique sample
in --out, named <sha256[:16]>.wav.  The DB holds the relational part
(samples <-> occurrences <-> transcripts <-> labels <-> groups) and
the two fingerprint vectors as BLOBs; the WAVs hold the audio itself,
so the DB stays small and portable and a sample can always be played
back from its wav_path.  Search is SQL over that file -- LIKE on
transcript / sample name / song name for text, exact label + score
for instruments, and cosine similarity over the stored fingerprints
for search-by-example.  LIKE is fast enough for tens of thousands of
samples; if the collection grows past that, add an FTS5 table on
transcripts.text rather than changing the storage format.

Requires: Python 3.10+, numpy.  .xm/.s3m/.it need `trackmod`
(pip install trackmod, Python 3.12+) — without it those files are
skipped with a note, and .mod still works.
Transcription/classification need their own packages, installed only
on the machine that runs those stages.
"""
import argparse
import hashlib
import json
import math
import os
import sqlite3
import struct
import sys
import time
import wave
from collections import OrderedDict

import numpy as np

AMIGA_CLOCK = 3546895          # PAL Paula clock, Hz
C2_PERIOD = 428                # ProTracker period for C-2, finetune 0
NOMINAL_RATE = AMIGA_CLOCK / C2_PERIOD   # ~8287 Hz
FPRINT_RATE = 8000             # fingerprint resampling target, Hz
FPRINT_FRAMES = 64             # time-normalised frame count
FPRINT_BANDS = 16              # log-spaced spectral bands

def _mod_magic_channels(magic):
    """Channel count from a 31-sample MOD magic, or None.

    One helper for every magic check (scan, periods, expand
    short-circuit) so the accepted set cannot drift between
    them.  Covers the documented signatures: ProTracker
    M.K./M!K!/M&K!/N.T., Startrekker FLT4/FLT8 (8-channel
    patterns stored as two 4-channel halves), FastTracker
    xCHN/xxCH/xxCN, Octalyser CD81/CD61, OKTA/OCTA, EXO4/EXO8,
    TDZ1-9, and FA04-FA08 (patterns start at 1088, not 1084;
    see _mod_header_end).
    """
    fixed = {b"M.K.": 4, b"M!K!": 4, b"M&K!": 4, b"N.T.": 4,
             b"FLT4": 4, b"EXO4": 4, b"FA04": 4,
             b"6CHN": 6, b"CD61": 6, b"FA06": 6,
             b"8CHN": 8, b"CD81": 8, b"OKTA": 8, b"OCTA": 8,
             b"FLT8": 8, b"EXO8": 8, b"FA08": 8}
    if magic in fixed:
        return fixed[magic]
    try:
        text = magic.decode("ascii")
    except UnicodeDecodeError:
        return None
    if text[:3] == "TDZ" and text[3].isdigit():
        return int(text[3])
    if text[:2] == "FA" and text[2:].isdigit():
        return int(text[2:])
    if text.endswith("CH") and text[:2].isdigit():
        return int(text[:2])
    if text.endswith("CN") and text[:2].isdigit():
        return int(text[:2])
    if text.endswith("CHN") and text[:1].isdigit():
        return int(text[:1])
    return None


def _mod_header_end(magic):
    """Pattern data offset for a 31-sample MOD magic."""
    return 1088 if magic[:2] == b"FA" else 1084

# The tracker formats the walk collects.  .mod/.xm/.s3m/.it are
# the core formats; the rest are read through libxmp only
# (trackmod cannot read them), so on a machine without libxmp
# they are collected and then skipped with a note.  The Amiga/ST
# prefix form is derived from this set, so "med.song" works too.
MODULE_EXTS = {
    ".mod", ".xm", ".s3m", ".it",
    # libxmp-only tracker formats:
    ".med", ".okt", ".stm", ".mtm", ".669", ".far", ".ult",
    ".ptm", ".rtm", ".dmf", ".amf", ".dbm", ".mdl", ".psm",
    ".ams", ".dsm", ".gdm", ".imf", ".umx",
}

# Amiga/ST prefix form: "mod.name", "xm.name", "s3m.name", "it.name".
# The format is the prefix, not the extension — a file named
# "mod.song" is a MOD even though splitext gives ".song".
# Derived from MODULE_EXTS so the two stay in step.
_MODULE_PREFIXES = tuple(ext[1:] + "." for ext in sorted(MODULE_EXTS))


def _is_module_name(name):
    """True when `name` looks like a module file.

    Either the extension is in MODULE_EXTS ("song.mod") or the
    Amiga/ST prefix form ("mod.song", "xm.song", ...), optionally
    with one compression suffix ("song.mod.gz", "mod.song.zip"):
    compressed modules are expanded before parsing (see _expand).
    A bare archive name ("songs.zip") is not collected — it may
    hold many modules or none, which is a coverage decision, not
    a name check.  This is only a name check — the parser still
    decides by contents, so a non-module named "mod.readme" is
    collected and then skipped with a note, the same as a
    "song.mod" that is not a MOD.
    """
    lower = name.lower()
    # Standard compressed-tracker names: zip-compressed XM/S3M/IT/MOD.
    for suffix, base in ((".xmz", ".xm"), (".s3z", ".s3m"),
                         (".itz", ".it"), (".mdz", ".mod")):
        if lower.endswith(suffix):
            lower = lower[:-len(suffix)] + base
            break
    for suffix in (".gz", ".zip", ".bz2", ".xz", ".zst", ".zz"):
        if lower.endswith(suffix):
            lower = lower[:-len(suffix)]
            break
    if os.path.splitext(lower)[1] in MODULE_EXTS:
        return True
    return lower.startswith(_MODULE_PREFIXES)

# ---------------------------------------------------------------- MOD parsing

def _looks_like_15_sample_mod(raw):
    """Structural plausibility for magic-less 15-sample MODs.

    Without magic, a renamed XM/S3M/IT or a 31-sample MOD with
    unlisted magic would otherwise be pattern-walked at the
    15-sample offsets, aggregating garbage periods whenever
    byte 470 happened to be <= 128 (~50% for arbitrary data).
    Checks: song length 1..128, restart byte <= 127, every
    sample header sane (volume <= 64, finetune <= 15), order
    table pattern numbers fit the file size, and pattern cell
    periods are mostly in the Amiga range.
    """
    if len(raw) < 600:
        return False
    song_len = raw[470]
    if song_len == 0 or song_len > 128 or raw[471] > 127:
        return False
    sample_bytes = 0
    for i in range(15):
        entry = raw[20 + i * 30:20 + (i + 1) * 30]
        length, finetune, volume = struct.unpack(
            ">HBB", entry[22:26])
        if volume > 64 or finetune > 15:
            return False
        sample_bytes += length * 2
    order = raw[472:472 + song_len]
    n_patterns = max(order) + 1 if order else 0
    if 600 + n_patterns * 1024 + sample_bytes > len(raw) + 1024:
        return False
    # Pattern cells: period 0 or 113..856 (Amiga range, with
    # some slack).  Garbage data rarely satisfies this.
    cells = ok = 0
    for pat in set(order):
        base = 600 + pat * 1024
        for off in range(base, min(base + 1024, len(raw) - 3), 4):
            period = ((raw[off] & 0x0F) << 8) | raw[off + 1]
            cells += 1
            if period == 0 or 100 <= period <= 900:
                ok += 1
    return cells > 0 and ok / cells >= 0.95


def parse_mod_bytes(raw, label="<bytes>"):
    """Return (song_name, [sample, ...]) for ProTracker MOD bytes.

    Each sample dict: name, data (int8 numpy array, signed), length,
    loop_start, loop_len, volume, finetune.
    """
    if len(raw) < 1084:
        raise ValueError(f"{label}: too short for a MOD header ({len(raw)} bytes)")
    magic = raw[1080:1084]
    channels = _mod_magic_channels(magic)
    if channels:
        n_samples = 31
        header_end = _mod_header_end(magic)
    elif _looks_like_15_sample_mod(raw):
        # 15-sample SoundTracker format: no magic, 600-byte
        # header, structurally validated so renamed non-MODs
        # fall through to libxmp/trackmod instead of being
        # sliced at MOD offsets.
        n_samples, header_end = 15, 600
    else:
        raise ValueError(
            f"{label}: not a recognisable MOD "
            f"(magic {magic!r}, not plausible 15-sample)")
    song_name = raw[0:20].decode("latin-1").rstrip("\x00 ").strip()
    samples = []
    off = 20
    for _ in range(n_samples):
        entry = raw[off:off + 30]
        off += 30
        name = entry[0:22].decode("latin-1").rstrip("\x00 ").strip()
        length, finetune, volume, loop_start, loop_len = struct.unpack(
            ">HBBHH", entry[22:30])
        samples.append({
            "name": name, "length": length * 2, "finetune": finetune,
            "volume": volume, "loop_start": loop_start * 2,
            "loop_len": loop_len * 2, "data": None,
        })
    if n_samples == 31:
        song_len = raw[950]
        # pattern table at 952..1079, patterns follow the header;
        # pattern size scales with channel count (64 rows x
        # channels x 4 bytes) -- assuming 1024 extracted
        # pattern-area bytes as samples for 6/8-channel MODs.
        n_patterns = max(raw[952:952 + 128]) + 1 if song_len else 0
        data_off = header_end + n_patterns * 64 * channels * 4
    else:
        song_len = raw[470]
        n_patterns = max(raw[472:472 + 128]) + 1 if song_len else 0
        data_off = header_end + n_patterns * 1024
    for s in samples:
        n = s["length"]
        chunk = raw[data_off:data_off + n]
        data_off += n
        # ProTracker samples are signed 8-bit; pad a short final sample.
        arr = np.frombuffer(chunk, dtype=np.int8).astype(np.float64)
        if len(arr) < n:
            arr = np.pad(arr, (0, n - len(arr)))
        s["data"] = arr
    return song_name, samples


def parse_mod(path):
    with open(path, "rb") as f:
        return parse_mod_bytes(f.read(), path)


def _sample_hashes(s):
    """(sha256, reversed_sha256) for a parsed sample dict.

    Forward hash is the existing exact-dedup hash: SHA-256 of
    hash_bytes (16-bit quantised mono PCM) when present, else
    the raw int8 bytes (MOD).  Reversed hash is the same hash
    over the sample reversed in time, element-wise (int16
    elements for hash_bytes, int8 for MOD) — so an exact
    reversed copy of a sample hashes, forward, to the original
    sample's reversed_sha256, and exact reverse-matches are a
    join: a.reversed_sha256 = b.sha256.  Same cross-format
    caveat as the forward hash: identical audio in MOD int8
    and XM 16-bit encodings does not hash alike either way.
    """
    hash_bytes = s.get("hash_bytes")
    if hash_bytes:
        fwd = hashlib.sha256(hash_bytes).hexdigest()
        rev = hashlib.sha256(
            np.frombuffer(hash_bytes, dtype=np.int16)[::-1]
            .tobytes()).hexdigest()
    else:
        raw = s["data"].astype(np.int8).tobytes()
        fwd = hashlib.sha256(raw).hexdigest()
        rev = hashlib.sha256(raw[::-1]).hexdigest()
    return fwd, rev


def mod_pattern_periods(raw):
    """{slot: {period: plays}} from a MOD's patterns.

    Slot is 0-based, matching occurrences.slot.  A play is a
    pattern cell with a nonzero period, counted once per song
    position that plays it under Bxx/Dxx jump/break simulation
    (rows a break or jump skips are not counted; a pattern
    repeated in the order table counts repeatedly: it is
    played repeatedly).
    A cell with a period but sample number 0 reuses the
    channel's last sample, as ProTracker does; the last-sample
    state carries across rows and song positions.  The period
    is the intended-rate evidence: playback rate in Hz is
    3546895 / period (PAL), so period 428 is the 8287 Hz
    nominal rate, 678 is 0.63x, 190 is 2.25x.

    Raises ValueError for bytes that are not a recognisable
    MOD (31-sample magic unknown, or too short).
    """
    magic = raw[1080:1084] if len(raw) >= 1084 else b""
    channels = _mod_magic_channels(magic)
    if channels:
        header_end = _mod_header_end(magic)
        song_len_off, table_off = 950, 952
    elif _looks_like_15_sample_mod(raw):
        # 15-sample SoundTracker: no magic, always 4 channels,
        # structurally validated (see _looks_like_15_sample_mod)
        # so renamed non-MODs are not walked at these offsets.
        channels = 4
        header_end, song_len_off, table_off = 600, 470, 472
    else:
        raise ValueError("not a recognisable MOD "
                         "(no known magic, not plausible "
                         "15-sample)")
    song_len = raw[song_len_off]
    # Order table is physically 128 bytes; song_len > 128 is
    # garbage or a tracker extension -- clamp to the entries
    # that exist.  song_len 0 means no plays.  Either way the
    # module aggregates (possibly empty) and is marked done,
    # rather than failing and being retried every run.
    song_len = min(song_len, 128)
    order = raw[table_off:table_off + song_len]
    pattern_size = 64 * channels * 4
    counts = {}
    last_sample = [0] * channels
    # Simulate playback through Bxx position jumps and Dxx
    # pattern breaks, so rows that are never played are not
    # counted (measured on the 20 test MODs: a linear walk
    # counted 4.0% phantom plays, concentrated in files where a
    # break truncates a frequently ordered pattern).  B and D
    # on the same row combine: jump to position B, row D (D's
    # parameter is BCD).  Stop when a (position, row) repeats
    # (the song loops) or the order ends.  E6 pattern loops are
    # not simulated: they repeat played rows rather than
    # inventing unplayed ones, so they only underweight.
    visited = set()
    pos, row = 0, 0
    while pos < len(order):
        if (pos, row) in visited:
            break
        visited.add((pos, row))
        base = header_end + order[pos] * pattern_size
        if base + pattern_size > len(raw):
            break  # truncated pattern: stop, do not invent
        jump = break_row = None
        for ch in range(channels):
            if magic in (b"FLT8", b"EXO8"):
                # Two 4-channel pattern halves stored
                # sequentially: channels 0-3 in the first
                # 1024 bytes, 4-7 in the second.
                cell_off = (base + (ch // 4) * 1024
                            + (row * 4 + ch % 4) * 4)
            else:
                cell_off = base + (row * channels + ch) * 4
            cell = raw[cell_off:cell_off + 4]
            sample_no = (cell[0] & 0xF0) | (cell[2] >> 4)
            period = ((cell[0] & 0x0F) << 8) | cell[1]
            if sample_no:
                last_sample[ch] = sample_no
            if period and last_sample[ch]:
                slot = last_sample[ch] - 1
                per = counts.setdefault(slot, {})
                per[period] = per.get(period, 0) + 1
            effect, param = cell[2] & 0x0F, cell[3]
            if effect == 0x0B:
                jump = param
            elif effect == 0x0D:
                break_row = (param >> 4) * 10 + (param & 0x0F)
        if jump is not None or break_row is not None:
            pos = jump if jump is not None else pos + 1
            row = break_row if break_row is not None else 0
            if row >= 64:
                row = 0
        else:
            row += 1
            if row >= 64:
                pos, row = pos + 1, 0
    return counts


def parse_trackmod_bytes(data, name="module.xm"):
    """parse_trackmod from bytes, via a temp file (trackmod's
    load_module takes a path).  The suffix preserves the format
    hint from the (inner) file name."""
    import tempfile
    suffix = os.path.splitext(name)[1].lower() or ".mod"
    suffix = {".xmz": ".xm", ".s3z": ".s3m",
              ".itz": ".it", ".mdz": ".mod"}.get(suffix, suffix)
    fd, tmp = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return parse_trackmod(tmp)
    finally:
        os.unlink(tmp)


def parse_trackmod(path):
    """Return (song_name, [sample, ...]) for .xm/.s3m/.it via trackmod.

    Each sample dict matches parse_mod's shape, with two additions:
    "rate" (the sample's own playback rate in Hz, for fingerprint
    resampling and the WAV header) and "hash_bytes" (16-bit
    quantised PCM, used for exact dedup instead of the int8 bytes,
    because trackmod hands us normalised float PCM, not file bytes).

    "data" is float64 in the same int8 scale parse_mod uses
    (-128..127), so fingerprint(), unlooped() and write_wav()
    work unchanged: for 8-bit sources the values are exact
    integers; for 16-bit sources they carry the finer steps.
    Stereo samples (IT) are downmixed to mono by averaging the
    channels — the DB, fingerprints and WAVs are mono throughout.
    """
    import warnings
    from pathlib import Path
    from trackmod import load_module
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        module = load_module(Path(path))
    song_name = str(module.song.name or "").strip()
    samples = []
    for s in module.song.voices.samples:
        pcm = np.asarray(s.pcm, dtype=np.float64)
        if pcm.ndim == 2:  # stereo: downmix to mono
            pcm = pcm.mean(axis=1)
        pcm = pcm.ravel()
        hash_bytes = np.round(
            np.clip(pcm, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        loop = s.loop
        loop_start = int(loop.begin) if loop is not None else 0
        loop_end = int(loop.end) if loop is not None else 0
        samples.append({
            "name": str(s.name or "").strip(),
            "length": len(pcm), "finetune": int(s.finetune or 0),
            "volume": int(s.volume or 0),
            "loop_start": loop_start,
            "loop_len": max(0, loop_end - loop_start),
            "data": pcm * 128.0,
            "rate": int(s.rate) if s.rate else int(NOMINAL_RATE),
            "hash_bytes": hash_bytes,
        })
    return song_name, samples


# ---------------------------------------------------------------- libxmp
# Native (C) parser for .xm/.s3m/.it, replacing trackmod's
# pure-Python parse for those formats.  libxmp is ~65x faster
# (14ms vs 927ms per module on the test batch) because it
# decompresses IT samples and delta-decodes XM samples in C.
# It is used through ctypes — a small wrapper around ~6 calls —
# because its Python bindings (pyxmp) are stale (2013) and
# experimental.
#
# What libxmp gives, per sample: name, length (frames), loop
# points, flags (16-bit / loop / stereo) and a pointer to the raw
# PCM.  What it does NOT give: the sample's playback rate, its
# volume, or (for stereo IT samples) anything but the left
# channel.  Those come from the file headers, read directly below,
# using the same field offsets trackmod's own record definitions
# state, so the rate/name/volume match trackmod exactly:
#   * IT: rate = c5speed (@60 in the 80-byte IMPS header), 0 -> 8363
#   * S3M: rate = c2spd (@32 in the 80-byte instrument record),
#     0 -> 8363
#   * XM: rate = round(8363 * 2**((rel + finetune/128 + 12)/12))
#     from the sample header's relative note (@16) and finetune
#     (@13) — trackmod's tuned_rate with key=sounded=C-4.
#   * MOD samples have no rate; the scan uses NOMINAL_RATE
#     (8287 Hz, the PAL Amiga C-2 rate) for them, and .mod stays
#     on parse_mod.
# Names are decoded the way trackmod decodes them (bytes up to
# the first NUL, latin-1, stripped), which is why the header name
# is used rather than libxmp's: libxmp replaces NULs with spaces,
# so a name like "Hi hat\\0CyberZip" comes back with the junk
# attached.  (S3M sample names are empty in libxmp; the header
# name is the real one there too.)
# Stereo IT samples are the one case libxmp cannot do alone: it
# loads only the left channel (corr 1.000 with trackmod's left,
# ~0 with its right), while trackmod downmixes (L+R)/2.  For
# those samples the wrapper falls back to trackmod's read_sample
# on that one sample, so the downmix — and the hash — match
# exactly.  A stereo sample in any other format raises, so the
# whole module goes through trackmod instead.
# If libxmp is not installed, or a module fails to load through
# it, parse_libxmp raises and the caller falls back to
# parse_trackmod.

_LIBXMP = None          # cached CDLL, or None when unavailable
_LIBXMP_TRIED = False

_XMP_SAMPLE_16BIT = 0x01   # from /usr/include/xmp.h (libxmp 4.6)
_XMP_SAMPLE_LOOP = 0x02
_XMP_SAMPLE_STEREO = 0x80

# libxmp reference rate: the rate a header rate of 0 is read as
# (trackmod's REFERENCE_RATE, spec/pitch.py).  Distinct from this
# file's NOMINAL_RATE (8287, PAL C-2), which is the MOD convention.
_XMP_REFERENCE_RATE = 8363


def _load_libxmp():
    """The libxmp shared library, or None when it cannot be loaded."""
    global _LIBXMP, _LIBXMP_TRIED
    if _LIBXMP_TRIED:
        return _LIBXMP
    _LIBXMP_TRIED = True
    import ctypes
    for name in ("libxmp.so.4", "libxmp.so", "libxmp.so.0"):
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        lib.xmp_create_context.restype = ctypes.c_void_p
        lib.xmp_load_module.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.xmp_load_module_from_memory.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
        lib.xmp_get_module_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.xmp_release_module.argtypes = [ctypes.c_void_p]
        lib.xmp_free_context.argtypes = [ctypes.c_void_p]
        _LIBXMP = lib
        return lib
    _LIBXMP = None
    return None


def _decode_name(raw):
    """A fixed-width name field, the way trackmod decodes it:
    bytes up to the first NUL, latin-1, stripped."""
    return raw.split(b"\x00", 1)[0].decode("latin-1", errors="replace").strip()


def _xm_rate(relative_note, finetune):
    """An XM sample's rate from its header transposition.

    trackmod's tuned_rate with key=sounded=Note(RATE_NOTE=60):
    rate = round(8363 * 2**((rel + finetune/128 + 12)/12)).
    relative_note and finetune are signed bytes.
    """
    import math
    return round(_XMP_REFERENCE_RATE * 2 ** (
        (relative_note + finetune / 128.0 + 12) / 12))


def _it_header_info(data):
    """Per-sample header info for an IT file, or None if not IT.

    Reads the sample-offset table from the file header, then each
    80-byte IMPS sample header.  Offsets are trackmod's own record
    (trackers/it/layout/sample.py): flags @18, default_volume @19,
    name @20 (26 bytes), convert @46, length @48, loop_begin @52,
    loop_end @56, c5speed @60, sample_pointer @72.  Each entry is
    {rate, name, volume, stereo, offset}; empty slots (offset 0,
    or a header past the end of the file, which trackmod reads as
    empty) get a placeholder.
    """
    import struct
    if data[:4] != b"IMPM" or len(data) < 0xC0:
        return None
    ordnum, insnum, smpnum, _patnum = struct.unpack_from("<HHHH", data, 0x20)
    base = 0xC0 + ordnum + 4 * insnum
    out = []
    for i in range(smpnum):
        off = base + 4 * i
        if off + 4 > len(data):
            return None
        so = struct.unpack_from("<I", data, off)[0]
        if so == 0 or so + 80 > len(data):
            out.append({"rate": _XMP_REFERENCE_RATE, "name": "",
                        "volume": 0, "stereo": False, "offset": 0,
                        "format": "it"})
            continue
        hdr = data[so:so + 80]
        if hdr[:4] != b"IMPS":
            return None
        c5 = struct.unpack_from("<I", hdr, 60)[0]
        out.append({
            "format": "it",
            "rate": c5 if c5 > 0 else _XMP_REFERENCE_RATE,
            "name": _decode_name(hdr[20:46]),
            "volume": hdr[19],
            # IT sample-header flags (trackmod's SampleFlag): bit 0
            # data, bit 1 16-bit, bit 2 STEREO, bit 3 compressed,
            # bit 4 loop.  So stereo is 0x04, not 0x02 — 0x02 is
            # the 16-bit bit, and using it routes every 16-bit
            # sample through trackmod's slow read_sample.
            "stereo": bool(hdr[18] & 0x04),
            "offset": so,
        })
    return out


def _s3m_header_info(data):
    """Per-sample header info for an S3M file, or None if not S3M.

    Instruments are found via the parapointer table, which sits
    after the 96-byte header AND the order table (ordnum bytes):
    insnum 2-byte entries, each *16 is a file offset.  Each
    80-byte instrument record (trackers/s3m/layout/instrument.py):
    length @16, loop_begin @20, loop_end @24, volume @28, pack
    @30, flags @31, c2spd @32, name @48 (28 bytes).  S3M
    instruments are samples 1:1.
    """
    import struct
    if len(data) < 0x60 or data[0x2C:0x30] != b"SCRM":
        return None
    _ordnum, insnum, _patnum = struct.unpack_from("<HHH", data, 0x20)
    # The order table (ordnum bytes) sits between the 96-byte header
    # and the parapointer tables; the instrument parapointers follow
    # it, not the header directly.
    base = 0x60 + _ordnum
    out = []
    for i in range(insnum):
        off = base + 2 * i
        if off + 2 > len(data):
            return None
        so = struct.unpack_from("<H", data, off)[0] * 16
        if so == 0 or so + 80 > len(data):
            out.append({"rate": _XMP_REFERENCE_RATE, "name": "",
                        "volume": 0, "stereo": False, "offset": 0,
                        "format": "s3m"})
            continue
        hdr = data[so:so + 80]
        c2 = struct.unpack_from("<I", hdr, 32)[0]
        out.append({
            "format": "s3m",
            "rate": c2 if c2 > 0 else _XMP_REFERENCE_RATE,
            "name": _decode_name(hdr[48:76]),
            "volume": hdr[28],
            "stereo": bool(hdr[31] & 0x02),
            "offset": so,
        })
    return out


def _song_name(data):
    """A module's song name from its file header, the way trackmod reads it.

    libxmp replaces high bytes with '.', so its song name differs
    from trackmod's (latin-1) on names with accented characters
    ("MEL  úNúEúMúEúSúIúSú" vs "MEL  .N.E.M.E.S.I.S.").
    Returns None when the format is not recognised.
    """
    if data[:4] == b"IMPM":
        return _decode_name(data[4:30])
    if data[:17] == b"Extended Module: ":
        return _decode_name(data[17:37])
    if len(data) >= 0x30 and data[0x2C:0x30] == b"SCRM":
        return _decode_name(data[0:28])
    return None


def _xm_header_info(data):
    """Per-sample header info for an XM file, or None if not XM.

    Walks the file: 336-byte header, then each pattern (9-byte
    header + packed data), then each instrument.  An instrument
    header is 263 bytes when it carries samples (keymap +
    envelopes) and 29 when it is an empty stub, and the size field
    says which; the sample headers follow the instrument header,
    each sample_header_size bytes (the field at offset 29, 40 in
    XM 1.04).  Sample header layout is trackmod's
    (trackers/xm/layout/sample.py): length @0, loop_begin @4,
    loop_length @8, volume @12, finetune @13 (signed), type @14,
    panning @15, relative_note @16 (signed), name @18 (22 bytes).
    XM samples are never stereo.
    """
    import struct
    if data[:17] != b"Extended Module: " or len(data) < 336:
        return None
    npat, ninst = struct.unpack_from("<HH", data, 70)
    pos = 336
    for _ in range(npat):
        if pos + 9 > len(data):
            return None
        plen, _ptype, _rows, packed = struct.unpack_from("<IBHH", data, pos)
        pos += plen + packed
        if pos > len(data):
            return None
    out = []
    for _ in range(ninst):
        if pos + 29 > len(data):
            return None
        hsize = struct.unpack_from("<I", data, pos)[0]
        nsm = struct.unpack_from("<H", data, pos + 27)[0]
        if hsize < 29 or pos + hsize > len(data):
            return None
        # The instrument header is 263 bytes when it carries samples
        # (keymap + envelopes) and 29 when it is an empty stub, and
        # the size field says which; the sample headers follow the
        # header, each sample_header_size bytes (the field at
        # offset 29, 40 in XM 1.04).  Trusting a fixed 29 here is
        # wrong in both directions: it lands inside the keymap of
        # a full header and past the end of a stub.
        if hsize >= 33:
            shsize = struct.unpack_from("<I", data, pos + 29)[0]
        else:
            shsize = 40
        if shsize < 40 or shsize > 64:
            shsize = 40
        spos = pos + hsize
        data_skip = 0
        for _ in range(nsm):
            if spos + shsize > len(data):
                return None
            hdr = data[spos:spos + shsize]
            finetune = struct.unpack_from("<b", hdr, 13)[0]
            rel = struct.unpack_from("<b", hdr, 16)[0]
            out.append({
                "format": "xm",
                "rate": _xm_rate(rel, finetune),
                "name": _decode_name(hdr[18:40]),
                "volume": hdr[12],
                "stereo": False,
                "offset": spos,
            })
            # The sample waveforms follow the sample headers, then
            # the next instrument.  The length field counts bytes
            # of waveform (trackmod's stored_bytes), so the skip is
            # the sum of the length fields, whatever the depth.
            data_skip += struct.unpack_from("<I", hdr, 0)[0]
            spos += shsize
        pos = spos + data_skip
    return out


def _header_info(data):
    """Per-sample header info (rate, name, volume, stereo, offset).

    Tries the IT, S3M and XM readers in turn; returns None when
    none recognises the file (the caller then uses libxmp's own
    values and the nominal rate).
    """
    for reader in (_it_header_info, _s3m_header_info, _xm_header_info):
        info = reader(data)
        if info is not None:
            return info
    return None


def _xmp_read_module(lib, data):
    """(song_name, [raw sample, ...]) for `data` via libxmp.

    `data` is the module file's bytes.  The module is loaded from
    memory so the caller reads the file once (the same bytes are
    also used for the header info above).  Each raw sample is a
    dict: name (libxmp's, latin-1, unstripped), length (frames),
    lps/lpe (loop points), flg, data (raw PCM bytes).  A stereo
    sample's data is one channel's worth here (libxmp loads the
    left channel only); the wrapper replaces stereo samples via
    trackmod below.
    Reads are by raw address + struct.unpack — never ctypes
    Structure views: xmp_get_module_info writes a 56-byte struct,
    and a truncated Structure declaration overflows the heap and
    segfaults later at GC (found while probing, 2026-12-06).
    Offsets from /usr/include/xmp.h (libxmp 4.6):
      module_info: mod pointer @24 (struct is 56 bytes)
      module: name[64] @0, smp @144, xxs pointer @192
      sample (56 bytes): name[32] @0, len @32, lps @36, lpe @40,
        flg @44, data pointer @48
    """
    import ctypes
    import struct
    buf = ctypes.create_string_buffer(data, len(data))
    ctx = lib.xmp_create_context()
    if not ctx:
        raise RuntimeError("libxmp: xmp_create_context failed")
    try:
        ret = lib.xmp_load_module_from_memory(
            ctx, ctypes.cast(buf, ctypes.c_void_p), len(data))
        if ret != 0:
            raise RuntimeError(f"libxmp: load failed ({ret})")
        info = ctypes.create_string_buffer(64)  # real struct: 56 bytes
        lib.xmp_get_module_info(ctx, info)
        mod_addr = struct.unpack_from("<Q", info.raw, 24)[0]
        mod_raw = ctypes.string_at(mod_addr, 200)
        song_name = mod_raw[:64].split(b"\x00")[0].decode("latin-1")
        smp = struct.unpack_from("<i", mod_raw, 144)[0]
        xxs_addr = struct.unpack_from("<Q", mod_raw, 192)[0]
        samples = []
        for i in range(smp):
            s_raw = ctypes.string_at(xxs_addr + i * 56, 56)
            name = s_raw[:32].split(b"\x00")[0].decode("latin-1")
            ln, lps, lpe, flg = struct.unpack_from("<iiii", s_raw, 32)
            data_ptr = struct.unpack_from("<Q", s_raw, 48)[0]
            nbytes = ln * (2 if (flg & _XMP_SAMPLE_16BIT) else 1)
            pcm = bytes(ctypes.string_at(data_ptr, nbytes)) \
                if data_ptr and nbytes else b""
            samples.append({"name": name, "length": ln, "lps": lps,
                            "lpe": lpe, "flg": flg, "data": pcm})
        return song_name, samples
    finally:
        lib.xmp_release_module(ctx)
        lib.xmp_free_context(ctx)


def _libxmp_sample(r, h):
    """A sample dict in parse_trackmod's shape, from libxmp's raw sample.

    `r` is libxmp's raw sample; `h` is the header info for this
    slot (rate, name, volume), or None when the headers could not
    be read.  The float PCM is trackmod's dequantize scale
    (int/128 for 8-bit, int/32768 for 16-bit), so the hash below
    reproduces trackmod's exactly.
    """
    flg = r["flg"]
    if flg & _XMP_SAMPLE_16BIT:
        pcm = np.frombuffer(r["data"], dtype="<i2").astype(np.float64) \
            / 32768.0
    else:
        pcm = np.frombuffer(r["data"], dtype=np.int8).astype(np.float64) \
            / 128.0
    hash_bytes = np.round(
        np.clip(pcm, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
    if h is not None:
        name, rate, volume = h["name"], h["rate"], h["volume"]
    else:
        name, rate, volume = r["name"].strip(), int(NOMINAL_RATE), 0
    if flg & _XMP_SAMPLE_LOOP:
        loop_start = r["lps"]
        loop_len = max(0, r["lpe"] - r["lps"])
    else:
        loop_start, loop_len = 0, 0
    return {
        "name": name,
        "length": len(pcm), "finetune": 0,
        "volume": int(volume),
        "loop_start": int(loop_start),
        "loop_len": int(loop_len),
        "data": pcm * 128.0,
        "rate": int(rate),
        "hash_bytes": hash_bytes,
    }


def _trackmod_stereo_sample(data, offset):
    """One IT sample via trackmod, for stereo samples libxmp cannot do.

    Returns a sample dict in parse_trackmod's shape, or None when
    trackmod cannot read it (the caller then uses libxmp's data,
    which is the left channel only).
    """
    try:
        from trackmod.trackers.it.samples.parser import read_sample
        from trackmod.core.repairs.report import Repairs
        s = read_sample(data, offset=offset, subject="libxmp fallback",
                        repairs=Repairs())
    except Exception:
        return None
    pcm = np.asarray(s.pcm, dtype=np.float64)
    if pcm.ndim == 2:
        pcm = pcm.mean(axis=1)
    pcm = pcm.ravel()
    hash_bytes = np.round(
        np.clip(pcm, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
    loop = s.loop
    loop_start = int(loop.begin) if loop is not None else 0
    loop_end = int(loop.end) if loop is not None else 0
    return {
        "name": str(s.name or "").strip(),
        "length": len(pcm), "finetune": int(getattr(s, "finetune", 0) or 0),
        "volume": int(s.volume or 0),
        "loop_start": loop_start,
        "loop_len": max(0, loop_end - loop_start),
        "data": pcm * 128.0,
        "rate": int(s.rate) if s.rate else _XMP_REFERENCE_RATE,
        "hash_bytes": hash_bytes,
    }


def parse_libxmp_bytes(data):
    """Return (song_name, [sample, ...]) for .xm/.s3m/.it via libxmp.

    Same shape as parse_trackmod (name, data in int8 scale, length,
    loop_start, loop_len, rate, volume, finetune, hash_bytes), so
    the scan, the AI pass and the fingerprint code work unchanged.
    libxmp is the fast path; the sample rate, name and volume come
    from the file headers (see _header_info), and stereo IT samples
    fall back to trackmod's read_sample for that one sample (libxmp
    loads only the left channel).  Raises when libxmp is not
    installed or the module will not load — the caller falls back
    to parse_trackmod.
    """
    lib = _load_libxmp()
    if lib is None:
        raise RuntimeError("libxmp is not installed")
    song_name, raw = _xmp_read_module(lib, data)
    hdr_name = _song_name(data)
    if hdr_name is not None:
        song_name = hdr_name
    info = _header_info(data)
    samples = []
    for i, r in enumerate(raw):
        h = info[i] if info is not None and i < len(info) else None
        if h is not None and h.get("stereo"):
            if h.get("format", "it") == "it":
                s = _trackmod_stereo_sample(data, h["offset"])
                if s is not None:
                    samples.append(s)
                    continue
            # A stereo sample in a format without a per-sample
            # trackmod fallback: give up on libxmp for this module
            # so the whole thing goes through trackmod instead.
            raise RuntimeError("libxmp: stereo sample in non-IT module")
        samples.append(_libxmp_sample(r, h))
    return song_name.strip(), samples


def parse_libxmp(path):
    with open(path, "rb") as f:
        return parse_libxmp_bytes(f.read())


def _libmagic_desc(path):
    """libmagic's one-line description of `path` (the `file`
    command), or None if it cannot be run.  A second opinion for
    files no parser could read: when it says the file is text,
    the file is a readme or note that was collected by name (e.g.
    a `mod.` prefix) and is not a module worth revisiting.  It is
    only a second opinion — libmagic misidentifies tracker formats
    (it has no entry for several libxmp-only ones), so the parsers
    decide and this only comments.
    """
    import subprocess
    try:
        # -z: look inside compressed data, so a gzipped readme
        # reports as text and a compressed module by its inner
        # type, not just "gzip compressed data".
        r = subprocess.run(["file", "--brief", "-z", path],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    desc = r.stdout.strip()
    # `file` reports a missing/unreadable file on stdout with a
    # zero exit code, so filter that out rather than reporting it
    # as the file's type.
    if not desc or desc.startswith("cannot open"):
        return None
    return desc


MAX_EXPANDED_BYTES = 256 * 1024 * 1024


def _capped(expanded, name):
    if len(expanded) > MAX_EXPANDED_BYTES:
        raise ValueError(
            f"{name}: expanded size exceeds "
            f"{MAX_EXPANDED_BYTES // (1024 * 1024)} MiB cap")
    return expanded


def _decompress_once(data, name):
    """One decompression layer: (expanded, inner_name), or None
    when `data` carries no recognised compression magic.  Raises
    when the magic matches but the data will not expand (corrupt
    or truncated), so the caller records a failure rather than
    feeding compressed bytes to the parsers.  A zip/deflate
    archive expands only when it holds a single module (or a
    single file): a multi-module archive is a collection, not a
    module, and is reported as a failure for a later archive
    pass rather than silently taking one entry.  Each layer is
    streamed with a MAX_EXPANDED_BYTES cap (reading cap+1 bytes),
    so a decompression bomb raises a recorded failure instead of
    allocating gigabytes and dying unrecorded."""
    import bz2
    import gzip
    import io
    import lzma
    import zipfile
    import zlib
    lower = name.lower()
    if data[:2] == b"\x1f\x8b":  # gzip
        inner = name[:-3] if lower.endswith(".gz") else name
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as g:
            return _capped(g.read(MAX_EXPANDED_BYTES + 1), name), inner
    if data[:4] in (b"PK\x03\x04", b"PK\x05\x06"):  # zip / deflate
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            entries = [i for i in z.infolist() if not i.is_dir()]
            modules = [i for i in entries
                       if _is_module_name(os.path.basename(i.filename))]
            if len(modules) == 1:
                pick = modules[0]
            elif len(entries) == 1:
                pick = entries[0]
            else:
                raise ValueError(
                    f"archive with {len(entries)} entries "
                    f"({len(modules)} modules): not a single module")
            if pick.file_size > MAX_EXPANDED_BYTES:
                raise ValueError(
                    f"{name}: zip entry expanded size "
                    f"{pick.file_size} exceeds "
                    f"{MAX_EXPANDED_BYTES // (1024 * 1024)} MiB cap")
            with z.open(pick) as entry:
                return (_capped(entry.read(MAX_EXPANDED_BYTES + 1), name),
                        os.path.basename(pick.filename))
    if data[:3] == b"BZh" and data[3:4].isdigit():  # bzip2
        inner = name[:-4] if lower.endswith(".bz2") else name
        return (_capped(bz2.BZ2Decompressor().decompress(
                    data, MAX_EXPANDED_BYTES + 1), name), inner)
    if data[:6] == b"\xfd7zXZ\x00":  # xz
        inner = name[:-3] if lower.endswith(".xz") else name
        return (_capped(lzma.LZMADecompressor().decompress(
                    data, MAX_EXPANDED_BYTES + 1), name), inner)
    if data[:4] == b"\x28\xb5\x2f\xfd":  # zstd
        try:
            from compression import zstd
        except ImportError:
            try:
                import zstandard as zstd
            except ImportError:
                raise ValueError(
                    "zstd-compressed module: no zstd decoder "
                    "(needs Python 3.14+ or the zstandard package)")
        inner = name[:-4] if lower.endswith(".zst") else name
        try:
            expanded = zstd.decompress(
                data, max_output_size=MAX_EXPANDED_BYTES + 1)
        except TypeError:
            expanded = zstd.decompress(data)
        return _capped(expanded, name), inner
    if (len(data) >= 2 and data[0] == 0x78
            and (data[0] * 256 + data[1]) % 31 == 0):  # zlib
        return (_capped(zlib.decompressobj().decompress(
                    data, MAX_EXPANDED_BYTES + 1), name), name)
    return None


def _expand(data, name):
    """Expand up to 4 nested compression layers (zip of gzip,
    etc.): (expanded_bytes, inner_name).  Uncompressed data is
    returned unchanged.  A 31-sample MOD magic at offset 1080
    short-circuits: the song title could otherwise alias a
    compression magic."""
    for _ in range(4):
        if len(data) >= 1084 and _mod_magic_channels(data[1080:1084]):
            break
        step = _decompress_once(data, name)
        if step is None:
            break
        data, name = step
    return data, name


def _read_expanded(path):
    """(expanded_bytes, inner_name) for a module file, expanding
    gzip/zip/deflate/bzip2/xz/zstd/zlib layers first.  The hash
    recorded for a module is over these expanded bytes, so the
    same module stored plain, gzipped and zipped is one module."""
    with open(path, "rb") as f:
        raw = f.read()
    return _expand(raw, os.path.basename(path))


def _parse_module_bytes(data, name):
    """(song_name, [sample, ...]) for expanded module bytes.

    Dispatch as _parse_module, with `name` the inner file name
    (after decompression) deciding the .mod/mod. fast path."""
    if data.startswith(b".DelekDefleMask."):
        # Extension collision: .dmf is both X-Tracker (libxmp
        # reads it) and DefleMask (zlib-compressed chip format,
        # FM/PSG instruments, no PCM samples to extract).  Name
        # it plainly so the failure record says why.
        raise ValueError(
            "DefleMask module (chip format, not X-Tracker DMF): "
            "no PCM samples")
    lower = name.lower()
    ext = os.path.splitext(lower)[1]
    if ext in (".mod", ".mdz") or lower.startswith("mod."):
        try:
            return parse_mod_bytes(data, name)
        except Exception:
            pass  # misnamed: fall through to content-based parsers
    try:
        return parse_libxmp_bytes(data)
    except Exception:
        return parse_trackmod_bytes(data, name)


def _parse_module(path):
    """(song_name, [sample, ...]) for a module, by extension and contents.

    Compressed modules (gzip, zip/deflate, bzip2, xz, zstd, zlib)
    are expanded first and parsed from the expanded bytes.
    .mod goes through parse_mod (hand-rolled, exact, fast); a .mod
    that is not really a MOD falls through to the content-based
    parsers.  .xm/.s3m/.it and the other libxmp formats (and
    misnamed .mod) go through libxmp when it is available, else
    trackmod.  The Amiga/ST prefix form
    ("mod.song") is treated the same as the extension form: a
    "mod." prefix goes through parse_mod first, so its samples
    hash the same way as a ".mod" copy of the same file, and
    "xm."/"s3m."/"it." go straight to the content-based parsers,
    like their extension forms.  Raises when no parser can read
    the file, so the caller's skip logic still applies.  This is
    the single dispatch point: the scan and _extract_sample_audio
    both use it.
    """
    data, name = _read_expanded(path)
    return _parse_module_bytes(data, name)


def unlooped(data, loop_start, loop_len):
    """One pass through a sample: body + a single loop iteration.

    Transcription/classification should hear the sound once, not the
    loop cycling forever.
    """
    if loop_len > 2 and loop_start + loop_len <= len(data):
        return np.concatenate([data[:loop_start],
                                data[loop_start:loop_start + loop_len]])
    return data


# ---------------------------------------------------------------- fingerprint

def _resample(x, src_rate, dst_rate):
    if src_rate == dst_rate or len(x) < 2:
        return x
    n_out = max(1, int(round(len(x) * dst_rate / src_rate)))
    idx = np.linspace(0, len(x) - 1, n_out)
    return np.interp(idx, np.arange(len(x)), x)


def _robust_normalise(x):
    """Gain-invariant scaling that survives clipping.

    Scale by the 95th percentile of |x|, not the peak: a clipped copy
    has its peak pinned at full scale while its body is unchanged, so
    peak normalisation would shrink it relative to the original.
    """
    scale = np.percentile(np.abs(x), 95)
    if scale <= 0:
        return x
    return x / scale


# log-spaced band edges over the FFT bins (0..4 kHz), computed once:
# log-spaced edges collide at low bins; force strictly increasing.
_EDGES = np.logspace(0, math.log10(129), FPRINT_BANDS + 1).astype(int)
for _i in range(1, len(_EDGES)):
    _EDGES[_i] = max(_EDGES[_i], _EDGES[_i - 1] + 1)
_EDGES[-1] = 129
_EDGES = np.clip(_EDGES, 0, 129)
_BAND_LO = _EDGES[:-1]
_BAND_HI = np.maximum(_EDGES[1:], _EDGES[:-1] + 1)
_BAND_W = (_BAND_HI - _BAND_LO).astype(np.float64)


def fingerprint(data, src_rate=NOMINAL_RATE):
    """Time-normalised log-spectral fingerprint, L2-normalised.

    Returns a float32 vector of FPRINT_FRAMES * FPRINT_BANDS.

    Vectorised: the STFT is one rfft over the whole frame matrix
    and the band means are one cumsum, not a Python loop per frame
    and per band.  That loop was the per-sample bottleneck — about
    7 ms for a typical 8k sample, 49 ms for a 65k one — and the
    vectorised form is ~10x faster with cosines > 0.999 against
    the old implementation on the test batch.
    """
    x = _robust_normalise(_resample(data, src_rate, FPRINT_RATE))
    if len(x) < 256:
        x = np.pad(x, (0, 256 - len(x)))
    # STFT, 256-sample Hann frames, 50% overlap, all frames at once.
    win = np.hanning(256)
    frames = np.lib.stride_tricks.sliding_window_view(x, 256)[::128] * win
    mag = np.abs(np.fft.rfft(frames, axis=1))[:, :129] + 1e-6
    logmag = np.log(mag)
    # Band means via cumsum over bins: mean(lo:hi) for all frames/bands.
    csum = np.concatenate(
        [np.zeros((logmag.shape[0], 1)), np.cumsum(logmag, axis=1)], axis=1)
    spec = (csum[:, _BAND_HI] - csum[:, _BAND_LO]) / _BAND_W
    # Remove the GLOBAL mean only: gain adds the same constant to every
    # log band, so this kills gain while keeping the spectral shape
    # (which band is loud relative to which) -- that shape IS the
    # identity.  Removing the mean per band instead would leave only
    # tiny temporal wobble, which 8-bit quantisation noise then swamps.
    spec -= spec.mean()
    # time-normalise to a fixed frame count: resampling / time-stretch
    # changes duration, not the sequence of spectra.
    idx = np.linspace(0, spec.shape[0] - 1, FPRINT_FRAMES)
    normed = np.stack([np.interp(idx, np.arange(spec.shape[0]), spec[:, b])
                       for b in range(FPRINT_BANDS)], axis=1)
    vec = normed.astype(np.float32).ravel()
    nrm = np.linalg.norm(vec)
    return vec / nrm if nrm > 0 else vec


def waveform_fingerprint(data, src_rate=NOMINAL_RATE, n_points=512):
    """Time-normalised waveform fingerprint.

    Interpolating the waveform itself to a fixed number of points makes
    it invariant to resampling / time-stretch: a resampled copy has the
    same number of cycles, just spread over more samples, so after
    time-normalisation the two waveforms line up sample-for-sample.
    The spectral fingerprint above is *not* invariant to that, because
    stretching shifts every frequency down.  Mean removal + L2
    normalisation make it gain-invariant; clipping only flattens peaks.
    """
    try:
        x = _robust_normalise(_resample(data, src_rate, FPRINT_RATE))
    except ValueError:
        # Over the resample limit: the fingerprint only needs
        # n_points values, so interpolate the original directly
        # rather than failing the scan on one huge sample.
        x = _robust_normalise(np.asarray(data, dtype=np.float64))
    if len(x) < 2:
        return np.zeros(n_points, dtype=np.float32)
    idx = np.linspace(0, len(x) - 1, n_points)
    vec = np.interp(idx, np.arange(len(x)), x).astype(np.float64)
    vec -= vec.mean()
    nrm = np.linalg.norm(vec)
    return (vec / nrm).astype(np.float32) if nrm > 0 else vec.astype(np.float32)


def pack_waveform_fp(vec):
    """512 float32 -> 512 int8 bytes, scaled to the vector max.

    Cosine is scale-invariant and readers renormalise, so the
    per-vector scale need not be stored.  Packed cosine against
    the original is >0.999 for typical fingerprints.
    """
    peak = float(np.max(np.abs(vec))) if len(vec) else 0.0
    if peak == 0:
        return bytes(len(vec))
    return np.round(vec / peak * 127).astype(np.int8).tobytes()


def unpack_waveform_fp(blob):
    """Stored waveform_fp -> unit float32 vector.

    Accepts both the packed int8 form (512 bytes, current) and
    the legacy float32 form (2048 bytes), so readers work
    before, during and after the conversion.
    """
    if not blob:
        return np.zeros(512, dtype=np.float32)
    if len(blob) == 512:
        vec = np.frombuffer(blob, dtype=np.int8).astype(np.float32)
    else:
        vec = np.frombuffer(blob, dtype=np.float32).copy()
    nrm = float(np.linalg.norm(vec))
    return vec / nrm if nrm > 0 else vec


def cosine(a, b):
    return float(np.dot(a, b))


# ------------------------------------------------------- Progress reporting
#
# Throttled progress reporting, shared by the scan, the AI pass and
# backfill.  A small experiment first built in proactivity/periodic.py;
# copied here verbatim so this single-file script stays self-contained.
# format_fn takes ONE argument, a Progress object: i is the 1-based
# item number, total is len(iterable) (None if it has no length) and
# value is the current item.  Derived values are properties (percent,
# elapsed, throughput, eta, elapsed_mmss, eta_mmss), so no call site
# recomputes them.  The line prints with '\r' at most once per
# min_interval seconds; the finally block re-prints the final line
# with the last item as value, followed by '\n', on completion or
# on exception.  An empty iterable prints nothing.
def _mmss(seconds):
    """Format seconds as a clock string: "2:30", "1:01:01", "--:--".

    None (unknown) renders as "--:--". Under an hour it is M:SS;
    at an hour or more it extends to H:MM:SS.
    """
    if seconds is None:
        return "--:--"
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class Progress:
    """One snapshot of a progress loop, passed to the format lambda.

    i/total/value are the item number (1-based), the total (None if
    the iterable has no length) and the current item. The derived
    values are properties, so no call site recomputes them: percent,
    elapsed (seconds), throughput (items/s), eta (seconds remaining,
    None if it can't be estimated). The string versions are named
    for their format (_mmss, the clock format), not _str, which
    could be anything. The object holds the start time, so the
    derived values use one consistent monotonic clock and the
    lambda never touches time itself.
    """

    def __init__(self, i, total, value, t0):
        self.i = i
        self.total = total
        self.value = value
        self._t0 = t0

    @property
    def percent(self):
        if not self.total:
            return 0.0
        return 100.0 * self.i / self.total

    @property
    def elapsed(self):
        return time.monotonic() - self._t0

    @property
    def throughput(self):
        return self.i / max(self.elapsed, 0.1)

    @property
    def eta(self):
        # Seconds remaining, or None if it can't be estimated.
        if not self.total or self.i == 0:
            return None
        rate = self.throughput
        return (self.total - self.i) / rate if rate > 0 else None

    @property
    def elapsed_mmss(self):
        return _mmss(self.elapsed)

    @property
    def eta_mmss(self):
        return _mmss(self.eta)


def throttled_progress(on_update, *, min_interval=0.5, every=100):
    """Return an update(done, total=None) that throttles on_update.

    Calls on_update when any of these hold: `every` calls have passed,
    `min_interval` seconds have elapsed since the last call, the call
    is terminal (done == total, or done + 1 == total for a 0-based
    caller whose last index is len - 1).
    """
    last = time.monotonic()  # first call must not fire on the time check
    count = 0
    last_done = None
    last_total = None

    def update(done, total=None):
        nonlocal last, count, last_done, last_total
        count += 1
        last_done, last_total = done, total
        now = time.monotonic()
        if (count % every == 0
                or now - last >= min_interval
                or done == total
                or (total is not None and done + 1 == total)):
            last = now
            on_update(done, total)

    def flush():
        if last_done is not None:
            on_update(last_done, last_total)

    update.flush = flush
    return update


class _Periodic:
    """Context-manager form: see periodic()."""

    def __init__(self, format_fn, *, min_interval=0.5, every=100,
                 stream=None):
        self._format_fn = format_fn
        self._stream = stream if stream is not None else sys.stdout
        self._last_i = None
        self._printed = False
        self._update = throttled_progress(
            self._print, min_interval=min_interval, every=every)

    def _print(self, done, total=None):
        self._stream.write("\r" + self._format_fn(done))
        self._stream.flush()
        self._printed = True

    def __call__(self, i):
        self._last_i = i
        self._update(i)

    update = __call__

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._last_i is not None:
            # Final line with the true (latest) state, then newline
            # whether we finished or are unwinding on an exception.
            self._stream.write("\r" + self._format_fn(self._last_i))
            self._stream.write("\n")
            self._stream.flush()
            self._printed = True
        # Do not suppress the exception, if any.  This must not be
        # in a finally block: a return there swallows any exception
        # raised by the writes above (Python 3.14 warns about it),
        # which is the opposite of what this line is for.
        return False


def periodic(format_fn, *, min_interval=0.5, every=100, stream=None):
    """Context manager printing format_fn(i) throttled, '\\r' in-loop.

    On exit (completion or exception) re-prints the final line and
    ends it with '\\n'. Prints nothing if update() was never called.
    """
    return _Periodic(format_fn, min_interval=min_interval, every=every,
                     stream=stream)


def periodic_iter(iterable, format_fn, *, min_interval=0.5, every=100,
                  stream=None):
    """Yield (i, item) pairs, printing format_fn(i) throttled.

    `i` is 1-based (the number completed), so the final line
    reads [len/total], not [len-1/total]. Same final re-print
    + '\\n' in a finally block as periodic(); exceptions
    propagate; an empty iterable prints nothing.
    """
    stream = stream if stream is not None else sys.stdout
    last_i = None
    try:
        with periodic(format_fn, min_interval=min_interval, every=every,
                      stream=stream) as progress:
            for i, item in enumerate(iterable, 1):
                last_i = i
                progress(i)
                yield i, item
    finally:
        # periodic's __exit__ already did the final re-print + '\n'
        # when the loop ran at least once; nothing extra to do here,
        # and nothing at all for an empty iterable.
        pass


def progress(iterable, format_fn, *, min_interval=0.5, stream=None):
    """Yield items, printing format_fn(Progress(...)) throttled.

    format_fn takes exactly one argument, a Progress object: i is
    the 1-based item number, total is len(iterable) (None if the
    iterable has no length), and value is the current item. Derived
    values are properties on the object (percent, elapsed,
    throughput, eta, elapsed_mmss, eta_mmss), so no call site
    recomputes them. The line is printed with '\r' while running,
    at most once per min_interval seconds (the first print waits
    min_interval after the loop starts); the finally block
    re-prints the final line with the last item as value, followed
    by '\n', on completion or on exception. An empty iterable
    prints nothing at all. Exceptions propagate.
    """
    stream = stream if stream is not None else sys.stdout
    try:
        total = len(iterable)
    except TypeError:
        total = None
    t0 = time.monotonic()
    i = 0
    last = None
    def emit(text):
        stream.write("\r\x1b[2K" + text)
        stream.flush()

    try:
        nextoutput = t0 + min_interval
        for r in iterable:
            i += 1
            now = time.monotonic()
            if now >= nextoutput:
                emit(format_fn(Progress(i, total, r, t0)))
                nextoutput = now + min_interval
            last = r
            yield r
    finally:
        if i:
            emit(format_fn(Progress(i, total, last, t0)))
            stream.write("\n")
            stream.flush()


# ---------------------------------------------------------------- WAV output

def write_wav(path, data, rate=int(NOMINAL_RATE)):
    pcm = np.clip(np.round(data * 256), -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- DB

SCHEMA = """
CREATE TABLE IF NOT EXISTS mods(
  mod_sha TEXT PRIMARY KEY, path TEXT, song_name TEXT, scanned_at REAL,
  magic TEXT);
CREATE TABLE IF NOT EXISTS file_index(
  path TEXT PRIMARY KEY, mod_sha TEXT, size INT, mtime REAL);
-- file_index is a restart memo, not the record of truth: for a
-- path whose size+mtime are unchanged since it was last hashed,
-- the scan reuses the stored mod_sha instead of re-reading the
-- whole file to hash it again.  Any size/mtime change re-hashes.
-- mods (keyed by mod_sha) remains the authoritative record; a
-- file_index hit for a mod_sha that is not in mods is re-scanned.
CREATE TABLE IF NOT EXISTS samples(
  sha256 TEXT PRIMARY KEY, waveform_fp BLOB,
  n_bytes INT, n_samples INT,
  loop_start INT, loop_len INT, wav_path TEXT, rate INT,
  reversed_sha256 TEXT);
-- The index on reversed_sha256 is created in _migrate_schema,
-- not here: on a pre-existing DB this SCHEMA runs before the
-- column is added, and indexing a missing column would fail
-- the whole connect.
CREATE TABLE IF NOT EXISTS occurrences(
  id INTEGER PRIMARY KEY AUTOINCREMENT, sample_sha TEXT, mod_sha TEXT,
  slot INT, sample_name TEXT, volume INT,
  UNIQUE(sample_sha, mod_sha, slot));
-- transcripts.vad/temperature/beam_size record the decoding
-- configuration that produced the row (provenance): vad 0/1,
-- temperature NULL means the fallback ladder (argument omitted),
-- beam_size the decoder width.  Rows written before provenance
-- existed have NULL in all three, which identifies them as
-- pre-provenance (e.g. VAD-on/ladder) for targeted re-runs.
CREATE TABLE IF NOT EXISTS transcripts(
  sample_sha TEXT PRIMARY KEY, model TEXT, language TEXT, text TEXT,
  confidence REAL, no_speech_prob REAL,
  vad INT, temperature REAL, beam_size INT);
CREATE TABLE IF NOT EXISTS labels(
  sample_sha TEXT, model TEXT, label TEXT, score REAL,
  PRIMARY KEY(sample_sha, model, label));
CREATE TABLE IF NOT EXISTS speech_sweep(
  sample_sha TEXT PRIMARY KEY, consensus_label TEXT,
  peak_score REAL, peak_factor REAL,
  second_score REAL, second_factor REAL,
  neighbour_mean REAL, curve TEXT);
CREATE TABLE IF NOT EXISTS rescue_transcripts(
  sample_sha TEXT PRIMARY KEY, text TEXT, factor REAL,
  attestations INT, model TEXT);
CREATE TABLE IF NOT EXISTS groups(
  sample_sha TEXT PRIMARY KEY, group_id TEXT);
-- Modules no parser could read, keyed by the same expanded-bytes
-- hash mods uses (raw file hash when decompression itself
-- failed).  The scan skips these by default instead of
-- re-attempting the parse (and the libmagic subprocess) on every
-- run; --retry-failed re-attempts them, for after a parser
-- upgrade, deleting rows that now parse.  The libmagic column
-- makes the coverage audit one query: SELECT libmagic, COUNT(*)
-- FROM failed_modules GROUP BY 1.
CREATE TABLE IF NOT EXISTS failed_modules(
  mod_sha TEXT PRIMARY KEY, path TEXT, error TEXT, libmagic TEXT,
  first_seen REAL);
-- Pattern-period aggregation (the `periods` command): how often
-- each sample is played at each MOD period, summed over every
-- module occurrence.  Playback rate = 3546895 / period Hz, so
-- this is the intended-rate evidence for transcription-rate
-- choice and VAD-peak validation.  period_modules records which
-- modules have been aggregated, so the pass resumes and a
-- re-run does not double-count.
CREATE TABLE IF NOT EXISTS sample_periods(
  sample_sha TEXT, period INT, plays INT,
  PRIMARY KEY(sample_sha, period));
CREATE TABLE IF NOT EXISTS period_modules(
  mod_sha TEXT PRIMARY KEY, scanned_at REAL);
-- Reversed-fingerprint matches (the `reversed` command): pairs
-- whose waveform fingerprints match when one is reversed in
-- time, cosine >= threshold.  sha_a < sha_b; self-matches
-- (time-symmetric samples) are not stored.  Rebuilt wholesale
-- by each `reversed` run, like groups by regroup.
CREATE TABLE IF NOT EXISTS reversed_pairs(
  sha_a TEXT, sha_b TEXT, cosine REAL,
  PRIMARY KEY(sha_a, sha_b));
"""

CLAP_PROMPTS = [
    "human speech", "a piano note", "a guitar note", "a bass guitar note",
    "a synthesizer lead", "a synthesizer pad", "a synthesizer bass",
    "a kick drum", "a snare drum", "a hi-hat", "a crash cymbal",
    "a brass instrument", "a string instrument", "a flute",
    "a choir singing", "an explosion", "a laser sound effect",
]


def _commit_with_retry(db, tries=12, delay=5.0):
    """Commit, retrying on a locked database.

    The 60s connect timeout already makes SQLite wait for the
    lock, but a very long writer transaction (a big MOD being
    fingerprinted) can still outlast it.  Retrying the commit
    for up to a minute is cheaper than losing the work and
    crashing the whole pass — the transaction is still open,
    so a failed commit attempt loses nothing.
    """
    import time as _time
    for attempt in range(tries):
        try:
            db.commit()
            return
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) or attempt == tries - 1:
                raise
            _time.sleep(delay)
    db.commit()


def _migrate_schema(db):
    """Bring an existing DB up to the current SCHEMA, in place.

    CREATE TABLE IF NOT EXISTS only creates missing tables; it
    does not add a column to a table that already exists.  So a
    column added later (samples.rate, for the backfill;
    transcripts.vad/temperature/beam_size, for provenance) needs
    an explicit ALTER TABLE here, guarded by PRAGMA table_info so
    it is a no-op on a DB that already has it.  ALTER TABLE ADD
    COLUMN is a schema-only change in SQLite — it does not
    rewrite rows — so this is cheap even on a multi-million-row
    DB, and existing rows get NULL for the new column, which is
    exactly what the backfill treats as "missing" and what marks
    a transcript as pre-provenance.  Runs on every connect_db,
    so any old DB is migrated the first time any subcommand
    opens it.
    """
    cols = [r[1] for r in db.execute("PRAGMA table_info(samples)")]
    if cols and "rate" not in cols:
        db.execute("ALTER TABLE samples ADD COLUMN rate INT")
        db.commit()
    if cols and "reversed_sha256" not in cols:
        db.execute(
            "ALTER TABLE samples ADD COLUMN reversed_sha256 TEXT")
        db.commit()
    if cols:
        db.execute(
            "CREATE INDEX IF NOT EXISTS samples_reversed_sha "
            "ON samples(reversed_sha256)")
        db.commit()
    db.execute(
        "CREATE INDEX IF NOT EXISTS occurrences_mod_sha "
        "ON occurrences(mod_sha)")
    db.execute(
        "CREATE INDEX IF NOT EXISTS reversed_pairs_sha_b "
        "ON reversed_pairs(sha_b)")
    db.commit()
    cols = [r[1] for r in db.execute("PRAGMA table_info(mods)")]
    if cols and "magic" not in cols:
        db.execute("ALTER TABLE mods ADD COLUMN magic TEXT")
        db.commit()
    cols = [r[1] for r in db.execute("PRAGMA table_info(transcripts)")]
    for col, decl in (("vad", "INT"), ("temperature", "REAL"),
                      ("beam_size", "INT")):
        if cols and col not in cols:
            db.execute(f"ALTER TABLE transcripts ADD COLUMN {col} {decl}")
            db.commit()


def connect_db(path):
    # timeout=60: with the scan and a DB-driven AI pass running in
    # parallel, each holds a write transaction while it works (one
    # MOD for the scan, one sample for the AI pass), so the other
    # may have to wait for the lock.  The default 5s timeout is
    # too short for a large MOD's fingerprinting pass.
    # WAL mode: readers (search, the AI pass's pending query) are
    # not blocked by the writer, and a crashed process cannot
    # leave the DB locked the way a rollback journal can.
    db = sqlite3.connect(path, timeout=60.0)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.executescript(SCHEMA)
    _migrate_schema(db)
    return db


# ---------------------------------------------------------------- optional stages

# Model caches for the optional stages (loaded once, see below).
_WHISPER_MODEL = None  # (model_name, WhisperModel)
_CLAP_MODEL = None     # (ClapProcessor, ClapModel)


def _read_wav_16k(wav_path):
    """Read a WAV as a mono float32 array at 16 kHz, with stdlib only.

    faster-whisper decodes a file path through PyAV, and
    faster-whisper 1.2.1 calls av.open(..., metadata_errors=...),
    which PyAV 19 removed — every transcription then fails with
    "open() got an unexpected keyword argument 'metadata_errors'"
    before a word is transcribed.  The fix in faster-whisper is
    merged but unreleased, and the other fix is pinning av<19.
    This function sidesteps both: WhisperModel.transcribe()
    accepts a numpy array directly, so we decode the WAV
    ourselves (our WAVs are always 16-bit mono, written by
    write_wav) and resample to 16 kHz, and PyAV is never touched.
    """
    with wave.open(wav_path, "rb") as w:
        n_ch, width, rate, n = (w.getnchannels(), w.getsampwidth(),
                                w.getframerate(), w.getnframes())
        raw = w.readframes(n)
    if width == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif width == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
               - 128.0) / 128.0
    elif width == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width {width}")
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)
    if rate != 16000 and len(pcm) > 1:
        n_out = max(1, int(round(len(pcm) * 16000 / rate)))
        pcm = np.interp(np.linspace(0, len(pcm) - 1, n_out),
                        np.arange(len(pcm)), pcm)
    return pcm.astype(np.float32)


def _get_whisper(model_name="large-v3-turbo"):
    """Load (once per process) and return the faster-whisper model.

    Returns None when faster-whisper is not installed.  Loading
    per sample would cost a full model load — seconds, plus GPU
    memory churn — for every sample, which at thousands of
    samples would dominate the whole run.
    """
    global _WHISPER_MODEL
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    if _WHISPER_MODEL is None or _WHISPER_MODEL[0] != model_name:
        _WHISPER_MODEL = (model_name, WhisperModel(
            model_name, device="cuda", compute_type="float16"))
    return _WHISPER_MODEL[1]


def _segments_to_result(segments, info, model_name,
                        beam_size=5, vad_filter=False, temperature=None):
    """faster-whisper segments + info -> the stored result dict.

    no_speech_prob is per segment (TranscriptionInfo has no such
    field); store the minimum, so a sample with any confident-speech
    segment reads as speech, and 1.0 when there are no segments at
    all (no speech found).  Confidence is NULL with no segments,
    rather than exp(0) = 1.0 claiming maximum confidence for an
    empty transcript.  beam_size/vad_filter/temperature are the
    decoding configuration, carried in the dict so both insert
    paths record provenance with the row (vad as 0/1, temperature
    None = fallback ladder, stored NULL).
    """
    text, logprob = [], 0.0
    n = 0
    no_speech = 1.0
    for seg in segments:
        text.append(seg.text.strip())
        logprob += seg.avg_logprob
        no_speech = min(no_speech, seg.no_speech_prob)
        n += 1
    return {"model": f"faster-whisper/{model_name}",
            "language": info.language,
            "text": " ".join(text),
            "confidence": math.exp(logprob / n) if n else None,
            "no_speech_prob": no_speech,
            "vad": 1 if vad_filter else 0,
            "temperature": temperature,
            "beam_size": beam_size}


def _validate_temperature(ap, temperature):
    """--temperature range check, shared by the subcommands."""
    if temperature is not None and not 0.0 <= temperature <= 1.0:
        ap.error("--temperature must be between 0 and 1")
    return temperature


def _transcribe_float16k(audio16k, model_name="large-v3-turbo",
                         beam_size=5, vad_filter=False,
                         temperature=None):
    """Run faster-whisper on a float32 [-1, 1] array at 16 kHz.

    Returns the result dict, or None when faster-whisper is not
    installed.  No sampling_rate argument: transcribe() does
    not accept one (it assumes 16 kHz for ndarray input) —
    passing it raises "transcribe() got an unexpected keyword
    argument 'sampling_rate'".  beam_size=1 is greedy decoding:
    much less decoder work per token than the default beam 5,
    at a small accuracy cost — for a keyword-search index over
    short samples that trade is usually worth it.  vad_filter
    is off by default: False means one call over the whole
    clip.  True runs Silero VAD on the CPU and transcribes
    each speech chunk separately, trimming non-speech before
    decoding — but Silero also strips slow/low speech (the
    common case for MOD speech samples played below nominal
    rate), deleting or fragmenting exactly what the index is
    for, so the default accepts more hallucinated text on
    pure music or silence instead (the stored no_speech_prob
    is the filter for that at search time).
    temperature=None (the default) omits the
    argument, so faster-whisper's fallback ladder applies:
    decode at 0, then retry at 0.2, 0.4, ... 1.0 whenever
    compression ratio or average logprob fail their thresholds.
    On non-speech that ladder is most of the cost — failing
    decodes retry up to six times — and the stored transcript
    is whichever sampled retry first passed, partly luck.
    temperature=0 is a single greedy pass with no retries:
    faster, deterministic, and the grid/consensus rescue (if
    built) replaces hotter sampling.  Especially relevant
    with vad_filter=False, where nothing trims non-speech
    before it reaches the ladder.
    """
    model = _get_whisper(model_name)
    if model is None:
        return None
    kwargs = {"beam_size": beam_size, "vad_filter": vad_filter}
    if temperature is not None:
        kwargs["temperature"] = temperature
    segments, info = model.transcribe(audio16k, **kwargs)
    return _segments_to_result(segments, info, model_name,
                               beam_size, vad_filter, temperature)


def transcribe_file(wav_path, model_name="large-v3-turbo",
                    beam_size=5, vad_filter=False, temperature=None):
    """faster-whisper transcription of one WAV file.

    Returns dict or None if unavailable.
    """
    try:
        audio = _read_wav_16k(wav_path)
    except Exception:  # noqa: BLE001 - not a WAV we can decode: let
        # faster-whisper try the path itself (PyAV) as before.
        model = _get_whisper(model_name)
        if model is None:
            return None
        kwargs = {"beam_size": beam_size, "vad_filter": vad_filter}
        if temperature is not None:
            kwargs["temperature"] = temperature
        segments, info = model.transcribe(wav_path, **kwargs)
        return _segments_to_result(segments, info, model_name,
                                   beam_size, vad_filter, temperature)
    return _transcribe_float16k(audio, model_name, beam_size, vad_filter,
                                temperature)


def transcribe_audio(audio, rate, model_name="large-v3-turbo",
                     beam_size=5, vad_filter=False, temperature=None):
    """Transcribe in-memory audio (int8 scale) at its native rate.

    The in-memory path the AI pass and the scan use: no temp
    WAV is written and read back, the array goes straight to
    the model after resampling to 16 kHz.
    """
    x = _resample(_to_unit_float(audio), rate, 16000)
    return _transcribe_float16k(x, model_name, beam_size, vad_filter,
                                temperature)


PANNS_MODEL_NAME = "panns/cnn14-16k"
PANNS_DOMINANT_MODEL_NAME = "panns/cnn14-16k@dominant"
# AudioSet speech-family labels stored explicitly (regardless of
# top-5 rank) by the dominant-rate pass, so nominal->dominant
# speech-score deltas are not censored by top-5 truncation.
PANNS_SPEECH_LABELS = ("Speech", "Male speech, man speaking",
                       "Female speech, woman speaking",
                       "Child speech, kid speaking",
                       "Conversation", "Narration, monologue",
                       "Whispering")
CLAP_MODEL_NAME = "laion/clap-htsat-unfused"
_PANNS_MODEL = None    # (model, labels, device)

def _to_unit_float(audio):
    """In-memory audio to float32 [-1, 1].

    The rest of this file keeps audio in the int8 scale
    (write_wav stores data * 256 as int16), so divide by 128.
    Clipped, as the WAV round-trip would clip it: without the
    clip an out-of-range value would reach the model louder
    than the file path ever could.
    """
    return np.clip(np.asarray(audio, dtype=np.float32) / 128.0,
                   -1.0, 1.0)


RESAMPLE_MAX_SECONDS = 300


def _resample(audio, src_rate, dst_rate):
    """Linear-interpolation resample of a mono float array.

    Preserves the input dtype: np.interp always returns float64,
    and a float64 array fed to a float32 model raises
    "expected scalar type Double but found Float".

    Refuses (ValueError) if the result would exceed
    RESAMPLE_MAX_SECONDS.  The previous 60-second cap squeezed
    the whole sample into 60 seconds instead, silently changing
    the playback rate -- exactly the quantity the sweep/rescue
    pipeline exists to measure -- so over-long sweep points were
    recorded at rates the model never heard.  Callers print the
    error and skip that sample or rate; nothing is silently
    re-timed.
    """
    if not src_rate or src_rate <= 0:
        src_rate = NOMINAL_RATE
    if src_rate == dst_rate or len(audio) <= 1:
        return audio
    n_out = max(1, int(round(len(audio) * dst_rate / src_rate)))
    if n_out > dst_rate * RESAMPLE_MAX_SECONDS:
        raise ValueError(
            f"refusing to resample {len(audio)} samples at "
            f"{src_rate:g} Hz to {dst_rate:g} Hz: "
            f"{n_out / dst_rate:.1f}s exceeds the "
            f"{RESAMPLE_MAX_SECONDS}s limit")
    return np.interp(np.linspace(0, len(audio) - 1, n_out),
                     np.arange(len(audio)), audio).astype(audio.dtype)


def _download_panns_checkpoint(ckpt_path, url=None):
    """Download the PANNs 16 kHz checkpoint, atomically, with progress.

    Downloads to a .part file in the same directory and renames it
    into place only when complete, so a killed run never leaves a
    partial file that looks like a checkpoint: the old code wrote
    straight to ckpt_path, and _get_panns only checks existence,
    so a partial download was trusted and then crashed in
    torch.load.  A failed download removes the partial file and
    re-raises.  Progress prints on one line (MB downloaded, and
    percent when the server reports a size), throttled to twice a
    second so it does not spam — a 320 MB download with no output
    looks stuck, which is how this got written.
    """
    import time
    import urllib.error
    import urllib.request
    if url is None:
        url = ("https://zenodo.org/records/3987831/files/"
               "Cnn14_16k_mAP%3D0.438.pth?download=1")
    tmp_path = ckpt_path + ".part"
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    print(f"downloading PANNs 16kHz checkpoint to {ckpt_path} ...")
    last = 0.0

    def _hook(blocknum, blocksize, totalsize):
        nonlocal last
        now = time.time()
        done = blocknum * blocksize
        if now - last < 0.5 and done < totalsize:
            return
        last = now
        if totalsize > 0:
            print(f"\r  {done / 1048576:.1f} / "
                  f"{totalsize / 1048576:.1f} MB "
                  f"({100.0 * done / totalsize:.0f}%)",
                  end="", flush=True)
        else:
            print(f"\r  {done / 1048576:.1f} MB downloaded",
                  end="", flush=True)

    try:
        urllib.request.urlretrieve(url, tmp_path, _hook)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise
    print()  # finish the progress line
    os.replace(tmp_path, ckpt_path)


def _get_panns():
    """Load (once per process) the PANNs CNN14 16 kHz model.

    Returns (model, labels, device), or None when
    panns-inference/torch is not installed.
    """
    global _PANNS_MODEL
    import pickle  # corrupt-checkpoint detection in the load below
    import zipfile
    try:
        import torch
        from panns_inference.models import Cnn14
        import panns_inference.config as pann_config
    except ImportError:
        return None
    if _PANNS_MODEL is None:
        ckpt_path = os.path.join(os.path.expanduser("~"), "panns_data",
                                 "Cnn14_16k_mAP=0.438.pth")
        if not os.path.exists(ckpt_path):
            _download_panns_checkpoint(ckpt_path)
        # The 16 kHz checkpoint was trained with 16 kHz features
        # (512-sample window, 160 hop, mel up to 8 kHz) — the
        # panns_inference default is the 32 kHz model, so build
        # the network with the 16 kHz parameters explicitly.
        model = Cnn14(sample_rate=16000, window_size=512, hop_size=160,
                      mel_bins=64, fmin=50, fmax=8000, classes_num=527)
        # weights_only=False: this is the official PANNs Zenodo
        # release, but an old-format checkpoint that pickles numpy
        # objects, which torch>=2.6 refuses under weights_only.
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu",
                              weights_only=False)
        except (EOFError, RuntimeError, zipfile.BadZipFile,
                pickle.UnpicklingError):
            # A corrupt checkpoint — most likely a partial download
            # left by the old non-atomic downloader, which only
            # checked existence: fetch a fresh copy once and retry
            # rather than failing on a file we can replace.
            print(f"checkpoint {ckpt_path} is unreadable; "
                  "re-downloading ...")
            _download_panns_checkpoint(ckpt_path)
            ckpt = torch.load(ckpt_path, map_location="cpu",
                              weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            model.to(device)
        _PANNS_MODEL = (model, list(pann_config.labels), device)
    return _PANNS_MODEL


def _classify_panns_float(x, sr, include_speech=False):
    """PANNs CNN14 labels for float32 [-1, 1] mono audio at sr.

    Returns [(label, score)] top 5, or None when the packages
    are not installed.
    """
    got = _get_panns()
    if got is None:
        return None
    import torch
    model, labels, device = got
    audio = _resample(x, sr, 16000)
    # Cnn14's pooling collapses the time axis: a clip shorter
    # than ~0.35s leaves 0 frames after the conv blocks
    # ("Output size is too small").  Zero-pad short clips to
    # 1s — the model then sees the sound followed by silence,
    # which is what a short sample is.
    if len(audio) < 16000:
        audio = np.pad(audio, (0, 16000 - len(audio)))
    with torch.no_grad():
        out = model(torch.from_numpy(audio[None, :]).to(device), None)
    probs = out["clipwise_output"].cpu().numpy()[0]
    top = np.argsort(probs)[::-1][:5]
    result = [(labels[i], float(probs[i])) for i in top]
    if include_speech:
        have = {label for label, _ in result}
        for label in PANNS_SPEECH_LABELS:
            if label not in have and label in labels:
                i = labels.index(label)
                result.append((label, float(probs[i])))
    return result


def _classify_panns(wav_path):
    """PANNs CNN14 (16 kHz variant) AudioSet labels for one WAV.

    Returns [(label, score)] top 5, or None.  The model is loaded
    once per process and cached (see _get_panns).  The 16 kHz
    checkpoint (Cnn14_16k_mAP=0.438) is the one trained at the
    rate closest to MOD samples: an 8,287 Hz sample is upsampled
    2x, not the ~6x CLAP's 48 kHz demands, and nothing above
    ~4 kHz exists in it to recover anyway.
    """
    import soundfile as sf
    audio, sr = sf.read(wav_path)
    if audio.ndim > 1:  # stereo: downmix to mono
        audio = audio.mean(axis=1)
    return _classify_panns_float(np.asarray(audio, dtype=np.float32),
                                 sr)


def _get_clap():
    """Load (once per process) the LAION CLAP model + processor.

    Returns (processor, model), or None when transformers is
    not installed.
    """
    global _CLAP_MODEL
    try:
        import torch
        from transformers import ClapModel, ClapProcessor
    except ImportError:
        return None
    if _CLAP_MODEL is None:
        proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
        model = ClapModel.from_pretrained(
            "laion/clap-htsat-unfused").cuda().eval()
        _CLAP_MODEL = (proc, model)
    return _CLAP_MODEL


def _classify_clap_float(x, sr, prompts=CLAP_PROMPTS):
    """LAION CLAP zero-shot labels for float32 [-1, 1] audio at sr.

    Returns [(label, score)] top 5, or None when the packages
    are not installed.
    """
    got = _get_clap()
    if got is None:
        return None
    import torch
    proc, model = got
    # CLAP's feature extractor was trained at 48 kHz and raises
    # (rather than resampling) if the input rate is anything
    # else — e.g. "was trained using a sampling rate of 48000.
    # Please make sure that the provided raw_speech input was
    # sampled with 48000 and not 8287".  Our audio is at the
    # sample's own rate (8,287 Hz for MODs, up to 44.1 kHz), so
    # resample to 48 kHz here and tell the processor that rate.
    audio = _resample(x, sr, 48000) if sr != 48000 else x
    inputs = proc(text=prompts, audio=audio, sampling_rate=48000,
                  return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        scores = model(**inputs).logits_per_audio.softmax(dim=-1)[0]
    return sorted(zip(prompts, scores.cpu().tolist()),
                  key=lambda t: -t[1])[:5]


def _classify_clap(wav_path, prompts=CLAP_PROMPTS):
    """LAION CLAP zero-shot labels for one WAV. Returns [(label,
    score)] or None.

    Kept as the --classify-model clap option: free-text prompts
    instead of PANNs' fixed 527 AudioSet classes, at the cost of
    a 48 kHz model (see the 48 kHz resample above) and a heavier
    model.  The model and processor are loaded once per process
    and cached (see _get_clap).
    """
    import soundfile as sf
    audio, sr = sf.read(wav_path)
    if audio.ndim > 1:  # stereo: downmix to mono
        audio = audio.mean(axis=1)
    return _classify_clap_float(np.asarray(audio, dtype=np.float32),
                                sr, prompts)


def classify_audio(audio, rate, backend="panns",
                   include_speech=False):
    """Audio labels for in-memory audio (int8 scale) at its rate.

    The in-memory path the AI pass and the scan use: no temp
    WAV is written and read back, the array goes straight to
    the model.  Returns [(label, score)] or None.
    """
    x = _to_unit_float(audio)
    if backend == "clap":
        return _classify_clap_float(x, rate)
    return _classify_panns_float(x, rate,
                                 include_speech=include_speech)


def classify_file(wav_path, backend="panns"):
    """Audio labels for one WAV. Returns [(label, score)] or None.

    backend "panns" (default) is PANNs CNN14 at 16 kHz with fixed
    AudioSet labels; "clap" is LAION CLAP zero-shot with the
    CLAP_PROMPTS text prompts.  The model name stored in the DB
    is PANNS_MODEL_NAME / CLAP_MODEL_NAME, so search --label
    works the same either way and a re-run with the other
    backend is a separate set of rows, not an overwrite.
    """
    if backend == "clap":
        return _classify_clap(wav_path)
    return _classify_panns(wav_path)


# ---------------------------------------------------------------- DB-driven AI pass

def _extract_sample_audio(db, sample_sha, module_cache=None):
    """Return (audio, rate) for a sample already in the DB.

    audio is float64 in the int8 scale the rest of this file uses.
    Prefers the stored WAV when it exists on disk; otherwise
    re-extracts the sample from its first recorded occurrence by
    re-parsing that source module (_parse_module: MOD via parse_mod,
    XM/S3M/IT via libxmp or trackmod).  Returns None when the audio
    either way — e.g. a --no-wav DB whose source module has since
    moved — and the caller skips that sample with a note.

    module_cache, when given, is an OrderedDict keyed by module
    path holding (size, mtime_ns, parsed samples) for the last
    few modules parsed, so samples sharing a source module do
    not each re-read and re-parse the whole file.  Entries are
    validated against the file's current size/mtime, so a
    module changed since it was cached is re-parsed, and the
    cache is capped at 16 modules (LRU).  Only one thread ever
    touches a given cache — the AI pass's producer, or the main
    thread when extraction is inline — so no lock is needed.
    """
    row = db.execute("SELECT wav_path FROM samples WHERE sha256=?",
                     (sample_sha,)).fetchone()
    if row and row[0] and os.path.exists(row[0]):
        try:
            return _read_wav_mono(row[0])
        except Exception:  # noqa: BLE001 - fall through to re-extraction
            pass
    occ = db.execute(
        "SELECT o.slot, m.path FROM occurrences o "
        "JOIN mods m ON m.mod_sha = o.mod_sha "
        "WHERE o.sample_sha=? ORDER BY o.id LIMIT 1",
        (sample_sha,)).fetchone()
    if not occ:
        return None
    slot, path = occ
    samples = None
    if module_cache is not None:
        try:
            st = os.stat(path)
            entry = module_cache.get(path)
            if (entry is not None and entry[0] == st.st_size
                    and entry[1] == st.st_mtime_ns):
                module_cache.move_to_end(path)
                samples = entry[2]
        except OSError:  # noqa: BLE001 - stat failed, parse below
            pass
    if samples is None:
        try:
            _, samples = _parse_module(path)
        except Exception:  # noqa: BLE001 - source unreadable, skip sample
            return None
        if module_cache is not None:
            try:
                st = os.stat(path)
                module_cache[path] = (st.st_size, st.st_mtime_ns,
                                      samples)
                while len(module_cache) > 16:  # LRU cap
                    module_cache.popitem(last=False)
            except OSError:  # noqa: BLE001 - cache optional, skip it
                pass
    if slot < 0 or slot >= len(samples):
        return None
    s = samples[slot]
    if s["length"] == 0 or len(s["data"]) == 0:
        return None
    audio = unlooped(s["data"], s["loop_start"], s["loop_len"])
    return audio, int(s.get("rate") or NOMINAL_RATE)


def _pending_shas(db, kind, force=False, label_model=None,
                  dominant_rate=False):
    """(SHA, needs transcript, needs labels, module path, slot,
    sample name) still missing a result, ordered by source module.
    Path/slot/name are the first occurrence's, for progress and
    crash-marker reporting; None for orphan samples.

    kind is "transcribe", "classify" or "both".  For the
    single-stage kinds the flags are constants (the pending
    sample needs exactly that stage); for "both" a sample is
    pending when it is missing either stage, and the flags say
    which ones so the pass runs only the missing stage(s) —
    a sample that already has a transcript gets classified
    only, not re-transcribed.  With --force every sample is
    pending and both flags are set.

    The order matters for extraction cost: _extract_sample_audio
    re-parses a sample's source module, so processing all of one
    module's samples together — with the parsed-module cache —
    reads each module once per pass instead of once per sample.
    The module is the first recorded occurrence (lowest
    occurrences.id), the same one _extract_sample_audio uses.
    Samples with no occurrence (orphans, or WAV-only) sort first
    on the NULL path.  Within a module the order is by SHA, so
    the pass is still deterministic.
    """
    if kind == "transcribe":
        cols = ("s.sha256, 1 AS need_t, 0 AS need_c, m.path, "
                "o.slot, o.sample_name, NULL")
        where = ("s.sha256 NOT IN (SELECT sample_sha FROM transcripts)"
                 if not force else "1")
        params = ()
    elif kind == "classify":
        # Dominant-rate classify: only samples with period data
        # are pending (others would be classified at nominal
        # rate under the dominant name), and the dominant
        # period rides along for the per-sample rate.
        dom = ("(SELECT period FROM sample_periods sp "
               "WHERE sp.sample_sha = s.sha256 "
               "ORDER BY plays DESC, period LIMIT 1)")
        cols = ("s.sha256, 0 AS need_t, 1 AS need_c, m.path, "
                "o.slot, o.sample_name, "
                + (dom if dominant_rate else "NULL"))
        where = ("s.sha256 NOT IN (SELECT sample_sha FROM labels "
                 "WHERE model=?)" if not force else "1")
        params = (label_model,) if not force else ()
        if dominant_rate:
            where += (" AND EXISTS (SELECT 1 FROM sample_periods "
                      "sp2 WHERE sp2.sample_sha = s.sha256)")
    else:  # "both": missing either stage
        if force:
            cols = ("s.sha256, 1 AS need_t, 1 AS need_c, m.path, "
                    "o.slot, o.sample_name, NULL")
            where = "1"
            params = ()
        else:
            cols = ("s.sha256, "
                    "(s.sha256 NOT IN (SELECT sample_sha FROM transcripts))"
                    " AS need_t, "
                    "(s.sha256 NOT IN (SELECT sample_sha FROM labels "
                    "WHERE model=?)) AS need_c, "
                    "m.path, o.slot, o.sample_name, NULL")
            where = ("(s.sha256 NOT IN (SELECT sample_sha FROM transcripts)"
                     " OR s.sha256 NOT IN (SELECT sample_sha FROM labels "
                     "WHERE model=?))")
            params = (label_model, label_model)
    # Most fruitful modules first: phrase-length samples and
    # voice-hint names score, computed once per module via
    # GROUP BY (a correlated subquery per pending sample was
    # quadratic).  Module grouping preserved for extraction.
    return [(r[0], bool(r[1]), bool(r[2]), r[3], r[4], r[5], r[6])
            for r in db.execute(
        f"SELECT {cols} FROM samples s "
        "LEFT JOIN (SELECT sample_sha, MIN(id) AS fid FROM occurrences "
        "           GROUP BY sample_sha) f ON f.sample_sha = s.sha256 "
        "LEFT JOIN occurrences o ON o.id = f.fid "
        "LEFT JOIN mods m ON m.mod_sha = o.mod_sha "
        "LEFT JOIN (SELECT o2.mod_sha AS ms, SUM("
        "  (s2.n_samples BETWEEN 0.5*COALESCE(NULLIF(s2.rate,0),8287) AND 10*COALESCE(NULLIF(s2.rate,0),8287)) * 2"
        "  + (LOWER(o2.sample_name) LIKE '%voice%'"
        "     OR LOWER(o2.sample_name) LIKE '%vox%'"
        "     OR LOWER(o2.sample_name) LIKE '%speech%'"
        "     OR LOWER(o2.sample_name) LIKE '%talk%') * 3"
        ") AS score FROM occurrences o2 "
        "JOIN samples s2 ON s2.sha256=o2.sample_sha "
        "GROUP BY o2.mod_sha) sc ON sc.ms = m.mod_sha "
        f"WHERE {where} "
        "ORDER BY COALESCE(sc.score, 0) DESC, m.path, s.sha256",
        params).fetchall()]


def _write_result(conn, kind, sha, payload, label_model):
    """Execute one AI-pass result's writes on conn (no commit).

    kind "transcribe": payload is the transcript dict from
    transcribe_audio.  kind "classify": payload is the [(label,
    score)] list from classify_audio.  Used by the writer
    thread and by the inline path (in-memory DB) alike, so the
    SQL lives in exactly one place.
    """
    if kind == "transcribe":
        conn.execute(
            "INSERT OR REPLACE INTO transcripts VALUES (?,?,?,?,?,?,?,?,?)",
            (sha, payload["model"], payload["language"],
             payload["text"], payload["confidence"],
             payload["no_speech_prob"], payload["vad"],
             payload["temperature"], payload["beam_size"]))
    else:
        conn.execute("DELETE FROM labels WHERE sample_sha=? AND model=?",
                     (sha, label_model))
        for label, score in payload:
            conn.execute(
                "INSERT OR REPLACE INTO labels VALUES (?,?,?,?)",
                (sha, label_model, label, score))


def _write_with_lock_retry(conn, kind, sha, payload, label_model,
                           deadline_s=3600.0, retry_delay_s=5.0):
    """Write one result and commit, riding out DB locks.

    A concurrent regroup/reversed final phase (DELETE plus
    row-by-row inserts in one transaction) can hold the write
    lock past connect_db's 60s busy timeout; the lock then
    raises inside _write_result's first statement, not at
    commit, so retrying only the commit is not enough.  Retry
    the whole job — rollback, wait, re-execute, commit — for
    up to deadline_s, logging once a minute.  The write queue
    is bounded, so waiting stalls the main thread (GPU idle)
    rather than growing memory.  Non-lock errors raise at once.
    Returns (db_s, commit_s) for the successful attempt.
    """
    import time
    start = time.time()
    last_log = start
    while True:
        try:
            t_db = time.time()
            _write_result(conn, kind, sha, payload, label_model)
            db_s = time.time() - t_db
            t_c = time.time()
            conn.commit()
            return db_s, time.time() - t_c
        except sqlite3.OperationalError as e:
            msg = str(e).lower()
            if "locked" not in msg and "busy" not in msg:
                raise
            conn.rollback()
            waited = time.time() - start
            if waited >= deadline_s:
                raise
            if time.time() - last_log >= 60:
                print(f"  writer waiting on database lock "
                      f"({waited:.0f}s so far)", file=sys.stderr,
                      flush=True)
                last_log = time.time()
            time.sleep(retry_delay_s)


def _ai_pass(db, kind, limit=0, force=False, model_name="large-v3-turbo",
             classify_backend="panns", beam_size=5, vad_filter=False,
             temperature=None, dominant_rate=False):
    """Run one AI stage — or both at once — over samples already
    in the DB.

    kind is "transcribe", "classify" or "both".  This is the pass
    the inline scan stages cannot do: the scan only runs the
    models on samples it is indexing for the first time, so
    modules already in the DB are skipped and their samples
    never get transcripts or labels.  This pass works the other
    way round — it walks the DB, picks the samples with no
    result yet for this stage, extracts each one's audio (stored
    WAV, else re-extracted from its source module) in memory,
    runs the model, and commits one sample at a time, so killing
    it loses at most the sample in flight.  Re-running it only
    processes samples still missing a result, unless --force is
    given.  Transcribe is deliberately NOT gated on classify
    results: the point of the transcript index is spoken-word
    search, and a classify gate would hide every sample it
    misjudges.  Transcribe everything; Whisper's no_speech_prob,
    stored with each transcript, is the speech filter at search
    time.

    kind "both" runs both stages on each pending sample from a
    single extraction: the module is read once and both models
    run on the same in-memory audio, instead of two passes
    each re-reading every module.  Both models are loaded at
    once — Whisper large-v3-turbo ~2-2.5 GB in FP16, PANNs
    CNN14 under 1 GB, ~3 GB total on a 24 GB card — so the
    second stage costs no extra I/O and no second model load.
    A sample missing only one stage runs only that one.
    beam_size/vad_filter/temperature are the transcribe speed
    knobs (see _transcribe_float16k): beam 1 is greedy, VAD is
    off by default (one call over the whole clip; --vad
    re-enables Silero), temperature 0 disables the fallback
    ladder.

    Pipelined: a producer thread extracts the next samples'
    audio (its own DB connection — SQLite connections are not
    shared across threads — reading under WAL while this thread
    writes) into a small bounded queue, while this thread runs
    the model.  The model call is the GPU work; extraction,
    file reads and module re-parsing are CPU work, and the two
    overlap instead of alternating.  Audio is passed to the
    model in memory (transcribe_audio / classify_audio) — no
    temp WAV is written and read back per sample.  Pending
    samples are ordered by source module and parsed modules
    are cached (see _extract_sample_audio), so each module is
    read once per pass instead of once per sample — on slow
    storage that read, not the model, is the bottleneck.

    Writes are pipelined too: results go to a writer thread
    (its own DB connection) over a bounded queue, so this
    thread never blocks on SQLite.  That matters when another
    process — the scan — is writing to the same DB: the scan
    holds the write lock for a whole module at a time, so a
    single INSERT here can take ~0.5s waiting on the lock.
    The writer commits per sample, as before.  `done` counts
    samples whose results are all committed (acknowledged back
    over a second queue) — for "both" a sample submits two
    jobs and counts once both are acked — so a kill loses at
    most the results still queued (bounded by the queue size)
    and a re-run redoes exactly the samples still missing a
    result.  For an in-memory DB there is no path for a second
    connection, so writes stay inline on this thread.
    Returns (done, skipped, timing) counts and the timing
    breakdown dict from _timing_summary.
    """
    import queue
    import threading
    import time

    def _prefetch(db_path, shas, out_q):
        pdb = connect_db(db_path)
        try:
            for s in shas:
                t_e = time.time()
                try:
                    got = _extract_sample_audio(pdb, s, module_cache)
                except Exception:  # noqa: BLE001 - skip this sample
                    got = None
                # Queue items carry their extraction time, so the
                # main thread can report the timing breakdown
                # without shared mutable state.
                out_q.put((s, got, time.time() - t_e))
        finally:
            pdb.close()
            out_q.put(None)  # sentinel: no more samples coming

    if kind == "transcribe":
        label_model = None
    elif dominant_rate:
        label_model = PANNS_DOMINANT_MODEL_NAME
    else:
        label_model = (CLAP_MODEL_NAME if classify_backend == "clap"
                       else PANNS_MODEL_NAME)
    pending = _pending_shas(db, kind, force=force,
                            label_model=label_model,
                            dominant_rate=dominant_rate)
    if limit:
        pending = pending[:limit]
    shas = [p[0] for p in pending]
    done = skipped = 0
    # Achievement counters for the progress line: transcripts with
    # text, and samples PANNs labels as speech (score >= 0.3) —
    # the spoken-word samples this pass exists to find, as opposed
    # to files merely visited.  Not Whisper's no_speech_prob: on
    # large-v3-turbo/FP16/temperature-0/VAD-off it is exactly 0.0
    # on every text row (measured 2026-12-15, 65,600 rows), while
    # PANNs speech labels land at a plausible ~3.6% at >= 0.3.
    text_count = 0
    speech_count = 0
    submitted = 0  # writer jobs submitted (up to 2 per sample)
    acked = 0      # writer jobs acknowledged as committed
    # Per-stage skips for "both": pending samples that already
    # had that stage's result, so the stage was not run for
    # them.  (Single-stage kinds always need their stage, so
    # these stay 0 there.)
    skip_t = 0
    skip_c = 0
    # Jobs still unacknowledged per SHA: a "both" sample counts
    # as done only once both of its jobs are acked.
    pending_acks = {}
    model_by_kind = {"transcribe": 0.0, "classify": 0.0}
    t0 = time.time()
    # Timing breakdown (see the summary printed at the end):
    # extract_s is total extraction time, measured in the
    # producer thread — when prefetching, it overlaps the model
    # instead of adding to the wall time; queue_wait_s is the
    # time this thread spent blocked waiting for the producer,
    # i.e. how much of the wall the pipeline failed to hide;
    # writer_wait_s is the time this thread spent blocked
    # handing a result to the writer (queue full); model_times
    # holds (seconds, sha, audio seconds) per model call, so
    # the slowest samples can be named — for "both" there are
    # two entries per sample, one per stage, and model_by_kind
    # splits the model total per stage (the summary's single
    # model total mixes them); the first call is the transcribe
    # load, the classify load appears as one slow steady-state
    # entry; db_s is the time in
    # the per-sample INSERT/DELETE statements (the writes
    # themselves, excluding the commit) and commit_s the total
    # time in _commit_with_retry — both measured in the writer
    # thread when writes are pipelined, on this thread when
    # they are inline.  The wall is this thread's elapsed time,
    # so it should be accounted for by model + queue wait +
    # writer wait (+ a little overhead); db/extract/commit are
    # other threads' work that overlaps it.
    extract_s = 0.0
    commit_s = 0.0
    queue_wait_s = 0.0
    writer_wait_s = 0.0
    db_s = 0.0
    model_times = []
    # Parsed modules, cached so samples sharing a source module
    # do not each re-read and re-parse it.  Only the producer
    # thread touches this (or this thread, when extraction is
    # inline below) — never both at once.
    module_cache = OrderedDict()
    # Prefetch, when the DB is a real file: the producer thread
    # extracts ahead while this thread runs the model.  For an
    # in-memory DB there is no path to open a second connection
    # on, so extraction stays inline (same behaviour, no overlap).
    db_path = db.execute("PRAGMA database_list").fetchone()[2]
    # Crash marker: before each model call, the sample about to be
    # processed is written to <db>.current (atomically) and shown
    # on the progress line, so a native crash (CUDA abort, core
    # dump) leaves the last sample attempted identifiable instead
    # of only a progress count.  A clean finish removes it; a
    # marker found at startup means the previous run died on that
    # sample, which is exactly the evidence needed to tell a
    # deterministic crasher from a transient GPU failure.
    marker_path = f"{db_path}.current" if db_path else None
    if marker_path and os.path.exists(marker_path):
        try:
            with open(marker_path, encoding="utf-8") as f:
                prev = json.load(f)
            print(f"  previous {prev.get('kind')} run stopped at "
                  f"sample {str(prev.get('sha'))[:16]} "
                  f"({prev.get('stage')}, module "
                  f"{prev.get('module')}, slot {prev.get('slot')}, "
                  f"name {prev.get('name')!r}) — crash marker left "
                  f"behind", file=sys.stderr)
        except (OSError, ValueError):
            pass

    def _mark_current(stage, sha, module, slot, name):
        if not marker_path:
            return
        tmp = f"{marker_path}.tmp-{os.getpid()}"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"kind": kind, "stage": stage, "sha": sha,
                           "module": module, "slot": slot,
                           "name": name}, f)
            os.replace(tmp, marker_path)
        except OSError:
            pass

    def _clear_marker():
        if marker_path:
            try:
                os.unlink(marker_path)
            except OSError:
                pass

    prefetch_q = None
    if db_path:
        prefetch_q = queue.Queue(maxsize=4)
        threading.Thread(target=_prefetch,
                         args=(db_path, shas, prefetch_q),
                         daemon=True).start()
    # Writer thread (see the docstring): results are handed to
    # it over write_q and it acknowledges each committed result
    # back over ack_q, so `done` counts committed results, not
    # queued ones.  writer_state carries the writer's timing
    # totals and any error it hit, read back after it is joined.
    write_q = None
    ack_q = None
    writer_thread = None
    writer_state = {"db_s": 0.0, "commit_s": 0.0, "error": None}
    _writer_stopped = False

    def _writer(wdb_path, in_q, out_q, state):
        wdb = connect_db(wdb_path)
        try:
            while True:
                job = in_q.get()
                if job is None:
                    return
                _kind, _sha, _payload = job
                try:
                    db_s, commit_s = _write_with_lock_retry(
                        wdb, _kind, _sha, _payload, label_model)
                except Exception as e:  # noqa: BLE001 - report it
                    state["error"] = e
                    return
                state["db_s"] += db_s
                state["commit_s"] += commit_s
                out_q.put(_sha)
        finally:
            wdb.close()

    def _shutdown_writer():
        nonlocal _writer_stopped, db_s, commit_s, writer_wait_s
        if write_q is None or _writer_stopped:
            return
        _writer_stopped = True
        # Sentinel with a timeout loop: put() blocks while the
        # queue is full, and must not hang if the writer died.
        # The whole shutdown — sentinel plus joining the writer
        # while it drains what is queued — is main-thread time
        # stalled waiting for the writer, so it counts in
        # writer_wait_s, the same as blocking on put() above.
        t_w = time.time()
        while writer_thread.is_alive():
            try:
                write_q.put(None, timeout=1.0)
                break
            except queue.Full:
                continue
        writer_thread.join()
        writer_wait_s += time.time() - t_w
        db_s = writer_state["db_s"]
        commit_s = writer_state["commit_s"]

    def _submit(job):
        """Hand one result to the writer; False if it died."""
        nonlocal writer_wait_s
        while True:
            if not writer_thread.is_alive():
                return False
            t_w = time.time()
            try:
                write_q.put(job, timeout=1.0)
            except queue.Full:
                writer_wait_s += time.time() - t_w
                continue
            writer_wait_s += time.time() - t_w
            return True

    def _drain_acks():
        nonlocal done, acked
        while True:
            try:
                ack_sha = ack_q.get_nowait()
            except queue.Empty:
                return
            acked += 1
            pending_acks[ack_sha] -= 1
            if pending_acks[ack_sha] == 0:
                del pending_acks[ack_sha]
                done += 1

    def _write_inline(kind_, sha_, payload_):
        """One result's writes + commit, on this thread.

        Does not count done: the caller counts a sample once,
        after all of its jobs are written inline.
        """
        nonlocal db_s, commit_s
        t_db = time.time()
        _write_result(db, kind_, sha_, payload_, label_model)
        db_s += time.time() - t_db
        t_c = time.time()
        _commit_with_retry(db)
        commit_s += time.time() - t_c

    if db_path:
        write_q = queue.Queue(maxsize=32)
        ack_q = queue.Queue()
        writer_thread = threading.Thread(
            target=_writer,
            args=(db_path, write_q, ack_q, writer_state),
            daemon=True)
        writer_thread.start()
    n_samples = 0  # samples where at least one stage ran
    import shutil
    def _fit(line):
        # One physical line: a wrapped progress line defeats the
        # carriage-return redraw and scrolls the terminal.
        width = shutil.get_terminal_size((120, 20)).columns - 1
        return line[:width].ljust(width)
    _index = 0
    _current = [""]  # "cur=<sha>/<stage>" for the progress line

    def _status():
        # One status line for both the throttled progress print
        # and the unthrottled per-sample current-sample print, so
        # percent/throughput/ETA are always present (the latter
        # overwrites the former and is what is usually on screen).
        total = len(pending)
        elapsed = max(time.time() - t0, 0.1)
        rate = _index / elapsed
        eta = (total - _index) / rate if rate > 0 else None
        percent = 100.0 * _index / total if total else 0.0
        return _fit(
            f"[{_index}/{total}] {kind} done={done} "
            f"skipped={skipped} text={text_count} "
            f"speech={speech_count} {percent:.0f}% {rate:.1f}/s "
            f"ETA {_mmss(eta)} {_current[0]}")

    for (sha, need_t, need_c, mod_path, slot, sample_name,
         dom_period) in progress(
            pending, lambda p: _status()):
        _index += 1
        if prefetch_q is not None:
            t_q = time.time()
            item = prefetch_q.get()
            queue_wait_s += time.time() - t_q
            if item is None:  # producer died: stop, do not hang
                print(f"  prefetch ended early at {sha[:16]}",
                      file=sys.stderr)
                break
            _sha_q, got, t_extract = item
            assert _sha_q == sha  # single producer, FIFO order
            extract_s += t_extract
        else:
            t_e = time.time()
            got = _extract_sample_audio(db, sha, module_cache)
            extract_s += time.time() - t_e
        if got is None:
            print(f"  skip {sha[:16]}: audio unavailable", file=sys.stderr)
            skipped += 1
            continue
        audio, rate = got
        audio_s = len(audio) / max(rate, 1)
        # Stage skips are counted here, once the audio is known
        # to be available: a sample with no audio is `skipped`,
        # not a stage skip.  Only "both" has skips — for a
        # single-stage kind the other stage is not part of the
        # job at all (its flag is a constant False, which must
        # not be counted as a skip).
        if kind == "both":
            if not need_t:
                skip_t += 1
            if not need_c:
                skip_c += 1
        # Jobs for this sample: one per stage that ran (up to
        # two for "both").  They are submitted together below,
        # so a sample counts as done once all of them commit.
        jobs = []
        did_any = False
        if need_t:
            # Compact: full module/slot/name live in the marker
            # file; the line only needs the SHA to identify it.
            _current[0] = f"cur={sha[:12]}/t"
            _mark_current("transcribe", sha, mod_path, slot,
                          sample_name)
            print("\r" + _status(), end="", flush=True)
            t_m = time.time()
            try:
                r = transcribe_audio(audio, rate,
                                     model_name=model_name,
                                     beam_size=beam_size,
                                     vad_filter=vad_filter,
                                     temperature=temperature)
            except ValueError as e:
                print(f"  skip {sha[:16]}: transcribe refused: {e}",
                      file=sys.stderr)
                r = "refused"
            t_trans = time.time() - t_m
            model_times.append((t_trans, sha, audio_s))
            model_by_kind["transcribe"] += t_trans
            if r == "refused":
                if not need_c:
                    skipped += 1
                    continue
            elif r is None:
                print("transcribe unavailable: faster-whisper is not "
                      "installed (pip install faster-whisper)",
                      file=sys.stderr)
                _shutdown_writer()
                _clear_marker()
                return done, skipped, _timing_summary(
                    time.time() - t0, extract_s, commit_s, model_times,
                    queue_wait_s, db_s, writer_wait_s,
                    n_samples=n_samples, model_by_kind=model_by_kind,
                    skip_t=skip_t, skip_c=skip_c)
            if r != "refused":
                jobs.append(("transcribe", sha, r))
                did_any = True
                if r["text"]:
                    text_count += 1
        if need_c:
            # Compact: full module/slot/name live in the marker
            # file; the line only needs the SHA to identify it.
            _current[0] = f"cur={sha[:12]}/c"
            _mark_current("classify", sha, mod_path, slot,
                          sample_name)
            print("\r" + _status(), end="", flush=True)
            t_m = time.time()
            cls_failed = False
            try:
                cls_rate = (3546895 / dom_period
                            if dominant_rate and dom_period
                            else rate)
                labels = classify_audio(
                    audio, cls_rate, backend=classify_backend,
                    include_speech=dominant_rate)
            except Exception as e:  # noqa: BLE001 - one bad
                # sample (e.g. too short for the network) must
                # not abort the whole pass
                print(f"  skip {sha[:16]}: classify failed: {e}",
                      file=sys.stderr)
                cls_failed = True
            if cls_failed:
                # The transcribe job (if any) still goes through
                # below; only a sample with nothing at all counts
                # as skipped.
                if not did_any:
                    skipped += 1
                    continue
            elif labels is None:
                print("classify unavailable: "
                      "panns-inference/torch/soundfile are not installed "
                      "(pip install panns-inference soundfile) "
                      "for PANNs, or transformers/soundfile "
                      "(pip install transformers soundfile) for CLAP",
                      file=sys.stderr)
                _shutdown_writer()
                _clear_marker()
                return done, skipped, _timing_summary(
                    time.time() - t0, extract_s, commit_s, model_times,
                    queue_wait_s, db_s, writer_wait_s,
                    n_samples=n_samples, model_by_kind=model_by_kind,
                    skip_t=skip_t, skip_c=skip_c)
            else:
                t_cls = time.time() - t_m
                model_times.append((t_cls, sha, audio_s))
                model_by_kind["classify"] += t_cls
                jobs.append(("classify", sha, labels))
                did_any = True
                if any(score >= 0.3 and (
                        "speech" in label.lower()
                        or label in ("Conversation",
                                     "Narration, monologue",
                                     "Whispering"))
                       for label, score in labels):
                    speech_count += 1
        if not jobs:
            continue
        n_samples += 1
        if write_q is not None:
            pending_acks[sha] = pending_acks.get(sha, 0) + len(jobs)
            ok = True
            for job in jobs:
                if not _submit(job):
                    print("  writer stopped early: "
                          f"{writer_state['error']}", file=sys.stderr)
                    ok = False
                    break
                submitted += 1
            if not ok:
                break
            _drain_acks()
        else:
            for job in jobs:
                _write_inline(*job)
            done += 1
    print()
    if write_q is not None:
        _shutdown_writer()
        # The writer processed everything ahead of the sentinel,
        # so every submitted result is acknowledged by now —
        # unless it died, in which case acked < submitted and the
        # missing ones are simply re-run next time.
        _drain_acks()
        if acked < submitted:
            print(f"  writer stopped early: {submitted - acked} of "
                  f"{submitted} results were not written",
                  file=sys.stderr)
    _clear_marker()
    timing = _timing_summary(time.time() - t0, extract_s, commit_s,
                             model_times, queue_wait_s, db_s,
                             writer_wait_s, n_samples=n_samples,
                             model_by_kind=model_by_kind,
                             skip_t=skip_t, skip_c=skip_c)
    print(timing["text"])
    return done, skipped, timing


def _timing_summary(wall_s, extract_s, commit_s, model_times,
                    queue_wait_s=0.0, db_s=0.0, writer_wait_s=0.0,
                    n_samples=None, model_by_kind=None,
                    skip_t=0, skip_c=0):
    """Timing breakdown for an _ai_pass run, as text + JSON-able dict.

    model_times is [(seconds, sha, audio seconds)] per model
    call.  The first call includes the model load, so it is
    reported separately from the steady-state average.  When
    prefetching, extract_s overlaps the model instead of adding
    to the wall time — compare extract_s with wall_s to see how
    much was hidden; queue_wait_s is the time the main thread
    spent blocked waiting for the producer, i.e. how much of
    the wall the pipeline failed to hide (near zero when the
    model is the slow stage, near the wall when extraction is).
    db_s is the per-sample INSERT/DELETE time (the writes
    themselves, excluding the commit in commit_s), measured in
    the writer thread when writes are pipelined; writer_wait_s
    is the time the main thread spent blocked handing results
    to the writer (its queue full).  The wall is the main
    thread's elapsed time, so model + queue wait + writer wait
    should account for nearly all of it; db/extract/commit are
    other threads' work that overlaps it.  A large remainder is
    untimed main-thread work and worth a look.  n_samples is
    the sample count for the "for N samples" line — for "both"
    it differs from len(model_times), which counts stage calls
    (two per sample); model_by_kind splits the model total per
    stage when both stages ran; skip_t/skip_c are the per-stage
    skips for "both" — pending samples that already had that
    stage's result, so the stage was not run for them.  Without
    those numbers a classify-only batch reads as a full "both"
    batch at a flattering samples/s, so they are reported in
    the summary whenever either is non-zero.
    """
    n = n_samples if n_samples is not None else len(model_times)
    model_s = sum(t for t, _, _ in model_times)
    first_s = model_times[0][0] if model_times else 0.0
    rest = [t for t, _, _ in model_times[1:]]
    rest_avg = sum(rest) / len(rest) if rest else 0.0
    slowest = sorted(model_times, reverse=True)[:5]
    lines = [
        f"timing: wall {wall_s:.1f}s for {n} samples "
        f"({n / max(wall_s, 0.1):.2f}/s)",
        f"  model {model_s:.1f}s total, first call {first_s:.1f}s "
        f"(includes model load), steady-state avg {rest_avg:.2f}s/sample",
    ]
    split = (model_by_kind is not None
             and model_by_kind.get("transcribe", 0) > 0
             and model_by_kind.get("classify", 0) > 0)
    if split:
        lines.append(
            f"  transcribe model {model_by_kind['transcribe']:.1f}s, "
            f"classify model {model_by_kind['classify']:.1f}s")
    if skip_t or skip_c:
        parts = []
        if skip_t:
            parts.append(
                f"transcribe skipped for {skip_t} "
                f"sample{'s' if skip_t != 1 else ''} "
                "(already had transcripts)")
        if skip_c:
            parts.append(
                f"classify skipped for {skip_c} "
                f"sample{'s' if skip_c != 1 else ''} "
                "(already had labels)")
        lines.append("  stage skips: " + "; ".join(parts))
    lines += [
        f"  extract {extract_s:.1f}s total "
        f"({'overlapped with model' if extract_s < wall_s else 'inline, adds to wall time'}), "
        f"commit {commit_s:.1f}s total",
        f"  db writes {db_s:.1f}s total (INSERTs/DELETEs, "
        f"excluding commit)",
    ]
    if queue_wait_s > 0.05:
        lines.append(
            f"  queue wait {queue_wait_s:.1f}s (main thread stalled "
            f"waiting for extraction)")
    if writer_wait_s > 0.05:
        lines.append(
            f"  writer wait {writer_wait_s:.1f}s (main thread stalled "
            f"waiting for the writer)")
    for t, sha, audio_s in slowest:
        lines.append(f"  slowest: {sha[:16]} model {t:.2f}s, "
                     f"audio {audio_s:.1f}s")
    out = {
        "text": "\n".join(lines),
        "wall_s": round(wall_s, 2),
        "model_s": round(model_s, 2),
        "first_model_s": round(first_s, 2),
        "model_steady_avg_s": round(rest_avg, 3),
        "extract_s": round(extract_s, 2),
        "commit_s": round(commit_s, 2),
        "queue_wait_s": round(queue_wait_s, 2),
        "writer_wait_s": round(writer_wait_s, 2),
        "db_s": round(db_s, 2),
        "slowest": [{"sha": sha, "model_s": round(t, 2),
                     "audio_s": round(a, 1)}
                    for t, sha, a in slowest],
    }
    if split:
        out["transcribe_s"] = round(model_by_kind["transcribe"], 2)
        out["classify_s"] = round(model_by_kind["classify"], 2)
    if skip_t or skip_c:
        out["skip_transcribe"] = skip_t
        out["skip_classify"] = skip_c
    return out


def main_ai(argv, kind):
    what = {"transcribe": "transcription",
            "classify": "classification",
            "both": "transcription and classification"}[kind]
    ap = argparse.ArgumentParser(
        prog=f"mod-sample-db.py {kind}",
        description=f"Run {what} over samples already in the DB "
                    f"(see _ai_pass).")
    ap.add_argument("--db", required=True)
    ap.add_argument("--limit", type=int, default=0,
                    help="only process this many samples (0 = all pending)")
    ap.add_argument("--force", action="store_true",
                    help="re-run samples that already have a result")
    if kind in ("transcribe", "both"):
        ap.add_argument("--model", default="large-v3-turbo",
                        help="faster-whisper model name")
        ap.add_argument("--beam-size", type=int, default=5,
                        help="decoder beam width: 1 is greedy decoding, "
                             "much faster than the default beam 5 at a "
                             "small accuracy cost")
        ap.add_argument("--vad", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="run Silero VAD before transcription; "
                             "--no-vad (the default) is one call over "
                             "the whole clip.  VAD trims non-speech "
                             "but also strips slow/low speech, so it "
                             "is off by default; hallucinated text on "
                             "non-speech is filtered at search time "
                             "by no_speech_prob")
        ap.add_argument("--temperature", type=float, default=None,
                        help="sampling temperature: omit for "
                             "faster-whisper's fallback ladder (retry "
                             "hotter when decoding fails quality "
                             "checks); 0 = single greedy pass, no "
                             "fallback retries (faster and "
                             "deterministic, especially with VAD "
                             "off, where non-speech otherwise climbs "
                             "the ladder)")
    if kind == "classify":
        # The single-stage command keeps its historical --model
        # spelling for the backend; "both" uses --classify-model
        # so --model stays the Whisper model name there.
        ap.add_argument("--model", default="panns", choices=["panns", "clap"],
                        help="classify backend: PANNs CNN14 at 16 kHz "
                             "(default, fixed AudioSet labels) or LAION "
                             "CLAP zero-shot (free-text prompts, 48 kHz)")
    if kind == "classify":
        ap.add_argument("--dominant-rate", action="store_true",
                        help="classify at each sample's dominant "
                             "pattern period rate (3546895/period) "
                             "instead of nominal; only samples "
                             "with sample_periods rows are pending; "
                             "labels stored as "
                             "panns/cnn14-16k@dominant with "
                             "speech-family scores always included")
    if kind == "both":
        ap.add_argument("--classify-model", default="panns",
                        choices=["panns", "clap"],
                        help="classify backend: PANNs CNN14 at 16 kHz "
                             "(default, fixed AudioSet labels) or LAION "
                             "CLAP zero-shot (free-text prompts, 48 kHz)")
    args = ap.parse_args(argv)
    # Fail fast when a model package is missing, before extracting
    # anything: a run that silently processes 0 samples is worse
    # than one that says so up front.
    need_whisper = kind in ("transcribe", "both")
    need_classify = kind in ("classify", "both")
    if need_whisper:
        _validate_temperature(ap, args.temperature)
    if need_whisper:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            print("faster-whisper is not installed: "
                  "pip install faster-whisper", file=sys.stderr)
            return 1
    classify_backend = "panns"
    if kind == "classify":
        classify_backend = args.model
    elif kind == "both":
        classify_backend = args.classify_model
    if need_classify and classify_backend == "clap":
        try:
            import transformers  # noqa: F401
            import soundfile  # noqa: F401
        except ImportError:
            print("transformers/soundfile are not installed: "
                  "pip install transformers soundfile", file=sys.stderr)
            return 1
    elif need_classify:
        try:
            import panns_inference  # noqa: F401
            import torch  # noqa: F401
            import soundfile  # noqa: F401
        except ImportError:
            print("panns-inference/torch/soundfile are not installed: "
                  "pip install panns-inference soundfile",
                  file=sys.stderr)
            return 1
    db = connect_db(args.db)
    done, skipped, timing = _ai_pass(
        db, kind, limit=args.limit, force=args.force,
        model_name=args.model if need_whisper else "large-v3-turbo",
        classify_backend=classify_backend,
        beam_size=args.beam_size if need_whisper else 5,
        vad_filter=args.vad if need_whisper else False,
        temperature=args.temperature if need_whisper else None,
        dominant_rate=(getattr(args, "dominant_rate", False)
                       and kind == "classify"))
    db.close()
    print(json.dumps({"kind": kind, "done": done, "skipped": skipped,
                      "timing": {k: v for k, v in timing.items()
                                 if k != "text"}},
                     indent=2))
    return 0


# ---------------------------------------------------------------- search

def _read_wav_mono(path):
    """Read a 16-bit mono WAV written by write_wav() back to float64.

    Returns (audio, rate): audio is in the int8 scale write_wav
    stored (int16 / 256), rate is the WAV header's framerate, so
    a --similar-wav search fingerprints it at the right rate
    instead of assuming the MOD nominal rate.
    """
    with wave.open(path, "rb") as w:
        n = w.getnframes()
        rate = w.getframerate()
        raw = w.readframes(n)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
    return pcm / 256.0, rate


_SAMPLE_COLS = """
  s.sha256, s.n_bytes, s.wav_path, g.group_id,
  t.model AS tmodel, t.language, t.text, t.confidence, t.no_speech_prob,
  r.text AS rescue_text, r.factor AS rescue_factor,
  r.attestations AS rescue_attestations,
  (SELECT group_concat(DISTINCT o.sample_name)
     FROM occurrences o WHERE o.sample_sha = s.sha256) AS names,
  (SELECT group_concat(DISTINCT m.song_name)
     FROM occurrences o JOIN mods m ON m.mod_sha = o.mod_sha
    WHERE o.sample_sha = s.sha256) AS songs,
  (SELECT COUNT(*) FROM occurrences o WHERE o.sample_sha = s.sha256)
     AS n_occurrences,
  (SELECT group_concat(l.label || ':' || printf('%.2f', l.score), '; ')
     FROM labels l WHERE l.sample_sha = s.sha256) AS labels
"""


def _row_to_hit(row):
    keys = ["sha256", "n_bytes", "wav_path", "group_id", "tmodel",
            "language", "text", "confidence", "no_speech_prob",
            "rescue_text", "rescue_factor", "rescue_attestations",
            "names", "songs", "n_occurrences", "labels"]
    hit = dict(zip(keys, row))
    return hit


def _append_reversed_twins(db, hits):
    """Insert each hit's reversed twin(s) after it, annotated.

    A twin is an exact reversed-hash match
    (a.reversed_sha256 = b.sha256, either direction) or a
    reversed_pairs fingerprint match.  The twin is its own hit
    with its own names/songs/transcript, plus reversed_of (the
    hit it twins) and reversed_cosine (1.0 for exact-hash).
    Twins already in hits are not duplicated.  On a DB where
    neither backfill nor `reversed` has run, hits are unchanged.
    """
    tables = {r[0] for r in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    cols = [r[1] for r in db.execute("PRAGMA table_info(samples)")]
    have_pairs = "reversed_pairs" in tables
    have_hash = "reversed_sha256" in cols
    if not (have_pairs or have_hash):
        return hits
    present = {h["sha256"] for h in hits}
    out = []
    for hit in hits:
        out.append(hit)
        twins = {}
        if have_pairs:
            for a, b, cosine in db.execute(
                    "SELECT sha_a, sha_b, cosine FROM reversed_pairs "
                    "WHERE sha_a=? OR sha_b=?",
                    (hit["sha256"], hit["sha256"])):
                twin = b if a == hit["sha256"] else a
                twins[twin] = cosine
        if have_hash:
            for (twin,) in db.execute(
                    "SELECT sha256 FROM samples "
                    "WHERE reversed_sha256=?", (hit["sha256"],)):
                twins[twin] = 1.0
            row = db.execute(
                "SELECT reversed_sha256 FROM samples WHERE sha256=?",
                (hit["sha256"],)).fetchone()
            if row and row[0]:
                exists = db.execute(
                    "SELECT 1 FROM samples WHERE sha256=?",
                    (row[0],)).fetchone()
                if exists:
                    twins[row[0]] = 1.0
        for twin_sha, cosine in sorted(twins.items()):
            if twin_sha in present or twin_sha == hit["sha256"]:
                continue
            row = db.execute(
                f"SELECT {_SAMPLE_COLS} FROM samples s "
                "LEFT JOIN transcripts t ON t.sample_sha = s.sha256 "
                "LEFT JOIN groups g ON g.sample_sha = s.sha256 "
                "LEFT JOIN rescue_transcripts r ON r.sample_sha = s.sha256 "
                "WHERE s.sha256 = ?", (twin_sha,)).fetchone()
            if row is None:
                continue
            twin_hit = _row_to_hit(row)
            twin_hit["reversed_of"] = hit["sha256"]
            twin_hit["reversed_cosine"] = round(cosine, 4)
            out.append(twin_hit)
            present.add(twin_sha)
    return out


def search_db(db_path, text=None, label=None, min_score=0.0, name=None,
              mod=None, sha=None, group=None, speech_only=False,
              min_confidence=None, similar_sha=None, similar_wav=None,
              near_threshold=0.92, limit=20):
    """Return a list of hit dicts. Filters combine with AND.

    --similar-* is search-by-example: rank every sample by its
    waveform-fingerprint cosine against the target, and return those
    >= near_threshold, best first.  The spectral fingerprint is NOT
    used here: on real MODs unrelated samples score 0.88-0.95 on it.
    """
    db = sqlite3.connect(db_path)
    db.execute("CREATE TABLE IF NOT EXISTS rescue_transcripts "
               "(sample_sha TEXT PRIMARY KEY, text TEXT, "
               "factor REAL, attestations INTEGER, model TEXT)")
    if similar_sha or similar_wav:
        if similar_wav:
            audio, wav_rate = _read_wav_mono(similar_wav)
            target_wfp = waveform_fingerprint(audio, src_rate=wav_rate)
        else:
            row = db.execute(
                "SELECT waveform_fp FROM samples "
                "WHERE sha256 LIKE ?", (similar_sha + "%",)).fetchone()
            if not row or not row[0]:
                raise ValueError(f"no sample with sha prefix {similar_sha}")
            target_wfp = unpack_waveform_fp(row[0])
        scored = []
        for sha2, wfp in db.execute(
                "SELECT sha256, waveform_fp FROM samples"):
            if not wfp:
                continue
            score = cosine(target_wfp, unpack_waveform_fp(wfp))
            if score >= near_threshold:
                scored.append((score, sha2))
        scored.sort(reverse=True)
        hits = []
        for score, sha2 in scored[:limit]:
            row = db.execute(
                f"SELECT {_SAMPLE_COLS} FROM samples s "
                "LEFT JOIN transcripts t ON t.sample_sha = s.sha256 "
                "LEFT JOIN groups g ON g.sample_sha = s.sha256 "
                "LEFT JOIN rescue_transcripts r ON r.sample_sha = s.sha256 "
                "WHERE s.sha256 = ?", (sha2,)).fetchone()
            hit = _row_to_hit(row)
            hit["similarity"] = round(score, 3)
            hits.append(hit)
        hits = _sample_master_links(db, hits)
        db.close()
        return hits

    where, params = ["1=1"], []
    if text:
        where.append("(t.text LIKE ? OR r.text LIKE ?)")
        params += [f"%{text}%", f"%{text}%"]
    if label:
        where.append(
            "EXISTS (SELECT 1 FROM labels l2 WHERE l2.sample_sha = s.sha256 "
            "AND l2.label = ? AND l2.score >= ?)")
        params += [label, min_score]
    if name:
        where.append(
            "EXISTS (SELECT 1 FROM occurrences o2 WHERE o2.sample_sha = s.sha256 "
            "AND o2.sample_name LIKE ?)")
        params.append(f"%{name}%")
    if mod:
        where.append(
            "EXISTS (SELECT 1 FROM occurrences o3 JOIN mods m3 "
            "ON m3.mod_sha = o3.mod_sha WHERE o3.sample_sha = s.sha256 "
            "AND (m3.song_name LIKE ? OR m3.path LIKE ?))")
        params += [f"%{mod}%", f"%{mod}%"]
    if sha:
        where.append("s.sha256 LIKE ?")
        params.append(sha + "%")
    if group:
        where.append("g.group_id = ?")
        params.append(group)
    if speech_only:
        where.append("((t.text IS NOT NULL AND t.text != '') "
                     "OR (r.text IS NOT NULL AND r.text != ''))")
    if min_confidence is not None:
        where.append("t.confidence >= ?")
        params.append(min_confidence)
    rows = db.execute(
        f"SELECT {_SAMPLE_COLS} FROM samples s "
        "LEFT JOIN transcripts t ON t.sample_sha = s.sha256 "
        "LEFT JOIN groups g ON g.sample_sha = s.sha256 "
                "LEFT JOIN rescue_transcripts r ON r.sample_sha = s.sha256 "
        f"WHERE {' AND '.join(where)} LIMIT ?", params + [limit]).fetchall()
    hits = _append_reversed_twins(db, [_row_to_hit(r) for r in rows])
    hits = _sample_master_links(db, hits)
    db.close()
    return hits


def _sample_master_links(db, hits):
    """Cache Sample Master site links per sample SHA-256.

    Their API resolves SHA-256; site URL carries SHA-1.
    Cached in sample_master(sha256, site_url); '' = not found.
    """
    db.execute("CREATE TABLE IF NOT EXISTS sample_master "
               "(sha256 TEXT PRIMARY KEY, site_url TEXT)")
    import urllib.request
    for h in hits:
        row = db.execute(
            "SELECT site_url FROM sample_master WHERE sha256=?",
            (h["sha256"],)).fetchone()
        if row is not None:
            h["sample_master"] = row[0] or None
            continue
        url = ""
        try:
            req = urllib.request.Request(
                "https://api.modsamplemaster.org/v1/samples/"
                + h["sha256"],
                headers={"User-Agent": "mod-sample-db"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.load(resp)
            url = (data.get("urls") or {}).get("site") or ""
            if not url:
                h["sample_master"] = None
                continue
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print("samplemaster rate limited; "
                      "remaining links skipped", file=sys.stderr)
                break
            if e.code != 404:
                h["sample_master"] = None
                continue
            url = ""
        except Exception:
            h["sample_master"] = None
            continue
        db.execute("INSERT OR REPLACE INTO sample_master "
                   "VALUES (?,?)", (h["sha256"], url))
        db.commit()
        h["sample_master"] = url or None
    return hits


def print_hits(hits, as_json=False):
    if as_json:
        print(json.dumps(hits, indent=2, default=str))
        return
    if not hits:
        print("no matches")
        return
    for h in hits:
        line = f"{h['sha256'][:16]}  group={h['group_id'] or '-'}  " \
               f"uses={h['n_occurrences']}  names={h['names'] or '-'}"
        if h.get("similarity") is not None:
            line += f"  similarity={h['similarity']:.3f}"
        if h.get("reversed_of"):
            line += (f"  reversed_of={h['reversed_of'][:16]}"
                     f" cosine={h['reversed_cosine']:.4f}")
        print(line)
        if h["songs"]:
            print(f"    in: {h['songs']}")
        if h["text"]:
            print(f"    says: {h['text']!r} "
                  f"({h['language'] or '?'}, conf={h['confidence']})")
        if h.get("rescue_text"):
            print(f"    rescue: {h['rescue_text']!r} "
                  f"@{h['rescue_factor']}x "
                  f"attestations={h['rescue_attestations']}")
        if h["labels"]:
            print(f"    labels: {h['labels']}")
        if h["wav_path"]:
            print(f"    wav: {h['wav_path']}")
        if h.get("sample_master"):
            print(f"    samplemaster: {h['sample_master']}")


def main_search(argv):
    ap = argparse.ArgumentParser(prog="mod-sample-db.py search",
                                 description="Search the sample database.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--text", help="substring of the transcript")
    ap.add_argument("--label", help="audio label, e.g. 'Kick drum'")
    ap.add_argument("--min-score", type=float, default=0.0,
                    help="minimum label score (with --label)")
    ap.add_argument("--name", help="substring of the MOD sample name")
    ap.add_argument("--mod", help="substring of song name or MOD path")
    ap.add_argument("--sha", help="SHA-256 prefix of the sample")
    ap.add_argument("--group", help="near-duplicate group id, e.g. g0003")
    ap.add_argument("--speech-only", action="store_true",
                    help="only samples with a transcript")
    ap.add_argument("--min-confidence", type=float,
                    help="minimum transcript confidence")
    ap.add_argument("--similar-sha", help="find near-duplicates of this sample")
    ap.add_argument("--similar-wav", help="find near-duplicates of this WAV file")
    ap.add_argument("--threshold", type=float, default=0.92,
                    help="similarity threshold for --similar-*")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        hits = search_db(args.db, text=args.text, label=args.label,
                         min_score=args.min_score, name=args.name,
                         mod=args.mod, sha=args.sha, group=args.group,
                         speech_only=args.speech_only,
                         min_confidence=args.min_confidence,
                         similar_sha=args.similar_sha,
                         similar_wav=args.similar_wav,
                         near_threshold=args.threshold, limit=args.limit)
    except (sqlite3.Error, ValueError) as e:
        print(f"search failed: {e}", file=sys.stderr)
        return 1
    print_hits(hits, as_json=args.json)
    return 0


def _group_lsh(db, shas, mat, near_threshold=0.92):
    """LSH grouping for large n: see group_samples docstring.

    192 random hyperplanes (fixed seed, so regroup is reproducible),
    16 bands of 12 bits.  Only samples sharing a band hash are compared,
    in per-bucket BLAS products, and matches are merged with
    union-find.  A bucket whose members are already all in one group
    from an earlier band is skipped: a near-identical cluster lands
    in the same bucket in every band, and re-checking it is pure
    waste.  Zero-norm rows (silent/constant samples) are skipped
    up front: they never group, and without the skip they would all
    share the all-zero hash and land in one giant bucket.
    """
    import time
    from collections import defaultdict
    n = len(shas)
    t0 = time.time()
    norms = np.linalg.norm(mat, axis=1)
    live = np.flatnonzero(norms > 0)
    rng = np.random.default_rng(20261206)
    planes = rng.standard_normal((192, 512)).astype(np.float32)
    signs = (mat[live] @ planes.T) > 0  # (n_live, 192) bool
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pairs_checked = 0
    for band in range(16):
        bits = signs[:, band * 12:(band + 1) * 12]
        # pack 12 bits into a bucket key (packbits pads to 2 bytes)
        packed = np.packbits(bits, axis=1)
        keys = (packed[:, 0].astype(np.int64) << 8) | packed[:, 1].astype(np.int64)
        buckets = defaultdict(list)
        for pos, k in enumerate(keys):
            buckets[int(k)].append(live[pos])
        for members in buckets.values():
            if len(members) < 2:
                continue
            # Skip a bucket whose members are already all in one group:
            # a near-identical cluster lands in the same bucket in every
            # band, and re-checking it in each band is pure waste.
            if len({find(m) for m in members}) == 1:
                continue
            idx = np.array(members, dtype=int)
            # A huge bucket (e.g. many near-identical stock samples)
            # is chunked so no single product blows up memory.
            for s in range(0, len(idx), 2000):
                chunk = idx[s:s + 2000]
                sims = mat[chunk] @ mat[idx].T
                pairs_checked += int(sims.size)
                ii, jj = np.where(sims >= near_threshold)
                for a, b in zip(ii.tolist(), jj.tolist()):
                    if chunk[a] < idx[b]:
                        union(int(chunk[a]), int(idx[b]))
        print(f"\rGrouping (LSH): band {band + 1}/16, "
              f"{len(buckets)} buckets, {pairs_checked} pairs checked "
              f"({time.time() - t0:.1f}s)", end="", flush=True)
    print()
    # Union-find components -> groups, in first-appearance order.
    comps = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(shas[i])
    group_of, groups = {}, []
    for members in comps.values():
        gid = f"g{len(groups):04d}"
        for sha in members:
            group_of[sha] = gid
        groups.append((gid, members))
    db.execute("DELETE FROM groups")
    for sha, gid in group_of.items():
        db.execute("INSERT INTO groups VALUES (?,?)", (sha, gid))
    db.commit()
    return group_of, groups


def group_samples(db, near_threshold=0.92):
    """Greedy near-duplicate grouping, waveform fingerprint only.

    Returns (group_of, groups).  The spectral fingerprint is stored
    in the DB but deliberately not used: see the module docstring.

    The comparison is vectorised, not a Python double loop: the
    fingerprints are stacked into one matrix and similarities are
    computed in blocks of 256 seeds with one BLAS matrix product
    per block, with candidate members found by a NumPy mask instead
    of a per-pair Python loop.  That is exact, and it groups 5,000
    samples in 13.5s on this throttled sandbox — but it is still
    O(n^2) in total and in memory per block (a 256 x n product),
    so at 50,000 samples it is roughly twenty minutes and at
    100,000+ it is the same OOM-prone wall the photo scanner hit
    in December 2026, when its grouping pass died silently after
    loading ~27,800 sidecars at once.  Above 3,000 samples this
    function therefore switches to locality-sensitive hashing
    (LSH): 192 random hyperplanes in 16 bands of 12 bits, so only
    samples sharing a band hash are ever compared, in small
    per-bucket BLAS products.  A true pair at cosine 0.92 agrees
    on a random hyperplane with probability 0.872, so it shares
    a whole 12-bit band with probability ~0.19 and at least one
    of 16 bands with probability ~0.97; an unrelated pair shares
    a given band with probability 1/4096 and at least one of 16
    bands with probability ~0.004.  Measured on 100,000 synthetic
    vectors with 180 planted duplicates: recall 0.983 at cosine
    0.92, 1.000 at 0.95 and 0.98, 37M pairs where the exact form
    would need 5B.  (The earlier 6-band/8-bit shape claimed ~0.99
    recall, but that rested on a 0.93 hyperplane-agreement figure;
    the correct value is 0.872, which gives ~0.91 recall at the
    threshold — confirmed by the same simulation — and at 1.3M
    samples its 256 buckets per band hold ~5,000 samples each, so
    it checks ~47B pairs, about 9 hours.  The 16-band/12-bit shape
    cuts that to ~13B pairs, about 2 hours, with better recall.)
    The LSH path is approximate by design — a ~2% miss rate on
    pairs right at the threshold — and it uses union-find
    (connected components) rather than the greedy seed order,
    so group ids can differ from the exact path on the same data.
    """
    import time
    rows = db.execute(
        "SELECT sha256, waveform_fp FROM samples").fetchall()
    if not rows:
        return {}, []
    shas = [sha for sha, _ in rows]
    mat = np.zeros((len(rows), 512), dtype=np.float32)
    for i, (_, wfp) in enumerate(rows):
        if wfp:
            v = unpack_waveform_fp(wfp)
            if len(v) == 512:
                mat[i] = v
    # Rows with a zero fingerprint (silent/constant samples) stay
    # zero, so their dot product is 0 and they never group — same
    # behaviour as the old per-pair cosine.
    n = len(rows)
    if n >= 3000:
        return _group_lsh(db, shas, mat, near_threshold)
    group_of, groups = {}, []
    grouped = np.zeros(n, dtype=bool)
    t0 = time.time()
    last_tick = 0.0
    block = 256
    for start in range(0, n, block):
        end = min(start + block, n)
        # Similarities of this block's seeds to every sample.
        sims_block = mat[start:end] @ mat.T
        for local, i in enumerate(range(start, end)):
            if grouped[i]:
                continue
            sha = shas[i]
            gid = f"g{len(groups):04d}"
            members = [sha]
            group_of[sha] = gid
            grouped[i] = True
            sims = sims_block[local]
            cand = np.flatnonzero(
                (~grouped) & (sims >= near_threshold)
                & (np.arange(n) > i))
            for j in cand:
                grouped[j] = True
                group_of[shas[j]] = gid
                members.append(shas[j])
            groups.append((gid, members))
        now = time.time()
        if now - last_tick >= 0.5 or end == n:
            last_tick = now
            print(f"\rGrouping: seed {end}/{n} "
                  f"groups={len(groups)} grouped={int(grouped.sum())} "
                  f"({now - t0:.1f}s)",
                  end="", flush=True)
    print()
    db.execute("DELETE FROM groups")
    for sha, gid in group_of.items():
        db.execute("INSERT INTO groups VALUES (?,?)", (sha, gid))
    db.commit()
    return group_of, groups


def reversed_pairs(db, threshold=0.92):
    """Find reversed-copy pairs by waveform fingerprint.

    Compares each sample's fingerprint reversed in time
    (fp[::-1]) against every sample's forward fingerprint;
    pairs at cosine >= threshold are stored in reversed_pairs
    (sha_a < sha_b, rebuilt wholesale).  Exact-hash reverse
    matches (a.reversed_sha256 = b.sha256) are included even
    if a fingerprint is missing/zero.  Self-matches are
    counted (time-symmetric samples) but not stored.

    Exact blocked comparison below 3,000 samples; above that,
    the same 16-band x 12-bit LSH as grouping, cross-set:
    forward and reversed fingerprints are hashed into the
    same buckets and only bucket-mates are compared.
    Returns (pairs, self_matches).
    """
    import time
    from collections import defaultdict
    rows = db.execute(
        "SELECT sha256, waveform_fp, reversed_sha256 "
        "FROM samples").fetchall()
    shas = [r[0] for r in rows]
    index = {sha: i for i, sha in enumerate(shas)}
    mat = np.zeros((len(rows), 512), dtype=np.float32)
    for i, (_, wfp, _) in enumerate(rows):
        if wfp:
            v = unpack_waveform_fp(wfp)
            if len(v) == 512:
                mat[i] = v
    rev = mat[:, ::-1]
    found = {}

    def record(i, j, cosine):
        if i == j:
            return
        a, b = sorted((shas[i], shas[j]))
        if (a, b) not in found or cosine > found[(a, b)]:
            found[(a, b)] = float(cosine)

    n = len(rows)
    t0 = time.time()
    if n < 3000:
        for start in range(0, n, 256):
            sims = rev[start:start + 256] @ mat.T
            ii, jj = np.where(sims >= threshold)
            for a, b in zip(ii.tolist(), jj.tolist()):
                record(start + a, b, sims[a, b])
    else:
        norms = np.linalg.norm(mat, axis=1)
        live = np.flatnonzero(norms > 0)
        rng = np.random.default_rng(20261206)
        planes = rng.standard_normal((192, 512)).astype(np.float32)
        signs_f = (mat[live] @ planes.T) > 0
        signs_r = (rev[live] @ planes.T) > 0
        pairs_checked = 0
        for band in range(16):
            def keys_of(signs):
                bits = signs[:, band * 12:(band + 1) * 12]
                packed = np.packbits(bits, axis=1)
                return ((packed[:, 0].astype(np.int64) << 8)
                        | packed[:, 1].astype(np.int64))
            buckets_f = defaultdict(list)
            for pos, k in enumerate(keys_of(signs_f)):
                buckets_f[int(k)].append(live[pos])
            buckets_r = defaultdict(list)
            for pos, k in enumerate(keys_of(signs_r)):
                buckets_r[int(k)].append(live[pos])
            for k, r_members in buckets_r.items():
                f_members = buckets_f.get(k)
                if not f_members:
                    continue
                r_idx = np.array(r_members, dtype=int)
                f_idx = np.array(f_members, dtype=int)
                for st in range(0, len(r_idx), 2000):
                    chunk = r_idx[st:st + 2000]
                    sims = rev[chunk] @ mat[f_idx].T
                    pairs_checked += int(sims.size)
                    ii, jj = np.where(sims >= threshold)
                    for a, b in zip(ii.tolist(), jj.tolist()):
                        record(int(chunk[a]), int(f_idx[b]),
                               sims[a, b])
            print(f"\rReversed (LSH): band {band + 1}/16, "
                  f"{pairs_checked} pairs checked, "
                  f"{len(found)} pairs ({time.time() - t0:.1f}s)",
                  end="", flush=True)
        print()
    # Exact-hash matches, including any with missing fingerprints.
    for sha, _, reversed_sha in rows:
        if reversed_sha and reversed_sha in index:
            record(index[sha], index[reversed_sha], 1.0)
    self_matches = int(np.sum(
        np.einsum("ij,ij->i", rev, mat) >= threshold)) if n else 0
    db.execute("DELETE FROM reversed_pairs")
    for (a, b), cosine in sorted(found.items()):
        db.execute("INSERT INTO reversed_pairs VALUES (?,?,?)",
                   (a, b, cosine))
    _commit_with_retry(db)
    return found, self_matches


def main_reversed(argv):
    ap = argparse.ArgumentParser(
        prog="mod-sample-db.py reversed",
        description="Find reversed-copy sample pairs by waveform "
                    "fingerprint (fp reversed vs forward, cosine "
                    ">= threshold), plus exact reversed-hash "
                    "matches, and store them in reversed_pairs.  "
                    "Rebuilt wholesale each run, like regroup.  "
                    "CPU-only, from stored fingerprints.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--threshold", type=float, default=0.92)
    args = ap.parse_args(argv)
    db = connect_db(args.db)
    pairs, self_matches = reversed_pairs(db, args.threshold)
    db.close()
    print(json.dumps({"reversed_pairs": len(pairs),
                      "time_symmetric_self_matches": self_matches},
                     indent=2))
    for (a, b), cosine in sorted(pairs.items(),
                                 key=lambda kv: -kv[1])[:20]:
        print(f"rev {a[:16]} <-> {b[:16]} cosine {cosine:.4f}")
    return 0


def main_regroup(argv):
    ap = argparse.ArgumentParser(
        prog="mod-sample-db.py regroup",
        description="Re-derive near-duplicate groups from stored fingerprints.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--threshold", type=float, default=0.92)
    args = ap.parse_args(argv)
    db = connect_db(args.db)
    _, groups = group_samples(db, args.threshold)
    multi = [g for g in groups if len(g[1]) > 1]
    print(json.dumps({"near_groups": len(groups),
                      "multi_member_groups": len(multi),
                      "grouped_samples": sum(len(m) for _, m in multi)},
                     indent=2))
    for gid, members in multi:
        print(f"near-dup {gid}: {len(members)} samples")
        for m in members:
            print(f"    {m[:16]}")
    db.close()
    return 0


# Filler sample names: names that carry no information about the
# instrument, so `names` does not count them.  A name is filler if:
#   * it is empty or whitespace-only, or
#   * it contains no alphanumeric character at all (a run of
#     punctuation, e.g. '---------------------' or '.'), or
#   * it is, case-insensitively, one of the generic placeholders
#     below.
# Deliberately NOT excluded: digits-only names ('808', '909', '303'
# are real instrument names) and anything with a letter in it
# ('kick', 'st-01:hihat2', author messages).  Counting is by the
# exact name string (case-sensitive); 'Kick' and 'kick' are two
# names.  The full rule is printed by `names` so nothing is
# dropped silently; --show-filler lists the excluded names too.
FILLER_NAMES = frozenset({
    "untitled", "unnamed", "no name", "noname", "no-name", "sample",
    "sound", "unknown", "none", "empty", "blank", "n/a", "na",
    "no sample", "not named",
})


def _is_filler_name(name):
    if name is None:
        return True
    s = name.strip()
    if not s:
        return True
    if not any(c.isalnum() for c in s):
        return True
    return s.lower() in FILLER_NAMES


def main_names(argv):
    ap = argparse.ArgumentParser(
        prog="mod-sample-db.py names",
        description="Count sample names across modules: which names are "
                    "attested by more than one file, and whether the same "
                    "name means the same sound (one sample SHA) or many "
                    "different sounds.  Each name is shown with the "
                    "source module(s) it came from (path and song "
                    "title), because a name attested by only one file "
                    "is judged by its source, not by its count.  "
                    "Empty and filler names are excluded unless "
                    "--show-filler is given.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--min-files", type=int, default=2,
                    help="report only names found in at least N distinct "
                         "files (default 2)")
    ap.add_argument("--limit", type=int, default=50,
                    help="report at most N names (0 = all; default 50)")
    ap.add_argument("--examples", type=int, default=2,
                    help="source modules shown per name "
                         "(0 = none; default 2).  The source is "
                         "the point: a name attested by only one "
                         "file is judged by where it came from, "
                         "so each source is shown with its module "
                         "path and song title")
    ap.add_argument("--json", action="store_true",
                    help="machine-readable JSON output")
    ap.add_argument("--show-filler", action="store_true",
                    help="include the filler names in the report too "
                         "(marked as filler) instead of excluding them")
    args = ap.parse_args(argv)
    db = connect_db(args.db)
    n_mods = db.execute("SELECT COUNT(*) FROM mods").fetchone()[0]
    n_occ = db.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0]
    rows = db.execute(
        "SELECT sample_name, COUNT(DISTINCT mod_sha) AS files, "
        "COUNT(*) AS occ, COUNT(DISTINCT sample_sha) AS samples "
        "FROM occurrences GROUP BY sample_name "
        "ORDER BY files DESC, sample_name ASC").fetchall()
    filler = []
    kept = []
    for name, files, occ, samples in rows:
        entry = {"name": name, "files": files, "occurrences": occ,
                 "samples": samples}
        if _is_filler_name(name):
            filler.append(entry)
        else:
            kept.append(entry)
    reported = [e for e in kept if e["files"] >= args.min_files]
    if args.show_filler:
        reported = reported + [dict(e, filler=True) for e in filler
                               if e["files"] >= args.min_files]
        reported.sort(key=lambda e: (-e["files"], e["name"] or ""))
    if args.limit:
        reported = reported[:args.limit]
    if args.examples:
        for e in reported:
            ex = db.execute(
                "SELECT DISTINCT m.path, m.song_name FROM occurrences o "
                "JOIN mods m ON m.mod_sha = o.mod_sha "
                "WHERE o.sample_name IS ? ORDER BY m.path LIMIT ?",
                (e["name"], args.examples)).fetchall()
            # Each source is the module the name came from: its path
            # plus its song title, so a singly-attested name can be
            # judged by where it came from.
            e["examples"] = [{"path": p[0], "song_name": p[1] or ""}
                             for p in ex]
    else:
        for e in reported:
            e["examples"] = []
    db.close()
    summary = {
        "min_files": args.min_files,
        "modules": n_mods,
        "occurrences": n_occ,
        "distinct_names": len(rows),
        "filler_names": len(filler),
        "filler_occurrences": sum(e["occurrences"] for e in filler),
        # Singly-attested names are not a failure — whether one
        # matters depends on its source — so the summary counts
        # them explicitly instead of hiding them behind the
        # --min-files filter.
        "single_file_names": sum(1 for e in kept if e["files"] == 1),
        "filler_rule": "empty/whitespace-only; no alphanumeric "
                       "character; or case-insensitive placeholder: "
                       + ", ".join(sorted(FILLER_NAMES)),
        "reported": len(reported),
    }
    if args.json:
        print(json.dumps({**summary,
                          "filler_excluded": filler,
                          "names": reported}, indent=2))
        return 0
    print(f"sample names in >= {args.min_files} files "
          f"({n_mods} modules, {n_occ} occurrences, "
          f"{len(rows)} distinct names; "
          f"{len(filler)} filler names excluded, "
          f"{summary['filler_occurrences']} occurrences; "
          f"{summary['single_file_names']} non-filler names "
          f"attested by exactly one file — list them with "
          f"--min-files 1, judged by their source)")
    print(f"filler = empty/whitespace-only, no alphanumeric character, "
          f"or placeholder: {', '.join(sorted(FILLER_NAMES))}")
    if not reported:
        print("no names attested by that many files")
        return 0
    print(f"{'files':>6} {'occ':>6} {'samples':>7}  name")
    for e in reported:
        tag = " [filler]" if e.get("filler") else ""
        line = (f"{e['files']:>6} {e['occurrences']:>6} "
                f"{e['samples']:>7}  {e['name']!r}{tag}")
        if e["examples"]:
            label = "source:" if len(e["examples"]) == 1 else "sources:"
            srcs = []
            for s in e["examples"]:
                one = s["path"]
                if s["song_name"]:
                    one += f' ("{s["song_name"]}")'
                srcs.append(one)
            line += f"  {label} " + ", ".join(srcs)
        print(line)
    return 0


# ---------------------------------------------------------------- backfill

def _backfill_rate(db, sha, module_cache):
    """Native rate (Hz) for one sample: the rate
    _extract_sample_audio reports for it — the first recorded
    occurrence's header rate (IT c5speed, S3M c2spd, XM
    finetune+relative note; MOD falls back to the 8287 Hz C-2
    nominal rate), or the stored WAV's header rate when a WAV
    exists (write_wav wrote it at that same rate).  Returns None
    when the audio is unavailable, so the pass skips the sample
    instead of storing a wrong value.  This is the same rate
    the stored fingerprint was computed from: the scan
    fingerprints a sample only on first sight, from its first
    occurrence's rate, so storing that rate on the sample is
    consistent with the fingerprint's existing one-rate-per-SHA
    assumption.  (The rate is in principle per-occurrence — the
    same audio can carry a different header rate in another
    module — but the fingerprint already bakes in one rate per
    SHA, so per-sample storage follows the assumption the DB
    already makes.  Per-occurrence rates would need a new
    column on `occurrences`, not on `samples`.)
    """
    got = _extract_sample_audio(db, sha, module_cache)
    if got is None:
        return None
    return int(got[1])


# Derived per-sample attributes that the scan did not always
# store.  The scan skips modules already in the DB, so when a
# new attribute is added here, samples indexed before it was
# added never get it from the scan — the `backfill` subcommand
# fills it in afterwards instead of re-scanning (which would
# redo the hash, the two fingerprints, the WAV write and any AI
# stage for every sample).
#
# To add an attribute, add one entry: the `samples` column to
# fill (add it to SCHEMA and _migrate_schema first — a column
# added to SCHEMA alone does not reach existing DBs), and a
# compute function (db, sha, module_cache) -> value or None.
# The compute gets the shared parsed-module cache (OrderedDict,
# LRU cap 16, same as _extract_sample_audio), so samples
# sharing a source module parse it once; it should compute
# ONLY what the attribute needs (the rate compute above does
# not need the audio at all — it takes the rate
# _extract_sample_audio already resolved) and return None when
# the sample's audio is unavailable (source module moved, slot
# out of range), so the pass skips it instead of storing a
# wrong value.  A sample is pending while its column is NULL;
# --force recomputes it anyway.  The pass commits per sample
# and is idempotent: a re-run with nothing pending does nothing.
def _backfill_reversed_sha256(db, sha, module_cache):
    """Reversed hash for one sample, from its first occurrence.

    Re-parses the source module (module_cache shared with the
    backfill pass) and hashes the slot's sample reversed in
    time, exactly as the scan does for new samples.  Returns
    None when the source is unavailable or the re-parsed
    sample's forward hash does not match sha (parser or file
    changed since scan), so a wrong reversed hash is never
    stored.
    """
    occ = db.execute(
        "SELECT o.slot, m.path FROM occurrences o "
        "JOIN mods m ON m.mod_sha = o.mod_sha "
        "WHERE o.sample_sha=? ORDER BY o.id LIMIT 1",
        (sha,)).fetchone()
    if not occ:
        return None
    slot, path = occ
    samples = None
    if module_cache is not None:
        try:
            st = os.stat(path)
            entry = module_cache.get(path)
            if (entry is not None and entry[0] == st.st_size
                    and entry[1] == st.st_mtime_ns):
                module_cache.move_to_end(path)
                samples = entry[2]
        except OSError:
            pass
    if samples is None:
        try:
            _, samples = _parse_module(path)
        except Exception:  # noqa: BLE001 - source unreadable
            return None
        if module_cache is not None:
            try:
                st = os.stat(path)
                module_cache[path] = (st.st_size, st.st_mtime_ns,
                                      samples)
                while len(module_cache) > 16:
                    module_cache.popitem(last=False)
            except OSError:
                pass
    if slot < 0 or slot >= len(samples):
        return None
    fwd, rev = _sample_hashes(samples[slot])
    return rev if fwd == sha else None


BACKFILL_ATTRS = {
    "rate": {
        "column": "rate",
        "description": "native sample rate in Hz (first "
                       "occurrence's header rate; MOD falls back "
                       "to the 8287 Hz C-2 nominal rate)",
        "compute": _backfill_rate,
    },
    "reversed_sha256": {
        "column": "reversed_sha256",
        "description": "SHA-256 of the sample reversed in time "
                       "(exact reverse-matches join on "
                       "a.reversed_sha256 = b.sha256)",
        "compute": _backfill_reversed_sha256,
    },
}


def _backfill_pending(db, column, force=False):
    """SHAs still missing `column`, ordered by source module.

    The order is the same one _pending_shas uses for the AI
    pass: the first recorded occurrence's module (lowest
    occurrences.id), then SHA, so samples sharing a module are
    processed together and the parsed-module cache reads each
    module once instead of once per sample.  Samples with no
    occurrence sort first on the NULL path.
    """
    where = "1" if force else f"s.{column} IS NULL"
    return [r[0] for r in db.execute(
        "SELECT s.sha256 FROM samples s "
        "LEFT JOIN (SELECT sample_sha, MIN(id) AS fid FROM occurrences "
        "           GROUP BY sample_sha) f ON f.sample_sha = s.sha256 "
        "LEFT JOIN occurrences o ON o.id = f.fid "
        "LEFT JOIN mods m ON m.mod_sha = o.mod_sha "
        f"WHERE {where} ORDER BY m.path, s.sha256").fetchall()]


def _backfill(db, attribute, limit=0, force=False):
    """Fill one derived attribute for samples missing it.

    attribute is a key of BACKFILL_ATTRS.  Follows the AI-pass
    pattern (_ai_pass): a module-ordered pending list, the
    parsed-module LRU cache so each module is parsed once, and
    a per-sample commit (via _commit_with_retry, so a lock held
    by a concurrent scan is waited out) — killing the pass
    loses at most the sample in flight, and a re-run redoes
    exactly the samples still missing the attribute.  It does
    NOT redo the hash, the fingerprints, the WAV write or any
    AI stage: the compute function derives only the attribute.
    Returns (done, skipped, timing dict).
    """
    import time
    from collections import OrderedDict

    spec = BACKFILL_ATTRS.get(attribute)
    if spec is None:
        raise ValueError(
            f"unknown backfill attribute {attribute!r}; available: "
            + ", ".join(sorted(BACKFILL_ATTRS)))
    column = spec["column"]
    compute = spec["compute"]
    pending = _backfill_pending(db, column, force=force)
    if limit:
        pending = pending[:limit]
    print(f"backfill {attribute}: {len(pending)} samples pending",
          flush=True)
    module_cache = OrderedDict()
    done = skipped = 0
    extract_s = commit_s = 0.0
    t0 = time.time()
    # Progress is printed by the progress() helper: a \r line at
    # most every 0.5s plus the final count.  It prints before the
    # sample is processed, so done and skipped lag the [i/total]
    # shown by one during the loop; the final line is exact.
    for sha in progress(pending,
                        lambda p: f"[{p.i}/{p.total}] backfill "
                                  f"done={done} skipped={skipped} "
                                  f"{p.percent:.0f}% "
                                  f"{p.throughput:.1f} samples/s "
                                  f"ETA {p.eta_mmss}"):
        t_e = time.time()
        try:
            value = compute(db, sha, module_cache)
        except Exception as e:  # noqa: BLE001 - skip this sample
            print(f"  backfill {attribute} failed for {sha[:16]}: {e}",
                  file=sys.stderr)
            value = None
        extract_s += time.time() - t_e
        if value is None:
            skipped += 1
        else:
            t_c = time.time()
            # The column name comes from the registry (hardcoded
            # above), never from user input, so this is not a
            # parameter-injection hole.
            db.execute(f"UPDATE samples SET {column}=? WHERE sha256=?",
                       (value, sha))
            _commit_with_retry(db)
            commit_s += time.time() - t_c
            done += 1
    wall = time.time() - t0
    timing = {"wall_s": round(wall, 3),
              "extract_s": round(extract_s, 3),
              "commit_s": round(commit_s, 3),
              "samples_per_s": round(done / wall, 2) if wall > 0 else 0.0,
              "done": done, "skipped": skipped}
    return done, skipped, timing


def main_backfill(argv):
    ap = argparse.ArgumentParser(
        prog="mod-sample-db.py backfill",
        description="Fill a derived per-sample attribute for "
                    "samples already in the DB that lack it (see "
                    "BACKFILL_ATTRS).  The scan skips already-indexed "
                    "modules, so a new attribute never reaches them "
                    "from the scan; this pass re-parses each source "
                    "module once (parsed-module cache, module-ordered) "
                    "and computes only that attribute — it does not "
                    "redo the hash, the fingerprints, the WAV write "
                    "or any AI stage.  Idempotent: a re-run with "
                    "nothing pending does nothing.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--attribute", default="rate",
                    choices=sorted(BACKFILL_ATTRS) + ["magic"],
                    help="which attribute to fill (default: rate)")
    ap.add_argument("--limit", type=int, default=0,
                    help="only process this many samples (0 = all pending)")
    ap.add_argument("--force", action="store_true",
                    help="recompute samples that already have a value")
    args = ap.parse_args(argv)
    db = connect_db(args.db)
    if args.attribute == "magic":
        rows = db.execute(
            "SELECT mod_sha, path FROM mods "
            + ("" if args.force else "WHERE magic IS NULL ")
            + "ORDER BY path").fetchall()
        if args.limit:
            rows = rows[:args.limit]
        done = skipped = 0
        for mod_sha, path in progress(
                rows, lambda p: f"[{p.i}/{p.total}] backfill magic "
                                f"{p.percent:.0f}% "
                                f"{p.throughput:.1f}/s "
                                f"ETA {p.eta_mmss}"):
            magic = _module_magic(path)
            db.execute("UPDATE mods SET magic=? WHERE mod_sha=?",
                       (magic, mod_sha))
            if magic:
                done += 1
            else:
                skipped += 1
            if (done + skipped) % 1000 == 0:
                _commit_with_retry(db)
        _commit_with_retry(db)
        timing = {}
    else:
        done, skipped, timing = _backfill(
            db, args.attribute, limit=args.limit,
            force=args.force)
    db.close()
    print(json.dumps({"kind": "backfill", "attribute": args.attribute,
                      "done": done, "skipped": skipped,
                      "timing": timing}, indent=2))
    return 0


# ---------------------------------------------------------------- periods

def _periods(db, limit=0, force=False):
    """Aggregate pattern periods for modules not yet aggregated.

    MOD only: XM/S3M/IT note usage is a different encoding and
    a later step.  Non-MOD modules are marked done with no rows
    (their samples simply have no period evidence), so the pass
    terminates and resumes cleanly.  Per-module commit.
    Returns (done, skipped, non_mod).
    """
    if force:
        db.execute("DELETE FROM sample_periods")
        db.execute("DELETE FROM period_modules")
        _commit_with_retry(db)
    pending = db.execute(
        "SELECT m.mod_sha, m.path FROM mods m "
        "LEFT JOIN period_modules pm ON pm.mod_sha = m.mod_sha "
        "WHERE pm.mod_sha IS NULL ORDER BY m.path").fetchall()
    if limit:
        pending = pending[:limit]
    print(f"periods: {len(pending)} modules pending", flush=True)
    done = skipped = non_mod = 0
    for mod_sha, path in progress(
            pending,
            lambda p: f"[{p.i}/{p.total}] periods done={done} "
                      f"skipped={skipped} non_mod={non_mod} "
                      f"{p.percent:.0f}% {p.throughput:.1f}/s "
                      f"ETA {p.eta_mmss}"):
        try:
            data, name = _read_expanded(path)
            lower = name.lower()
            is_mod_name = (lower.endswith((".mod", ".mdz"))
                           or lower.startswith("mod."))
            has_magic = (len(data) >= 1084
                         and _mod_magic_channels(data[1080:1084]))
            if not (has_magic or is_mod_name):
                non_mod += 1
                counts = {}
            else:
                try:
                    counts = mod_pattern_periods(data)
                except ValueError:
                    # Named like a MOD but not recognisable as
                    # one (renamed XM/S3M/IT, unlisted magic):
                    # mark done with no counts rather than
                    # aggregating garbage or retrying forever.
                    non_mod += 1
                    counts = {}
        except Exception as e:  # noqa: BLE001 - one bad module
            print(f"  periods failed for {path}: {e}",
                  file=sys.stderr)
            skipped += 1
            continue
        slot_sha = dict(db.execute(
            "SELECT slot, sample_sha FROM occurrences "
            "WHERE mod_sha=?", (mod_sha,)).fetchall())
        for slot, per in counts.items():
            sha = slot_sha.get(slot)
            if sha is None:
                continue  # empty slot played: no sample row
            for period, plays in per.items():
                db.execute(
                    "INSERT INTO sample_periods VALUES (?,?,?) "
                    "ON CONFLICT(sample_sha, period) DO UPDATE "
                    "SET plays = plays + excluded.plays",
                    (sha, period, plays))
        db.execute(
            "INSERT OR IGNORE INTO period_modules VALUES "
            "(?, strftime('%s','now'))", (mod_sha,))
        _commit_with_retry(db)
        done += 1
    return done, skipped, non_mod


def main_periods(argv):
    ap = argparse.ArgumentParser(
        prog="mod-sample-db.py periods",
        description="Aggregate MOD pattern periods per sample "
                    "into sample_periods: how often each sample "
                    "is played at each period across all module "
                    "occurrences.  Playback rate = 3546895 / "
                    "period Hz (period 428 = 8287 Hz nominal, "
                    "678 = 0.63x, 190 = 2.25x), so this is the "
                    "intended-rate evidence for transcription "
                    "and for validating VAD rate peaks.  MOD "
                    "only; other formats are marked done with "
                    "no rows.  Idempotent and resumable: modules "
                    "already aggregated are skipped.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--limit", type=int, default=0,
                    help="only process this many modules (0 = all pending)")
    ap.add_argument("--force", action="store_true",
                    help="clear sample_periods and re-aggregate all modules")
    args = ap.parse_args(argv)
    db = connect_db(args.db)
    done, skipped, non_mod = _periods(
        db, limit=args.limit, force=args.force)
    db.close()
    print(json.dumps({"kind": "periods", "done": done,
                      "skipped": skipped, "non_mod": non_mod},
                     indent=2))
    return 0


# ---------------------------------------------------------------- main scan

def scan(root, db_path, out_dir, do_transcribe=False, do_classify=False,
         near_threshold=0.92, write_audio=True, walk_workers=8,
         walk_cache=None, refresh_walk=False, classify_backend="panns",
         beam_size=5, vad_filter=False, temperature=None,
         limit=0, no_group=False, retry_failed=False):
    if write_audio:
        os.makedirs(out_dir, exist_ok=True)
    db = connect_db(db_path)
    # Interrupting the scan is safe at any point: every MOD is
    # committed as one transaction (db.commit() at the end of its
    # loop iteration), so a kill mid-MOD rolls that MOD back and
    # it is re-scanned cleanly on the next run; everything already
    # committed stays committed.  Restarting is therefore cheap
    # for the scan phase — except for two things this function
    # now avoids repeating:
    #   * the walk itself: --walk-cache saves the module list to
    #     a file (atomically, and refreshed every few seconds
    #     during the walk, so a kill leaves the last complete
    #     snapshot), and a later run with the same --walk-cache
    #     loads it instead of re-walking.  It is a snapshot:
    #     modules added after the cache was written are not in
    #     it — use --refresh-walk to re-walk and overwrite it.
    #   * re-hashing every file to check whether it is already
    #     in the DB: file_index (see SCHEMA) memoises
    #     path -> mod_sha keyed by size+mtime, so a restart
    #     re-reads only files that changed (or are new).
    import time
    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
    _w0 = time.time()
    _w_last = 0.0
    mod_files = []
    _dirs = _files = 0
    _walked = True

    def _save_walk_cache(paths):
        if not walk_cache:
            return
        tmp = f"{walk_cache}.tmp-{os.getpid()}"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(json.dumps({"version": 1, "root": root}) + "\n")
                for p in paths:
                    f.write(json.dumps(p) + "\n")
            os.replace(tmp, walk_cache)
        except OSError:
            pass

    def _load_walk_cache():
        try:
            with open(walk_cache, encoding="utf-8") as f:
                header = json.loads(f.readline())
                if header.get("version") != 1 or header.get("root") != root:
                    return None
                return [json.loads(line) for line in f if line.strip()]
        except (OSError, ValueError):
            return None

    if walk_cache and not refresh_walk:
        cached = _load_walk_cache()
        if cached is not None:
            mod_files = sorted(cached)
            _walked = False
            print(f"Loaded {len(mod_files)} modules from walk cache "
                  f"{walk_cache} (use --refresh-walk to re-walk)")
    if _walked:

        def _scan_dir(path):
            try:
                entries = list(os.scandir(path))
            except OSError:
                return [], [], 0
            mods, subdirs = [], []
            for e in entries:
                try:
                    if e.is_dir(follow_symlinks=False):
                        subdirs.append(e.path)
                    elif (e.is_file(follow_symlinks=False)
                            and _is_module_name(e.name)):
                        mods.append(e.path)
                except OSError:
                    pass
            return mods, subdirs, len(entries)

        _workers = max(1, walk_workers)
        with ThreadPoolExecutor(max_workers=_workers) as _ex:
            _pending = {_ex.submit(_scan_dir, root)}
            while _pending:
                _done, _pending = wait(_pending, timeout=0.1,
                                       return_when=FIRST_COMPLETED)
                for _fut in _done:
                    _mods, _subdirs, _n = _fut.result()
                    mod_files.extend(_mods)
                    _dirs += 1
                    _files += _n
                    for _sub in _subdirs:
                        _pending.add(_ex.submit(_scan_dir, _sub))
                _now = time.time()
                if _now - _w_last >= 0.5:
                    _w_last = _now
                    print(f"\rFinding modules: {_dirs} dirs, {_files} files, "
                          f"{len(mod_files)} modules so far "
                          f"({_dirs / max(_now - _w0, 0.1):.0f} dirs/s, "
                          f"{_workers} workers)",
                          end="", flush=True)
                    if _now - _w0 > 5:
                        _save_walk_cache(mod_files)
        mod_files.sort()
        _save_walk_cache(mod_files)
        print(f"\rFinding modules: {_dirs} dirs, {_files} files, "
              f"{len(mod_files)} modules found in {time.time() - _w0:.1f}s")
        # (Modules are parsed by _parse_module: .mod by parse_mod,
        #  .xm/.s3m/.it by libxmp when it is installed, else trackmod;
        #  a file neither can read is skipped with a note.  Other
        #  tracker formats — OctaMED .okt/.med, .stm, etc. — are not
        #  collected at all: see the module docstring.)
    if limit:
        # A bounded run, for timing tests: process only the first
        # N modules of the (walked or cached) list.  The walk
        # cache still records the full list, and modules past the
        # limit are untouched — a later run without --limit picks
        # them up.  0 (the default) means no limit.
        mod_files = mod_files[:limit]
    stats = {"mods": 0, "mods_skipped": 0, "failed_skipped": 0,
             "failed_new": 0, "slots": 0, "empty_slots": 0,
             "unique_exact": 0, "new_samples": 0, "wav_bytes": 0}
    import time
    _t0 = time.time()
    _walk_s = _t0 - _w0
    # Timing breakdown, the same treatment as the AI pass: the
    # scan's wall is split into disjoint buckets so a slow scan
    # can be told apart into read-bound, parse-bound,
    # fingerprint-bound or DB-bound instead of guessed at.
    # lookup_s is the stat + file_index/mods lookups that decide
    # whether a module is skipped; read_s the file read + SHA-256
    # (+ file_index write); fp_s/wfp_s split the two fingerprints,
    # so the spectral fingerprint's cost — computed for every new
    # sample but used by neither grouping nor search — is visible
    # on its own line.  db_s covers the remaining DB calls (mods /
    # samples / occurrences / transcripts / labels) via the
    # _db_execute helper below; the lookup-phase DB calls are
    # timed inside lookup_s/read_s instead, so no second is
    # counted twice.  The residual ("other") is loop overhead:
    # progress printing, unlooped()/hashing per sample, failed
    # parses, empty slots.
    _lookup_s = _read_s = _parse_s = 0.0
    _fp_s = _wfp_s = 0.0
    _db_s = _commit_s = _model_s = _wav_s = 0.0

    def _db_execute(*a, **k):
        nonlocal _db_s
        _t = time.time()
        try:
            return db.execute(*a, **k)
        finally:
            _db_s += time.time() - _t

    _total = len(mod_files)  # used by the scan timing summary below
    for path in progress(mod_files,
                         lambda p: f"[{p.i}/{p.total}] "
                                   f"{os.path.basename(p.value)[:40]:40s} "
                                   f"mods={stats['mods']} "
                                   f"skipped={stats['mods_skipped']} "
                                   f"failed={stats['failed_skipped'] + stats['failed_new']} "
                                   f"new_samples={stats['new_samples']} "
                                   f"{p.throughput:.1f} mods/s "
                                   f"ETA {p.eta_mmss}"):
        # Reuse the file_index memo when size+mtime are unchanged:
        # otherwise hash the file (and record it for next time).
        # The memo write is committed at once, in its own short
        # transaction: the scan must never hold the write lock
        # across modules, or a concurrent AI pass's writer starves
        # (its ~2 min of commit retries run out and the pass dies).
        # Likewise the per-module work below is split in two: all
        # the slow CPU/IO work (parse, fingerprints, WAVs, inline
        # models) happens first with no transaction open, and the
        # transaction then holds only the INSERTs plus the commit,
        # so the lock is held for milliseconds, not minutes.
        _t = time.time()
        _t_read = 0.0
        _t_memo_commit = 0.0
        _st = None
        _data = None          # expanded bytes, when read this run
        _inner_name = os.path.basename(path)
        _expand_error = None
        try:
            _st = os.stat(path)
            _memo = db.execute(
                "SELECT mod_sha FROM file_index "
                "WHERE path=? AND size=? AND mtime=?",
                (path, _st.st_size, _st.st_mtime)).fetchone()
            mod_sha = _memo[0] if _memo else None
        except OSError:
            mod_sha = None
        if mod_sha is None:
            _tr = time.time()
            with open(path, "rb") as f:
                _raw = f.read()
            try:
                _data, _inner_name = _expand(
                    _raw, os.path.basename(path))
            except Exception as e:  # noqa: BLE001 - recorded below
                _expand_error = e
                _data = _raw
            # Hash of the expanded data: the same module plain,
            # gzipped and zipped is one module.  When expansion
            # itself failed there is no expanded data, so the
            # failure is keyed by the raw file hash.
            mod_sha = hashlib.sha256(_data).hexdigest()
            _t_read = time.time() - _tr
            _read_s += _t_read
            if _st is not None:
                db.execute(
                    "INSERT OR REPLACE INTO file_index VALUES (?,?,?,?)",
                    (path, mod_sha, _st.st_size, _st.st_mtime))
                _tc = time.time()
                _commit_with_retry(db)
                _t_memo_commit = time.time() - _tc
                _commit_s += _t_memo_commit
        _in_db = db.execute("SELECT 1 FROM mods WHERE mod_sha=?",
                            (mod_sha,)).fetchone()
        _lookup_s += time.time() - _t - _t_read - _t_memo_commit
        if _in_db:
            stats["mods_skipped"] += 1
            continue
        if not retry_failed:
            _failed = db.execute(
                "SELECT 1 FROM failed_modules WHERE mod_sha=?",
                (mod_sha,)).fetchone()
            if _failed:
                stats["failed_skipped"] += 1
                continue
        _t = time.time()
        try:
            if _expand_error is not None:
                raise _expand_error
            if _data is None:
                # Memo hit for a module neither indexed nor
                # recorded failed (or --retry-failed): read and
                # expand now.  The expanded hash must match the
                # memo; if it does not, the file changed under
                # an unchanged size+mtime and the new hash wins.
                _data, _inner_name = _read_expanded(path)
                _sha = hashlib.sha256(_data).hexdigest()
                if _sha != mod_sha:
                    # Memo predates expanded hashing (raw file
                    # hash) or the file changed under an unchanged
                    # size+mtime.  Write the expanded hash back so
                    # later scans skip at memo speed, and recheck
                    # both tables under it before parsing.
                    mod_sha = _sha
                    if _st is not None:
                        db.execute(
                            "INSERT OR REPLACE INTO file_index "
                            "VALUES (?,?,?,?)",
                            (path, mod_sha, _st.st_size, _st.st_mtime))
                        _commit_with_retry(db)
                    if db.execute("SELECT 1 FROM mods WHERE mod_sha=?",
                                  (mod_sha,)).fetchone():
                        stats["mods_skipped"] += 1
                        continue
                    if not retry_failed and db.execute(
                            "SELECT 1 FROM failed_modules "
                            "WHERE mod_sha=?", (mod_sha,)).fetchone():
                        stats["failed_skipped"] += 1
                        continue
            song_name, samples = _parse_module_bytes(_data, _inner_name)
        except Exception as e:  # noqa: BLE001 - report and move on
            _desc = _libmagic_desc(path)
            _extra = f" [file: {_desc}]" if _desc else ""
            print(f"  skip {path}: {e}{_extra}", file=sys.stderr)
            db.execute(
                "INSERT OR REPLACE INTO failed_modules "
                "VALUES (?,?,?,?,strftime('%s','now'))",
                (mod_sha, path, str(e), _desc))
            _commit_with_retry(db)
            stats["failed_new"] += 1
            continue
        _parse_s += time.time() - _t
        # Compute phase: no transaction open.  Collect the rows to
        # insert (new samples, occurrences, inline transcripts and
        # labels) instead of writing them as we go, so the slow
        # work — unlooping, both fingerprints, WAV writes, model
        # calls — does not hold the write lock.  seen_shas covers
        # a SHA repeated within this module: the DB check below
        # cannot see a row only collected so far, so without it
        # the same new sample would be fingerprinted twice and
        # inserted twice.
        sample_rows = []
        occ_rows = []
        transcript_rows = []
        label_rows = []
        seen_shas = set()
        for slot, s in enumerate(samples):
            stats["slots"] += 1
            if s["length"] == 0 or len(s["data"]) == 0:
                stats["empty_slots"] += 1
                continue
            raw = s.get("hash_bytes") or s["data"].astype(np.int8).tobytes()
            sha, reversed_sha = _sample_hashes(s)
            occ_rows.append((sha, mod_sha, slot, s["name"], s["volume"]))
            if sha in seen_shas:
                continue
            if _db_execute("SELECT 1 FROM samples WHERE sha256=?",
                           (sha,)).fetchone():
                continue
            seen_shas.add(sha)
            audio = unlooped(s["data"], s["loop_start"], s["loop_len"])
            rate = int(s.get("rate") or NOMINAL_RATE)
            _t = time.time()
            wfp = waveform_fingerprint(audio, src_rate=rate)
            _wfp_s += time.time() - _t
            if write_audio:
                wav_path = os.path.join(out_dir, f"{sha[:16]}.wav")
                _t = time.time()
                write_wav(wav_path, audio, rate=rate)
                _wav_s += time.time() - _t
            else:
                wav_path = None
            sample_rows.append(
                (sha, pack_waveform_fp(wfp), len(raw), len(audio),
                 s["loop_start"], s["loop_len"], wav_path, rate,
                 reversed_sha))
            stats["new_samples"] += 1
            stats["wav_bytes"] += (len(audio) * 2 + 44) if write_audio else 0
            if do_transcribe or do_classify:
                # In-memory: the audio is already here, so the
                # models take the array directly — no temp WAV
                # is written and read back per sample.  Only
                # the model calls are guarded: a DB error must
                # still abort the scan.
                if do_transcribe:
                    try:
                        _t = time.time()
                        r = transcribe_audio(audio, rate,
                                             beam_size=beam_size,
                                             vad_filter=vad_filter,
                                             temperature=temperature)
                        _model_s += time.time() - _t
                    except Exception as e:  # noqa: BLE001
                        print(f"  transcribe failed for {sha[:16]}: "
                              f"{e}", file=sys.stderr)
                        r = None
                    if r:
                        transcript_rows.append(
                            (sha, r["model"], r["language"], r["text"],
                             r["confidence"], r["no_speech_prob"],
                             r["vad"], r["temperature"],
                             r["beam_size"]))
                if do_classify:
                    try:
                        _t = time.time()
                        labels = classify_audio(
                            audio, rate, backend=classify_backend)
                        _model_s += time.time() - _t
                    except Exception as e:  # noqa: BLE001
                        # one bad sample must not abort the scan
                        print(f"  classify failed for {sha[:16]}: "
                              f"{e}", file=sys.stderr)
                        labels = None
                    if labels:
                        label_model = (
                            CLAP_MODEL_NAME
                            if classify_backend == "clap"
                            else PANNS_MODEL_NAME)
                        for label, score in labels:
                            label_rows.append(
                                (sha, label_model, label, score))
        # Insert phase: one short transaction holding only the
        # INSERTs, so the write lock is held for milliseconds.
        _magic = (_data[1080:1084].decode("latin-1")
                  if _data and len(_data) >= 1084
                  and _mod_magic_channels(_data[1080:1084])
                  else None)
        _db_execute(
            "INSERT INTO mods VALUES (?,?,?,strftime('%s','now'),?)",
            (mod_sha, path, song_name, _magic))
        _db_execute("DELETE FROM failed_modules WHERE mod_sha=?",
                    (mod_sha,))
        stats["mods"] += 1
        for row in sample_rows:
            _db_execute(
                "INSERT INTO samples (sha256, waveform_fp, n_bytes, "
                "n_samples, loop_start, loop_len, wav_path, rate, "
                "reversed_sha256) VALUES (?,?,?,?,?,?,?,?,?)", row)
        for row in occ_rows:
            _db_execute(
                "INSERT OR IGNORE INTO occurrences VALUES (NULL,?,?,?,?,?)",
                row)
        for row in transcript_rows:
            _db_execute(
                "INSERT OR REPLACE INTO transcripts VALUES (?,?,?,?,?,?,?,?,?)",
                row)
        for row in label_rows:
            _db_execute(
                "INSERT OR REPLACE INTO labels VALUES (?,?,?,?)", row)
        _t = time.time()
        _commit_with_retry(db)
        _commit_s += time.time() - _t
    stats["unique_exact"] = db.execute(
        "SELECT COUNT(*) FROM samples").fetchone()[0]
    _raw_bytes = db.execute(
        "SELECT COALESCE(SUM(n_bytes), 0) FROM samples").fetchone()[0]
    stats["unique_sample_bytes"] = _raw_bytes
    # A WAV is 16-bit, so 2 bytes per unlooped sample, +44 header.
    # (n_bytes is the hash input — raw 8-bit bytes for MOD, 16-bit
    # quantised PCM for XM/S3M/IT — so it is not the WAV size.)
    _wav_samples = db.execute(
        "SELECT COALESCE(SUM(n_samples), 0) FROM samples").fetchone()[0]
    stats["wav_bytes_if_written"] = _wav_samples * 2 + stats["unique_exact"] * 44
    # near-duplicate grouping, waveform fingerprint only (see
    # group_samples for why the spectral fingerprint is not used).
    # It groups the whole DB, not just this run's modules, so a
    # bounded timing run (--limit) still pays the full grouping
    # cost — --no-group skips it, for timing runs where grouping
    # is not what is being measured.
    if no_group:
        groups = []
        _group_s = 0.0
    else:
        _t = time.time()
        _, groups = group_samples(db, near_threshold)
        _group_s = time.time() - _t
    stats["near_groups"] = len(groups)
    stats["near_grouped"] = sum(len(m) for _, m in groups if len(m) > 1)
    _loop_s = time.time() - _t0
    _other_s = max(_loop_s - _lookup_s - _read_s - _parse_s - _fp_s
                   - _wfp_s - _db_s - _commit_s - _model_s - _wav_s, 0.0)
    stats["timing"] = {
        "walk_s": round(_walk_s, 2),
        "lookup_s": round(_lookup_s, 2),
        "read_s": round(_read_s, 2),
        "parse_s": round(_parse_s, 2),
        "fingerprint_s": round(_fp_s, 2),
        "waveform_s": round(_wfp_s, 2),
        "db_s": round(_db_s, 2),
        "commit_s": round(_commit_s, 2),
        "model_s": round(_model_s, 2),
        "wav_s": round(_wav_s, 2),
        "group_s": round(_group_s, 2),
        "other_s": round(_other_s, 2),
        "loop_s": round(_loop_s, 2),
    }
    print(f"scan timing: walk {_walk_s:.1f}s, loop {_loop_s:.1f}s for "
          f"{_total} modules ({_total / max(_loop_s, 0.1):.1f}/s)")
    print(f"  read {_read_s:.1f}s, lookup {_lookup_s:.1f}s, "
          f"parse {_parse_s:.1f}s")
    print(f"  fingerprint (spectral) {_fp_s:.1f}s, "
          f"waveform {_wfp_s:.1f}s")
    print(f"  db {_db_s:.1f}s, commit {_commit_s:.1f}s, "
          f"grouping {_group_s:.1f}s, other {_other_s:.1f}s")
    if no_group:
        print("  grouping skipped (--no-group)")
    if _model_s > 0:
        print(f"  inline models {_model_s:.1f}s")
    if _wav_s > 0:
        print(f"  wav writes {_wav_s:.1f}s")
    db.close()
    return stats, groups



def main_rate_sweep(argv):
    ap = argparse.ArgumentParser(
        prog="mod-sample-db.py rate-sweep",
        description="Diagnose a sample Whisper misses: transcribe it at "
                    "several playback rates and report the transcript and "
                    "no_speech_prob at each.  A MOD sample's stored rate "
                    "is the nominal 8287 Hz, but speech meant to be played "
                    "slower is really a much lower rate; resampling from "
                    "the stored rate then plays it too fast and too high, "
                    "and Whisper (or its VAD) misses it.  Trying lower "
                    "rates finds the rate at which the speech becomes "
                    "recognisable.  Nothing is written to the DB.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--sha",
                    help="SHA-256 of the sample (a unique prefix is enough)")
    ap.add_argument("--mod",
                    help="substring of song name or MOD path (with --slot)")
    ap.add_argument("--slot", type=int,
                    help="sample slot within --mod")
    ap.add_argument("--factors", default="1,0.5,0.25,0.125,2",
                    help="rate factors to try, comma-separated, relative "
                         "to the stored rate (default 1,0.5,0.25,0.125,2)")
    ap.add_argument("--beam-size", type=int, default=5,
                    help="Whisper decoder beam width (1 = greedy, much "
                         "faster, slightly less accurate)")
    ap.add_argument("--vad", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="run Silero VAD; --no-vad (the default) is "
                         "one call over the whole clip.  VAD strips "
                         "slow/low speech, so it is off by default; "
                         "pass --vad to see its effect at each rate")
    ap.add_argument("--temperature", type=float, default=None,
                    help="sampling temperature: omit for "
                         "faster-whisper's fallback ladder (retry "
                         "hotter when decoding fails quality checks); "
                         "0 = single greedy pass, no fallback retries, "
                         "so rates are compared on equal footing")
    ap.add_argument("--json", action="store_true",
                    help="machine-readable JSON output")
    args = ap.parse_args(argv)
    if bool(args.sha) == bool(args.mod):
        ap.error("give exactly one of --sha or --mod (with --slot)")
    if args.mod and args.slot is None:
        ap.error("--mod needs --slot")
    try:
        factors = [float(f) for f in args.factors.split(",")]
    except ValueError:
        ap.error("--factors must be comma-separated numbers")
    if not factors or any(f <= 0 for f in factors):
        ap.error("--factors must be positive numbers")
    _validate_temperature(ap, args.temperature)
    db = connect_db(args.db)
    # Resolve the sample SHA.
    if args.sha:
        rows = db.execute(
            "SELECT sha256 FROM samples WHERE sha256 LIKE ?",
            (args.sha + "%",)).fetchall()
        if not rows:
            print(f"no sample with SHA prefix {args.sha!r}", file=sys.stderr)
            return 1
        if len(rows) > 1:
            print(f"SHA prefix {args.sha!r} matches {len(rows)} samples; "
                  "give more of it", file=sys.stderr)
            return 1
        sha = rows[0][0]
    else:
        mods = db.execute(
            "SELECT mod_sha, path, song_name FROM mods "
            "WHERE path LIKE '%' || ? || '%' "
            "OR song_name LIKE '%' || ? || '%'",
            (args.mod, args.mod)).fetchall()
        if not mods:
            print(f"no mod matching {args.mod!r}", file=sys.stderr)
            return 1
        if len(mods) > 1:
            print(f"--mod {args.mod!r} matches {len(mods)} mods; "
                  "narrow it down", file=sys.stderr)
            return 1
        occ = db.execute(
            "SELECT sample_sha FROM occurrences "
            "WHERE mod_sha=? AND slot=?",
            (mods[0][0], args.slot)).fetchone()
        if not occ:
            print(f"no sample in slot {args.slot} of {mods[0][1]}",
                  file=sys.stderr)
            return 1
        sha = occ[0]
    occ = db.execute(
        "SELECT sample_name FROM occurrences WHERE sample_sha=? "
        "ORDER BY id LIMIT 1", (sha,)).fetchone()
    name = occ[0] if occ else ""
    got = _extract_sample_audio(db, sha)
    if got is None:
        print(f"audio unavailable for {sha[:16]} (source module moved?)",
              file=sys.stderr)
        return 1
    audio, rate = got
    results = []
    for f in factors:
        # A factor below 1 treats the data as a lower rate than
        # stored, so it plays slower and lower; above 1 is faster
        # and higher.  transcribe_audio resamples from that
        # effective rate to 16 kHz.
        try:
            res = transcribe_audio(audio, rate * f,
                                   beam_size=args.beam_size,
                                   vad_filter=args.vad,
                                   temperature=args.temperature)
        except ValueError as e:
            print(f"factor {f}: {e}", file=sys.stderr)
            continue
        if res is None:
            print("faster-whisper is not installed", file=sys.stderr)
            return 1
        results.append({"factor": f, "rate": rate * f,
                        "text": res["text"],
                        "no_speech_prob": res["no_speech_prob"],
                        "confidence": res["confidence"],
                        "language": res["language"]})
    db.close()
    if not results:
        print("every factor was refused", file=sys.stderr)
        return 1
    # Lowest no_speech_prob wins; None (unknown) counts as worst.
    best = min(results,
               key=lambda r: (r["no_speech_prob"] is None,
                              r["no_speech_prob"]
                              if r["no_speech_prob"] is not None else 1.0))
    if args.json:
        print(json.dumps({
            "sha256": sha, "sample_name": name, "stored_rate": rate,
            "n_samples": len(audio), "results": results,
            "best_factor": best["factor"]}, indent=2))
        return 0
    print(f"sample {name!r} sha256={sha[:16]} stored_rate={rate} Hz "
          f"n_samples={len(audio)}")
    for r in results:
        nsp = ("--" if r["no_speech_prob"] is None
               else f"{r['no_speech_prob']:.2f}")
        text = r["text"] if r["text"] else "(no text)"
        mark = " <-- best" if r is best else ""
        print(f"  factor {r['factor']:<6} rate {r['rate']:<7.0f} Hz  "
              f"no_speech_prob {nsp:<5} {text}{mark}")
    print(f"best: factor {best['factor']} ({best['rate']:.0f} Hz), "
          f"no_speech_prob {best['no_speech_prob']}")
    return 0


def _alt_hash(sample):
    """Hash of the same audio in the other representation.

    Native MOD samples hash as int8 bytes; libxmp/trackmod
    samples hash as 16-bit quantised PCM.  A stored row from
    the other parser for identical audio carries this hash.
    """
    data = sample["data"]
    if sample.get("hash_bytes"):
        return hashlib.sha256(
            data.astype(np.int8).tobytes()).hexdigest()
    pcm = np.clip(data / 128.0, -1.0, 1.0)
    return hashlib.sha256(
        np.round(pcm * 32767).astype(np.int16).tobytes()
    ).hexdigest()


_OLD_MAGICS_31 = {b"M.K.", b"M!K!", b"FLT4", b"4CHN", b"6CHN",
                  b"8CHN", b"CD81", b"OKTA", b"FLT8"}


def _audit_suspect(path):
    """True when old and new parsers could disagree on this file.

    Only MOD-dispatched names (.mod/.mdz/mod.) can differ:
    multichannel magics (wrong bytes under the old parser),
    magics the old set rejected (alt-hash rows via libxmp),
    and no-magic files that are not plausible 15-sample MODs
    (old parser sliced them at MOD offsets, new validation
    falls through to libxmp).  Everything else parses
    identically and can only audit exact.
    """
    name = os.path.basename(path).lower()
    stripped = True
    while stripped:
        stripped = False
        for suffix in (".gz", ".zip", ".bz2", ".xz", ".zst", ".zz"):
            if name.endswith(suffix):
                name = name[:-len(suffix)]
                stripped = True
    if not (name.endswith((".mod", ".mdz"))
            or name.startswith("mod.")):
        # Known non-MOD dispatch settles it without expanding.
        if any(name.endswith(ext) for ext in MODULE_EXTS) or \
                name.startswith(_MODULE_PREFIXES):
            return False
        # Archive-wrapped module: scan dispatched on the inner
        # name, so expand and judge that.
        try:
            data, inner = _read_expanded(path)
        except Exception:  # noqa: BLE001
            return False
        inner = inner.lower()
        if not (inner.endswith((".mod", ".mdz"))
                or inner.startswith("mod.")):
            return False
        magic = data[1080:1084]
        channels = _mod_magic_channels(magic)
        if channels:
            return channels != 4 or magic not in _OLD_MAGICS_31
        return not _looks_like_15_sample_mod(data)
    try:
        with open(path, "rb") as f:
            head = f.read(1088)
    except OSError:
        return True
    magic = head[1080:1084]
    channels = _mod_magic_channels(magic)
    if channels:
        return channels != 4 or magic not in _OLD_MAGICS_31
    if len(head) >= 1084 and _looks_like_15_sample_mod(head):
        return False
    # Compressed or renamed non-MOD: expand to check properly.
    try:
        data, _inner = _read_expanded(path)
    except Exception:  # noqa: BLE001
        return True
    magic = data[1080:1084]
    channels = _mod_magic_channels(magic)
    if channels:
        return channels != 4 or magic not in _OLD_MAGICS_31
    return not _looks_like_15_sample_mod(data)


def audit(db_path, limit=0, examples=10, fast=False):
    """Read-only reparse-and-compare audit.

    Reparses every module with the current parser and compares
    per-slot hashes against occurrences: exact match,
    same-audio-different-hash (other parser representation),
    or wrong audio (e.g. multichannel MODs scanned before the
    pattern-size fix).  Reports module/slot counts and the
    transcripts/labels attached to wrong-audio samples.
    """
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    mods = db.execute(
        "SELECT mod_sha, path FROM mods ORDER BY path").fetchall()
    if limit:
        mods = mods[:limit]
    cats = {"exact": 0, "alt_hash": 0, "wrong": 0,
            "missing": 0, "unparseable": 0}
    mod_cats = {"exact": 0, "alt_hash": 0, "wrong": 0,
                "unparseable": 0}
    wrong_shas = set()
    alt_shas = set()
    wrong_examples = []
    unparseable_examples = []
    for mod_sha, path in progress(
            mods, lambda p: f"[{p.i}/{p.total}] audit "
                            f"{p.percent:.0f}% {p.throughput:.1f}/s "
                            f"ETA {p.eta_mmss}"):
        stored = dict(db.execute(
            "SELECT slot, sample_sha FROM occurrences "
            "WHERE mod_sha=?", (mod_sha,)).fetchall())
        if fast and not _audit_suspect(path):
            cats["exact"] += len(stored)
            mod_cats["exact"] += 1
            continue
        try:
            _name, samples = _parse_module(path)
        except Exception as e:  # noqa: BLE001 - count and move on
            mod_cats["unparseable"] += 1
            cats["unparseable"] += len(stored)
            if len(unparseable_examples) < examples:
                unparseable_examples.append((path, str(e)))
            continue
        mod_wrong = mod_alt = False
        for slot, sha in stored.items():
            if slot >= len(samples) or samples[slot]["length"] == 0:
                cats["missing"] += 1
                mod_wrong = True
                continue
            sample = samples[slot]
            if _sample_hashes(sample)[0] == sha:
                cats["exact"] += 1
            elif _alt_hash(sample) == sha:
                cats["alt_hash"] += 1
                alt_shas.add(sha)
                mod_alt = True
            else:
                cats["wrong"] += 1
                wrong_shas.add(sha)
                mod_wrong = True
                if len(wrong_examples) < examples:
                    wrong_examples.append((path, slot))
        if mod_wrong:
            mod_cats["wrong"] += 1
        elif mod_alt:
            mod_cats["alt_hash"] += 1
        else:
            mod_cats["exact"] += 1
    def attached(shas):
        if not shas:
            return 0, 0
        marks = ",".join("?" * len(shas))
        t = db.execute(
            f"SELECT COUNT(*) FROM transcripts "
            f"WHERE sample_sha IN ({marks})",
            tuple(shas)).fetchone()[0]
        l = db.execute(
            f"SELECT COUNT(DISTINCT sample_sha) FROM labels "
            f"WHERE sample_sha IN ({marks})",
            tuple(shas)).fetchone()[0]
        return t, l
    wrong_t, wrong_l = attached(wrong_shas)
    alt_t, alt_l = attached(alt_shas)
    db.close()
    return {"modules": mod_cats, "slots": cats,
            "wrong_samples": len(wrong_shas),
            "wrong_transcripts": wrong_t,
            "wrong_labelled": wrong_l,
            "alt_hash_samples": len(alt_shas),
            "alt_hash_transcripts": alt_t,
            "alt_hash_labelled": alt_l,
            "wrong_examples": wrong_examples,
            "unparseable_examples": unparseable_examples}


def convert_fingerprints(db_path, vacuum=False):
    """Pack waveform fingerprints; drop spectral fingerprint.

    Batched updates with commits, so interrupting is safe and
    rerunning resumes (packed rows are skipped by length).
    The spectral column is dropped at the end; --vacuum then
    rewrites the file to return freed pages to the OS
    (needs scratch space roughly the new DB size, exclusive
    access).  Readers accept both waveform forms throughout.
    """
    db = connect_db(db_path)
    cols = [r[1] for r in db.execute("PRAGMA table_info(samples)")]
    total = db.execute(
        "SELECT COUNT(*) FROM samples "
        "WHERE LENGTH(waveform_fp) > 512").fetchone()[0]
    done = 0
    while True:
        rows = db.execute(
            "SELECT sha256, waveform_fp FROM samples "
            "WHERE LENGTH(waveform_fp) > 512 LIMIT 10000").fetchall()
        if not rows:
            break
        db.executemany(
            "UPDATE samples SET waveform_fp=? WHERE sha256=?",
            [(pack_waveform_fp(unpack_waveform_fp(wfp)), sha)
             for sha, wfp in rows])
        _commit_with_retry(db)
        # Bound WAL growth to one batch: without this the WAL
        # grows to every touched page (~12GB at 1.56M samples)
        # and stays through drop/vacuum.
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        done += len(rows)
        print(f"packed {done}/{total}", flush=True)
    if "fingerprint" in cols:
        db.execute("ALTER TABLE samples DROP COLUMN fingerprint")
        _commit_with_retry(db)
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        print("dropped spectral fingerprint column")
    if vacuum:
        print("vacuuming (exclusive, may take a while)...")
        db.execute("VACUUM")
        print("vacuum done")
    db.close()
    return {"packed": done, "total": total}


def main_convert(argv):
    ap = argparse.ArgumentParser(
        prog="mod-sample-db.py convert-fingerprints",
        description="Pack waveform fingerprints to int8 and "
                    "drop the unused spectral fingerprint "
                    "column.  Resumable; --vacuum shrinks the "
                    "file afterwards.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--vacuum", action="store_true")
    args = ap.parse_args(argv)
    print(json.dumps(convert_fingerprints(
        args.db, vacuum=args.vacuum), indent=2))
    return 0


SWEEP_FACTORS = (0.35, 0.5, 0.71, 1.0, 1.41, 2.0, 2.8)
STAPLE_TEXTS = {"you", "thank you", "thanks", "oh", "bye",
                "gracias", "we'll be right back"}


def _sweep_features(curve):
    """(consensus_label, peak, second, neighbour_mean).

    curve: [(factor, top_label, speech_max)].  Consensus is
    the modal top label across rates (type identification);
    peak/second are speech-score maxima separated by at
    least two steps (rate nomination, bimodal-aware).
    """
    from collections import Counter
    consensus = Counter(c[1] for c in curve).most_common(1)[0][0]
    order = sorted(range(len(curve)),
                   key=lambda i: -curve[i][2])
    peak_i = order[0]
    second_i = next((i for i in order[1:]
                     if abs(i - peak_i) >= 2), None)
    neigh = [curve[i][2] for i in (peak_i - 1, peak_i, peak_i + 1)
             if 0 <= i < len(curve)]
    return (consensus,
            (curve[peak_i][2], curve[peak_i][0]),
            (curve[second_i][2], curve[second_i][0])
            if second_i is not None else (None, None),
            sum(neigh) / len(neigh))


def classify_sweep(db, limit=0, force=False,
                   factors=SWEEP_FACTORS,
                   min_duration=0.5, max_duration=10.0):
    """PANNs rate sweep over phrase-length samples.

    Absolute factors relative to nominal rate; consensus
    label = type, speech peak = transcription-rate
    nomination.  Scores rank candidates, never gate.
    """
    from collections import OrderedDict
    # Fruitful modules first, samples grouped by first-
    # occurrence module so extraction cache locality holds.
    rows = db.execute(
        "SELECT s.sha256 FROM samples s "
        "LEFT JOIN speech_sweep w ON w.sample_sha=s.sha256 "
        "LEFT JOIN (SELECT sample_sha, MIN(id) AS fid "
        "           FROM occurrences GROUP BY sample_sha) f "
        "ON f.sample_sha=s.sha256 "
        "LEFT JOIN occurrences o ON o.id=f.fid "
        "LEFT JOIN mods m ON m.mod_sha=o.mod_sha "
        "LEFT JOIN (SELECT o2.mod_sha AS ms, COUNT(*) AS score "
        "           FROM occurrences o2 "
        "           JOIN samples s2 ON s2.sha256=o2.sample_sha "
        "           WHERE s2.n_samples BETWEEN 4143 AND 82870 "
        "           GROUP BY o2.mod_sha) sc ON sc.ms=m.mod_sha "
        "WHERE s.n_samples BETWEEN "
        "?*COALESCE(NULLIF(s.rate,0),8287) AND "
        "?*COALESCE(NULLIF(s.rate,0),8287) "
        "AND s.n_samples <= 5000000 "
        + ("" if force else "AND w.sample_sha IS NULL ")
        + "ORDER BY COALESCE(sc.score, 0) DESC, m.path, s.sha256",
        (min_duration, max_duration)
    ).fetchall()
    if limit:
        rows = rows[:limit]
    cache = OrderedDict()
    done = skipped = 0
    hits = {"speech": 0, "strong": 0}
    timing = {"extract": 0.0, "classify": 0.0, "commit": 0.0,
              "queue_wait": 0.0}
    db_path = db.execute("PRAGMA database_list").fetchone()[2]
    prefetch_q = None
    if db_path:
        import queue as _queue
        import threading as _threading
        prefetch_q = _queue.Queue(maxsize=4)

        def _produce():
            pdb = connect_db(db_path)
            pcache = OrderedDict()
            try:
                for (sha,) in rows:
                    try:
                        with open(f"{db_path}.sweep-extracting",
                                  "w") as _f:
                            _f.write(sha)
                    except OSError:
                        pass
                    t = time.time()
                    extracted = _extract_sample_audio(
                        pdb, sha, pcache)
                    timing["extract"] += time.time() - t
                    prefetch_q.put((sha, extracted))
            finally:
                pdb.close()
                prefetch_q.put(None)

        _threading.Thread(target=_produce, daemon=True).start()
    for (sha,) in progress(
            rows, lambda p: f"[{p.i}/{p.total}] sweep "
                            f"speech={hits['speech']} "
                            f"strong={hits['strong']} "
                            f"{p.percent:.0f}% {p.throughput:.1f}/s "
                            f"ETA {p.eta_mmss}"):
        if prefetch_q is not None:
            t = time.time()
            item = prefetch_q.get()
            timing["queue_wait"] += time.time() - t
            if item is None:
                break
            _sha_q, extracted = item
            assert _sha_q == sha
        else:
            t = time.time()
            extracted = _extract_sample_audio(db, sha, cache)
            timing["extract"] += time.time() - t
        if extracted is None:
            skipped += 1
            continue
        audio, rate = extracted
        if not rate or rate <= 0:
            rate = NOMINAL_RATE
        if len(audio) > 5000000:
            skipped += 1
            continue
        if db_path:
            try:
                with open(f"{db_path}.sweep-current", "w") as _f:
                    _f.write(sha)
            except OSError:
                pass
        x = _to_unit_float(audio)
        curve = []
        t = time.time()
        for factor in factors:
            try:
                labels = _classify_panns_float(
                    x, max(1, int(rate * factor)),
                    include_speech=True)
            except ValueError as e:
                print(f"  sweep {sha[:16]} factor {factor}: {e}",
                      file=sys.stderr)
                continue
            if not labels:
                curve = None
                break
            speech = max((score for label, score in labels
                          if label in PANNS_SPEECH_LABELS),
                         default=0.0)
            curve.append((factor, labels[0][0], speech))
        timing["classify"] += time.time() - t
        if not curve:
            skipped += 1
            continue
        consensus, peak, second, neigh = _sweep_features(curve)
        if peak[0] >= 0.3:
            hits["speech"] += 1
        if peak[0] >= 0.5:
            hits["strong"] += 1
        db.execute(
            "INSERT OR REPLACE INTO speech_sweep VALUES "
            "(?,?,?,?,?,?,?,?)",
            (sha, consensus, peak[0], peak[1], second[0],
             second[1], neigh, json.dumps(curve)))
        t = time.time()
        _commit_with_retry(db)
        timing["commit"] += time.time() - t
        done += 1
    print(f"sweep timing: extract={timing['extract']:.1f}s "
          f"classify={timing['classify']:.1f}s "
          f"commit={timing['commit']:.1f}s "
          f"queue_wait={timing['queue_wait']:.1f}s",
          file=sys.stderr)
    return done, skipped


def _normalise_text(text):
    return " ".join(
        "".join(ch for ch in text.lower()
                if ch.isalnum() or ch.isspace()).split())


def rescue_transcribe(db, limit=0, min_peak=0.3,
                      temperature=0):
    """Attested transcription of sweep-nominated candidates.

    Whisper at peak factor x {0.84, 1, 1.19} (plus second
    peak neighbourhood when bimodal-qualifying); text that
    attests at >=2 rates and is not a staple is stored in
    rescue_transcripts with its factor.  Nominal transcripts
    are never overwritten.
    """
    from collections import Counter, OrderedDict
    rows = db.execute(
        "SELECT w.sample_sha, w.peak_factor, w.second_score, "
        "w.second_factor FROM speech_sweep w "
        "LEFT JOIN rescue_transcripts r "
        "ON r.sample_sha=w.sample_sha "
        "WHERE w.peak_score>=? AND r.sample_sha IS NULL "
        "ORDER BY w.peak_score DESC", (min_peak,)).fetchall()
    if limit:
        rows = rows[:limit]
    cache = OrderedDict()
    done = skipped = attested = 0
    hits = {"attested": 0, "last": ""}
    for sha, peak_factor, second_score, second_factor in progress(
            rows, lambda p: f"[{p.i}/{p.total}] rescue "
                            f"attested={hits['attested']} "
                            f"{p.percent:.0f}% {p.throughput:.2f}/s "
                            f"ETA {p.eta_mmss} {hits['last'][:40]!r}"):
        extracted = _extract_sample_audio(db, sha, cache)
        if extracted is None:
            skipped += 1
            continue
        audio, rate = extracted
        if not rate or rate <= 0:
            rate = NOMINAL_RATE
        if len(audio) > 5000000:
            skipped += 1
            continue
        centres = [peak_factor]
        if second_score and second_score >= 0.2 and second_factor:
            centres.append(second_factor)
        texts = []
        refused = False
        for centre in centres:
            for mult in (0.84, 1.0, 1.19):
                factor = centre * mult
                try:
                    result = transcribe_audio(
                        audio, max(1, int(rate * factor)),
                        temperature=temperature)
                except ValueError as e:
                    print(f"  rescue {sha[:16]} factor "
                          f"{factor:.3f}: {e}", file=sys.stderr)
                    refused = True
                    continue
                if result and result["text"].strip():
                    texts.append((factor, result["text"].strip(),
                                  result["model"]))
        counts = Counter(_normalise_text(t) for _f, t, _m in texts)
        best = None
        for factor, text, model in texts:
            norm = _normalise_text(text)
            if (norm and counts[norm] >= 2
                    and norm not in STAPLE_TEXTS):
                if best is None or counts[norm] > best[2]:
                    best = (text, factor, counts[norm], model)
        if best:
            db.execute(
                "INSERT OR REPLACE INTO rescue_transcripts "
                "VALUES (?,?,?,?,?)",
                (sha, best[0], best[1], best[2], best[3]))
            attested += 1
            hits["attested"] += 1
            hits["last"] = f"@{best[1]:.2f}x {best[0]}"
        elif refused:
            # Not fully tested: leave no row, so a later run
            # (or a chunked pass) can still pick it up.
            skipped += 1
            continue
        else:
            db.execute(
                "INSERT OR REPLACE INTO rescue_transcripts "
                "VALUES (?,?,?,?,?)", (sha, "", peak_factor, 0, None))
        _commit_with_retry(db)
        done += 1
    return done, skipped, attested


def main_sweep(argv):
    ap = argparse.ArgumentParser(
        prog="mod-sample-db.py classify-sweep",
        description="PANNs rate sweep: consensus label for "
                    "type, speech peak for transcription-rate "
                    "nomination.  Ranking only, never a gate.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--min-duration", type=float, default=0.5)
    ap.add_argument("--max-duration", type=float, default=10.0)
    args = ap.parse_args(argv)
    db = connect_db(args.db)
    done, skipped = classify_sweep(
        db, limit=args.limit, force=args.force,
        min_duration=args.min_duration,
        max_duration=args.max_duration)
    db.close()
    print(json.dumps({"done": done, "skipped": skipped}, indent=2))
    return 0


def reset_capped_sweep(db, apply=False):
    """Sweep/rescue rows tainted by the old 60s resample squeeze.

    A sweep curve is affected if any factor point was capped:
    duration / factor > 60 for the lowest factor (0.35), i.e.
    duration at the stored rate over 21 seconds.  Rescue rows
    for those samples were nominated by a tainted curve (and
    may themselves have attested on identical squeezed audio),
    so they go too.  Returns (sweep_rows, rescue_rows) counts;
    deletes only with apply=True.  Re-run afterwards with:
      classify-sweep --min-duration 21 --max-duration 100000
      rescue
    """
    dur = ("s.n_samples * 1.0 / "
           "COALESCE(NULLIF(s.rate, 0), 8287)")
    sweep_n = db.execute(
        "SELECT COUNT(*) FROM speech_sweep w "
        "JOIN samples s ON s.sha256 = w.sample_sha "
        f"WHERE {dur} > 21").fetchone()[0]
    rescue_n = db.execute(
        "SELECT COUNT(*) FROM rescue_transcripts r "
        "JOIN samples s ON s.sha256 = r.sample_sha "
        f"WHERE {dur} > 21").fetchone()[0]
    if apply:
        db.execute(
            "DELETE FROM rescue_transcripts WHERE sample_sha IN "
            "(SELECT s.sha256 FROM samples s "
            f"WHERE {dur} > 21)")
        db.execute(
            "DELETE FROM speech_sweep WHERE sample_sha IN "
            "(SELECT s.sha256 FROM samples s "
            f"WHERE {dur} > 21)")
        _commit_with_retry(db)
    return sweep_n, rescue_n


def main_reset_capped(argv):
    ap = argparse.ArgumentParser(
        prog="mod-sample-db.py reset-capped-sweep",
        description="Delete speech_sweep/rescue_transcripts rows "
                    "for samples over 21s at their stored rate, "
                    "whose sweep curve included points squeezed "
                    "by the old 60-second resample cap.  Dry-run "
                    "unless --apply.  Afterwards re-run: "
                    "classify-sweep --min-duration 21 "
                    "--max-duration 100000, then rescue.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)
    db = connect_db(args.db)
    sweep_n, rescue_n = reset_capped_sweep(db, apply=args.apply)
    db.close()
    verb = "deleted" if args.apply else "would delete"
    print(f"{verb} {sweep_n} speech_sweep rows and "
          f"{rescue_n} rescue_transcripts rows "
          f"(samples over 21s at stored rate)")
    if not args.apply:
        print("dry-run: re-run with --apply to delete")
    return 0


def export_texts(db, out_dir, include_libxmp=False):
    """Write three JSONL files keyed by sample sha256.

    rescue-texts.jsonl: attested rescue text with the
    effective sample rate (Hz) at which it attested and its
    attestation count (empty marker rows omitted).  Rates are
    emitted rather than rate factors: factor x stored rate.
    transcripts.jsonl: the original nominal-rate transcript
    with its provenance.  sweep-results.jsonl: consensus
    label, speech peak/second peak, neighbour mean and the
    full per-factor curve.  One JSON object per line, so text
    containing tabs or newlines needs no escaping scheme.
    Returns {filename: row_count}.

    By default only MOD-native samples are exported -- those
    whose sha256 is over the raw signed 8-bit bytes.  They are
    identified by n_bytes < 2 * n_samples: a libxmp/trackmod
    sample is hashed over quantised 16-bit values, so its
    n_bytes is at least twice n_samples (loop trimming only
    shrinks n_samples), while a native sample's n_bytes is
    the raw length, which exceeds n_samples only by whatever
    the loop trimmed.  A native sample trimmed to under half
    its data is indistinguishable and stays excluded, rather
    than risk a non-canonical hash.  include_libxmp=True
    exports everything.
    """
    native = ("" if include_libxmp
              else " AND s.n_bytes < 2 * s.n_samples")
    os.makedirs(out_dir, exist_ok=True)
    specs = [
        ("rescue-texts.jsonl",
         "SELECT r.sample_sha, r.text, "
         "r.factor * COALESCE(NULLIF(s.rate, 0), 8287), "
         "r.attestations, r.model FROM rescue_transcripts r "
         "JOIN samples s ON s.sha256 = r.sample_sha "
         "WHERE r.text <> ''" + native +
         " ORDER BY r.sample_sha",
         ("sha256", "text", "rate", "attestations", "model")),
        ("transcripts.jsonl",
         "SELECT t.sample_sha, t.text, t.model, t.language, "
         "t.confidence, t.no_speech_prob, t.vad, "
         "t.temperature, t.beam_size FROM transcripts t "
         "JOIN samples s ON s.sha256 = t.sample_sha "
         "WHERE 1" + native + " ORDER BY t.sample_sha",
         ("sha256", "text", "model", "language", "confidence",
          "no_speech_prob", "vad", "temperature", "beam_size")),
        ("sweep-results.jsonl",
         "SELECT w.sample_sha, w.consensus_label, "
         "w.peak_score, "
         "w.peak_factor * COALESCE(NULLIF(s.rate, 0), 8287), "
         "w.second_score, "
         "w.second_factor * COALESCE(NULLIF(s.rate, 0), 8287), "
         "w.neighbour_mean, w.curve, "
         "COALESCE(NULLIF(s.rate, 0), 8287) "
         "FROM speech_sweep w "
         "JOIN samples s ON s.sha256 = w.sample_sha "
         "WHERE 1" + native + " ORDER BY w.sample_sha",
         ("sha256", "consensus_label", "peak_score",
          "peak_rate", "second_score", "second_rate",
          "neighbour_mean", "curve", "_stored_rate")),
    ]
    counts = {}
    for filename, sql, fields in specs:
        path = os.path.join(out_dir, filename)
        n = 0
        with open(path, "w", encoding="utf-8") as f:
            for row in db.execute(sql):
                record = dict(zip(fields, row))
                if filename == "sweep-results.jsonl":
                    stored = record.pop("_stored_rate")
                    curve = json.loads(record["curve"])
                    # Agreement strength: a consensus label that
                    # won every rate and one that won two of
                    # seven must not look identical.  The curve
                    # score is the speech score at that rate,
                    # not confidence in the label beside it, so
                    # name it speech_score.
                    record["consensus_count"] = sum(
                        1 for _f, label, _s in curve
                        if label == record["consensus_label"])
                    record["rates_swept"] = len(curve)
                    record["curve"] = [
                        {"rate": factor * stored, "label": label,
                         "speech_score": score}
                        for factor, label, score in curve]
                f.write(json.dumps(record, ensure_ascii=False)
                        + "\n")
                n += 1
        counts[filename] = n
    return counts


def main_export_texts(argv):
    ap = argparse.ArgumentParser(
        prog="mod-sample-db.py export-texts",
        description="Write rescue-texts.jsonl, "
                    "transcripts.jsonl and sweep-results.jsonl "
                    "(one JSON object per line, keyed by "
                    "sha256) into a directory.  MOD-native "
                    "samples only (raw 8-bit sha256) unless "
                    "--include-libxmp is given.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--include-libxmp", action="store_true",
                    help="also export libxmp/trackmod samples, "
                         "whose sha256 is over quantised 16-bit "
                         "values rather than the raw bytes")
    args = ap.parse_args(argv)
    db = connect_db(args.db)
    counts = export_texts(db, args.out_dir,
                          include_libxmp=args.include_libxmp)
    db.close()
    for filename, n in counts.items():
        print(f"{os.path.join(args.out_dir, filename)}: {n} rows")
    return 0


def main_rescue(argv):
    ap = argparse.ArgumentParser(
        prog="mod-sample-db.py rescue",
        description="Attested Whisper transcription of "
                    "sweep-nominated speech candidates.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-peak", type=float, default=0.3)
    ap.add_argument("--temperature", type=float, default=0)
    args = ap.parse_args(argv)
    db = connect_db(args.db)
    done, skipped, attested = rescue_transcribe(
        db, limit=args.limit, min_peak=args.min_peak,
        temperature=args.temperature)
    db.close()
    print(json.dumps({"done": done, "skipped": skipped,
                      "attested": attested}, indent=2))
    return 0


def _module_magic(path):
    """4-byte MOD magic at offset 1080, or '' if checked absent.

    Header-only for plain files; expands only compressed or
    bare-archive names; known non-MOD names return '' unopened.
    """
    name = os.path.basename(path).lower()
    stripped = name
    changed = True
    while changed:
        changed = False
        for suffix in (".gz", ".zip", ".bz2", ".xz", ".zst", ".zz"):
            if stripped.endswith(suffix):
                stripped = stripped[:-len(suffix)]
                changed = True
    if not (stripped.endswith((".mod", ".mdz"))
            or stripped.startswith("mod.")):
        if any(stripped.endswith(ext) for ext in MODULE_EXTS) or \
                stripped.startswith(_MODULE_PREFIXES):
            return ""
    if stripped == name:
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            return None
    else:
        try:
            data, _inner = _read_expanded(path)
        except Exception:  # noqa: BLE001
            return None
    if len(data) >= 1084:
        magic = data[1080:1084]
        if _mod_magic_channels(magic):
            return magic.decode("latin-1")
        # Unknown 4 bytes: store them; prefilter visits
        # anything not in the safe list.
        if stripped.endswith((".mod", ".mdz")) or \
                stripped.startswith("mod."):
            if _looks_like_15_sample_mod(data):
                return "15ST"
            return magic.decode("latin-1")
    return ""


def repair(db, apply=False, limit=0):
    """Repair wrong-audio modules identified by reparse.

    Suspect modules are reparsed and classified as audit
    does; wrong modules only are repaired: occurrences/mods
    rows and orphaned samples (with transcripts, labels,
    groups, sweep, rescue, reversed pairs) deleted, module
    reinserted from the fresh parse.  Shared samples keep
    their rows.  Dry-run unless apply; resumable because
    repaired modules audit exact on rerun.
    """
    # Known 4-channel magic / checked-no-magic rows are exact
    # by construction; only unchecked or suspect-magic rows
    # need visiting.  Old-magic 4-channel set mirrors
    # _OLD_MAGICS_31.
    mods = db.execute(
        "SELECT mod_sha, path FROM mods WHERE "
        "magic IS NULL OR magic NOT IN "
        "('15ST', 'M.K.', 'M!K!', 'FLT4', '4CHN') "
        "ORDER BY path").fetchall()
    # Basename dispatch filter (path LIKE false-matches
    # ftp.modland.com): keep MOD/archive names, drop known
    # non-MOD unopened.
    def _keep(path):
        name = os.path.basename(path).lower()
        changed = True
        while changed:
            changed = False
            for suffix in (".gz", ".zip", ".bz2", ".xz",
                           ".zst", ".zz"):
                if name.endswith(suffix):
                    name = name[:-len(suffix)]
                    changed = True
        if name.endswith((".mod", ".mdz")) or \
                name.startswith("mod."):
            return True
        if any(name.endswith(ext) for ext in MODULE_EXTS) or \
                name.startswith(_MODULE_PREFIXES):
            return False
        return True  # bare archive/unknown: judge inner name
    mods = [(sha, path) for sha, path in mods if _keep(path)]
    if limit:
        mods = mods[:limit]
    stats = {"wrong_modules": 0, "repaired": 0,
             "orphan_samples": 0, "alt_hash_modules": 0,
             "unparseable": 0}
    _magic_pending = 0
    for mod_sha, path in progress(
            mods, lambda p: f"[{p.i}/{p.total}] repair "
                            f"{p.percent:.0f}% {p.throughput:.1f}/s "
                            f"ETA {p.eta_mmss} {p.value[1]}"):
        if apply:
            db.execute(
                "UPDATE mods SET magic=? WHERE mod_sha=? "
                "AND (magic IS NULL OR magic='')",
                (_module_magic(path), mod_sha))
            _magic_pending += 1
            if _magic_pending >= 1000:
                _commit_with_retry(db)
                _magic_pending = 0
        if not _audit_suspect(path):
            continue
        stored = dict(db.execute(
            "SELECT slot, sample_sha FROM occurrences "
            "WHERE mod_sha=?", (mod_sha,)).fetchall())
        try:
            song_name, samples = _parse_module(path)
        except Exception:  # noqa: BLE001
            stats["unparseable"] += 1
            continue
        wrong = alt = False
        wrong_shas = set()
        for slot, sha in stored.items():
            if slot >= len(samples) or samples[slot]["length"] == 0:
                wrong = True
                wrong_shas.add(sha)
            elif _sample_hashes(samples[slot])[0] == sha:
                pass
            elif _alt_hash(samples[slot]) == sha:
                alt = True
            else:
                wrong = True
                wrong_shas.add(sha)
        if alt and not wrong:
            stats["alt_hash_modules"] += 1
            continue
        if not wrong:
            continue
        stats["wrong_modules"] += 1
        if not apply:
            continue
        old_shas = wrong_shas
        db.execute("DELETE FROM occurrences WHERE mod_sha=?",
                   (mod_sha,))
        db.execute("DELETE FROM mods WHERE mod_sha=?", (mod_sha,))
        db.execute("DELETE FROM period_modules WHERE mod_sha=?",
                   (mod_sha,))
        for sha in old_shas:
            if db.execute(
                    "SELECT 1 FROM occurrences WHERE sample_sha=?",
                    (sha,)).fetchone():
                continue
            stats["orphan_samples"] += 1
            wav = db.execute(
                "SELECT wav_path FROM samples WHERE sha256=?",
                (sha,)).fetchone()
            if wav and wav[0] and os.path.exists(wav[0]):
                os.remove(wav[0])
            for table, col in (
                    ("transcripts", "sample_sha"),
                    ("labels", "sample_sha"),
                    ("groups", "sample_sha"),
                    ("speech_sweep", "sample_sha"),
                    ("rescue_transcripts", "sample_sha"),
                    ("sample_periods", "sample_sha")):
                db.execute(
                    f"DELETE FROM {table} WHERE {col}=?", (sha,))
            db.execute(
                "DELETE FROM reversed_pairs "
                "WHERE sha_a=? OR sha_b=?", (sha, sha))
            db.execute("DELETE FROM samples WHERE sha256=?",
                       (sha,))
        try:
            _data, _inner = _read_expanded(path)
            _magic = (_data[1080:1084].decode("latin-1")
                      if len(_data) >= 1084
                      and _mod_magic_channels(_data[1080:1084])
                      else None)
        except Exception:  # noqa: BLE001
            _magic = None
        db.execute(
            "INSERT INTO mods VALUES (?,?,?,strftime('%s','now'),?)",
            (mod_sha, path, song_name, _magic))
        for slot, sample in enumerate(samples):
            if sample["length"] == 0 or len(sample["data"]) == 0:
                continue
            sha, reversed_sha = _sample_hashes(sample)
            if not db.execute(
                    "SELECT 1 FROM samples WHERE sha256=?",
                    (sha,)).fetchone():
                audio = unlooped(sample["data"],
                                 sample["loop_start"],
                                 sample["loop_len"])
                rate = int(sample.get("rate") or NOMINAL_RATE)
                raw = (sample.get("hash_bytes")
                       or sample["data"].astype(np.int8).tobytes())
                db.execute(
                    "INSERT INTO samples (sha256, waveform_fp, "
                    "n_bytes, n_samples, loop_start, loop_len, "
                    "wav_path, rate, reversed_sha256) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (sha, pack_waveform_fp(
                        waveform_fingerprint(audio, src_rate=rate)),
                     len(raw), len(audio), sample["loop_start"],
                     sample["loop_len"], None, rate, reversed_sha))
            db.execute(
                "INSERT OR IGNORE INTO occurrences "
                "VALUES (NULL,?,?,?,?,?)",
                (sha, mod_sha, slot, sample["name"],
                 sample["volume"]))
        stats["repaired"] += 1
        if stats["repaired"] % 50 == 0:
            _commit_with_retry(db)
            _magic_pending = 0
    if apply:
        _commit_with_retry(db)
    return stats


def main_repair(argv):
    ap = argparse.ArgumentParser(
        prog="mod-sample-db.py repair",
        description="Repair wrong-audio modules (dry-run "
                    "unless --apply).")
    ap.add_argument("--db", required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    db = connect_db(args.db)
    print(json.dumps(repair(db, apply=args.apply,
                            limit=args.limit), indent=2))
    db.close()
    return 0


def main_audit(argv):
    ap = argparse.ArgumentParser(
        prog="mod-sample-db.py audit",
        description="Read-only reparse-and-compare audit: "
                    "reparse every module with the current "
                    "parser and compare per-slot sample hashes "
                    "against the DB (exact / same audio other "
                    "hash / wrong audio).")
    ap.add_argument("--db", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--examples", type=int, default=10)
    ap.add_argument("--fast", action="store_true",
                    help="header prefilter: only fully reparse "
                         "modules where old and new parsers "
                         "could disagree (multichannel/rejected "
                         "magics, renamed non-MODs); the rest "
                         "count exact without reparsing")
    args = ap.parse_args(argv)
    print(json.dumps(audit(args.db, limit=args.limit,
                           examples=args.examples,
                           fast=args.fast), indent=2))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "search":
        return main_search(argv[1:])
    if argv and argv[0] == "regroup":
        return main_regroup(argv[1:])
    if argv and argv[0] == "names":
        return main_names(argv[1:])
    if argv and argv[0] == "reversed":
        return main_reversed(argv[1:])
    if argv and argv[0] == "periods":
        return main_periods(argv[1:])
    if argv and argv[0] == "audit":
        return main_audit(argv[1:])
    if argv and argv[0] == "convert-fingerprints":
        return main_convert(argv[1:])
    if argv and argv[0] == "classify-sweep":
        return main_sweep(argv[1:])
    if argv and argv[0] == "rescue":
        return main_rescue(argv[1:])
    if argv and argv[0] == "reset-capped-sweep":
        return main_reset_capped(argv[1:])
    if argv and argv[0] == "export-texts":
        return main_export_texts(argv[1:])
    if argv and argv[0] == "repair":
        return main_repair(argv[1:])
    if argv and argv[0] == "backfill":
        return main_backfill(argv[1:])
    if argv and argv[0] == "rate-sweep":
        return main_rate_sweep(argv[1:])
    if argv and argv[0] in ("transcribe", "classify", "both"):
        return main_ai(argv[1:], argv[0])
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", help="directory tree of tracker modules "
                                 "(.mod/.xm/.s3m/.it)")
    ap.add_argument("--db", required=True, help="SQLite database path")
    ap.add_argument("--out", required=False, default=None,
                    help="directory for extracted WAVs (not needed with --no-wav)")
    ap.add_argument("--no-wav", action="store_true",
                    help="do not write samples/ WAVs: DB, fingerprints and "
                         "metadata only; audio is re-extracted in memory "
                         "only if --transcribe/--classify need it")
    ap.add_argument("--transcribe", action="store_true")
    ap.add_argument("--classify", action="store_true")
    ap.add_argument("--beam-size", type=int, default=5,
                    help="Whisper decoder beam width for --transcribe "
                         "(1 = greedy, much faster, slightly less "
                         "accurate)")
    ap.add_argument("--vad", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="run Silero VAD for --transcribe; --no-vad "
                         "(the default) is one call over the whole "
                         "clip.  VAD trims non-speech but also "
                         "strips slow/low speech, so it is off by "
                         "default")
    ap.add_argument("--temperature", type=float, default=None,
                    help="sampling temperature for --transcribe: omit "
                         "for faster-whisper's fallback ladder (retry "
                         "hotter when decoding fails quality checks); "
                         "0 = single greedy pass, no fallback retries "
                         "(faster and deterministic, especially with "
                         "VAD off)")
    ap.add_argument("--classify-model", default="panns",
                    choices=["panns", "clap"],
                    help="classify backend: PANNs CNN14 at 16 kHz "
                         "(default) or LAION CLAP zero-shot")
    ap.add_argument("--near-threshold", type=float, default=0.92)
    ap.add_argument("--walk-workers", type=int, default=8,
                    help="parallel directory-listing threads for the "
                         "Finding MODs walk (default 8; 1 = sequential)")
    ap.add_argument("--walk-cache",
                    help="file to save the module list found by the walk "
                         "to, and load it from on the next run instead of "
                         "re-walking (a snapshot: modules added later are "
                         "not in it; use --refresh-walk to re-walk)")
    ap.add_argument("--refresh-walk", action="store_true",
                    help="ignore --walk-cache and re-walk, overwriting it")
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most N modules (0 = all): a bounded "
                         "run for timing tests — the walk cache still "
                         "records the full list")
    ap.add_argument("--retry-failed", action="store_true",
                    help="re-attempt modules recorded in failed_modules "
                         "(unparseable on an earlier scan; skipped by "
                         "default).  Use after a parser upgrade: rows "
                         "that now parse are indexed and their failure "
                         "record deleted")
    ap.add_argument("--no-group", action="store_true",
                    help="skip the near-duplicate grouping at the end: "
                         "grouping covers the whole DB, not just this "
                         "run's modules, so a bounded timing run (--limit) "
                         "would otherwise pay the full grouping cost")
    args = ap.parse_args(argv)
    _validate_temperature(ap, args.temperature)
    if args.out is None and not args.no_wav:
        ap.error("--out is required unless --no-wav is given")
    stats, groups = scan(args.root, args.db, args.out,
                         do_transcribe=args.transcribe,
                         do_classify=args.classify,
                         classify_backend=args.classify_model,
                         beam_size=args.beam_size,
                         vad_filter=args.vad,
                         temperature=args.temperature,
                         near_threshold=args.near_threshold,
                         write_audio=not args.no_wav,
                         walk_workers=args.walk_workers,
                         walk_cache=args.walk_cache,
                         refresh_walk=args.refresh_walk,
                         limit=args.limit,
                         no_group=args.no_group,
                         retry_failed=args.retry_failed)
    print(json.dumps(stats, indent=2))
    for gid, members in groups:
        if len(members) > 1:
            print(f"near-dup {gid}: {len(members)} samples")
            for m in members:
                print(f"    {m[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
