#!/usr/bin/env python3
"""Tests for MOD pattern-period aggregation."""
import importlib.util
import json
import os
import hashlib
import sqlite3
import struct
import sys
import tempfile

spec = importlib.util.spec_from_file_location(
    "msdb", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "mod-sample-db.py"))
msdb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msdb)

passed = failed = 0

def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
        print(f"ok   {name}")
    else:
        failed += 1
        print(f"FAIL {name}")

def make_mod(cells, order=(0,), sample_len=16):
    """Minimal 31-sample 4-channel MOD. cells: {(pat,row,ch):
    (sample_no, period)}; sample 1 has data, others empty."""
    raw = bytearray(1084)
    raw[0:8] = b"testmod\x00"
    # sample 1 header at 20: name, length(words), finetune, vol,
    # loop start, loop len
    raw[20:26] = b"voice\x00"
    struct.pack_into(">HBBHH", raw, 20 + 22,
                     sample_len // 2, 0, 64, 0, 1)
    raw[950] = len(order)
    for i, pat in enumerate(order):
        raw[952 + i] = pat
    raw[1080:1084] = b"M.K."
    n_pat = max(order) + 1
    patterns = bytearray(n_pat * 1024)
    for (pat, row, ch), cell in cells.items():
        sample_no, period = cell[0], cell[1]
        effect, param = (cell[2], cell[3]) if len(cell) > 2 else (0, 0)
        off = pat * 1024 + (row * 4 + ch) * 4
        patterns[off] = (sample_no & 0xF0) | (period >> 8)
        patterns[off + 1] = period & 0xFF
        patterns[off + 2] = ((sample_no & 0x0F) << 4) | effect
        patterns[off + 3] = param
    return bytes(raw) + bytes(patterns) + bytes(range(sample_len))

# basic: sample 1 at period 678 twice, 428 once
counts = msdb.mod_pattern_periods(make_mod({
    (0, 0, 0): (1, 678), (0, 1, 0): (1, 678), (0, 2, 0): (1, 428)}))
check("basic counts slot 0", counts == {0: {678: 2, 428: 1}})

# sample 0 reuses channel's last sample
counts = msdb.mod_pattern_periods(make_mod({
    (0, 0, 0): (1, 678), (0, 1, 0): (0, 538)}))
check("sample-0 reuse", counts == {0: {678: 1, 538: 1}})

# repeated pattern in order counts repeatedly
counts = msdb.mod_pattern_periods(make_mod(
    {(0, 0, 0): (1, 678)}, order=(0, 0, 0)))
check("order repeats weight plays", counts == {0: {678: 3}})

# period 0 (instrument change) is not a play
counts = msdb.mod_pattern_periods(make_mod({
    (0, 0, 0): (1, 0), (0, 1, 0): (0, 678)}))
check("period-0 not counted, sample remembered",
      counts == {0: {678: 1}})

# high sample numbers (17+: high nibble in byte 0)
counts = msdb.mod_pattern_periods(make_mod({(0, 0, 0): (26, 190)}))
check("sample 26 -> slot 25", counts == {25: {190: 1}})

# D00 break at row 0 truncates the rest of the pattern
counts = msdb.mod_pattern_periods(make_mod({
    (0, 0, 0): (1, 678, 0x0D, 0x00), (0, 1, 0): (1, 428)},
    order=(0, 0)))
check("D00 truncates pattern rows", counts == {0: {678: 2}})

# D16 break resumes next position at row 16 (BCD parameter)
counts = msdb.mod_pattern_periods(make_mod({
    (0, 0, 0): (1, 678, 0x0D, 0x16),
    (1, 15, 0): (1, 428), (1, 16, 0): (1, 538)},
    order=(0, 1)))
check("D16 BCD row", counts == {0: {678: 1, 538: 1}})

# Bxx jump skips positions; loop back terminates
counts = msdb.mod_pattern_periods(make_mod({
    (0, 0, 0): (1, 678, 0x0B, 0x02),
    (1, 0, 0): (1, 428),
    (2, 0, 0): (1, 538, 0x0B, 0x00)},
    order=(0, 1, 2)))
check("B jump skips, loop terminates",
      counts == {0: {678: 1, 538: 1}})

# end-to-end: scan + periods + idempotent re-run
with tempfile.TemporaryDirectory() as td:
    mod_path = os.path.join(td, "song.mod")
    with open(mod_path, "wb") as f:
        f.write(make_mod({(0, 0, 0): (1, 678), (0, 1, 0): (1, 678),
                          (0, 2, 0): (1, 428)}))
    db_path = os.path.join(td, "mods.db")
    msdb.scan(td, db_path, os.path.join(td, "wav"),
              write_audio=False)
    db = msdb.connect_db(db_path)
    done, skipped, non_mod = msdb._periods(db)
    rows = db.execute(
        "SELECT period, plays FROM sample_periods "
        "ORDER BY period").fetchall()
    check("e2e periods aggregated", rows == [(428, 1), (678, 2)])
    done2, _, _ = msdb._periods(db)
    rows2 = db.execute(
        "SELECT period, plays FROM sample_periods "
        "ORDER BY period").fetchall()
    check("re-run idempotent, no double count",
          done2 == 0 and rows2 == rows)
    db.close()

# implausible song lengths clamp / yield no plays, not errors
raw = bytearray(make_mod({(0, 0, 0): (1, 678)}))
raw[950] = 254
check("song_len 254 clamps to order table",
      msdb.mod_pattern_periods(bytes(raw)) == {0: {678: 128}})
raw[950] = 0
check("song_len 0 yields no plays",
      msdb.mod_pattern_periods(bytes(raw)) == {})

# renamed non-MOD rejected, not walked at 15-sample offsets
xm = bytearray(b"Extended Module: fake" + bytes(2000))
try:
    msdb.mod_pattern_periods(bytes(xm))
    check("renamed XM rejected", False)
except ValueError:
    check("renamed XM rejected", True)

# genuine 15-sample MOD accepted
raw15 = bytearray(600 + 1024 + 16)
raw15[0:4] = b"test"
struct.pack_into(">HBBHH", raw15, 20 + 22, 8, 0, 64, 0, 1)
raw15[470] = 1
raw15[472] = 0
# pattern cell row0 ch0: sample 1 period 678
raw15[600] = (678 >> 8)
raw15[601] = 678 & 0xFF
raw15[602] = 0x10
check("15-sample MOD accepted",
      msdb.mod_pattern_periods(bytes(raw15)) == {0: {678: 1}})

# magic families: sample bytes and period counts
def make_magic_mod(magic, channels, header_end=1084):
    pat_size = 64 * channels * 4
    raw = bytearray(header_end + pat_size + 16)
    raw[0:4] = b"test"
    struct.pack_into(">HBBHH", raw, 20 + 22, 8, 0, 64, 0, 1)
    raw[950] = 1
    raw[1080:1084] = magic
    # cell row0 ch0 sample1 period678; FLT8/EXO8 second half
    # channel 4 also plays sample1 period428
    def put(off, period):
        raw[off] = period >> 8
        raw[off + 1] = period & 0xFF
        raw[off + 2] = 0x10
    put(header_end, 678)
    if magic in (b"FLT8", b"EXO8"):
        put(header_end + 1024, 428)
    raw[header_end + pat_size:header_end + pat_size + 16] = \
        bytes(range(16))
    return bytes(raw)

for magic, ch in [(b"M.K.", 4), (b"6CHN", 6), (b"8CHN", 8),
                  (b"16CH", 16), (b"12CN", 12), (b"TDZ3", 3),
                  (b"N.T.", 4), (b"M&K!", 4), (b"EXO4", 4),
                  (b"CD61", 6), (b"OCTA", 8)]:
    data = make_magic_mod(magic, ch)
    _name, samples = msdb.parse_mod_bytes(data)
    check(f"{magic} sample bytes",
          list(samples[0]["data"].astype(int)) == list(range(16)))
    check(f"{magic} periods",
          msdb.mod_pattern_periods(data) == {0: {678: 1}})
for magic in (b"FLT8", b"EXO8"):
    data = make_magic_mod(magic, 8)
    check(f"{magic} two-halves periods",
          msdb.mod_pattern_periods(data) == {0: {678: 1, 428: 1}})
data = make_magic_mod(b"FA08", 8, header_end=1088)
_name, samples = msdb.parse_mod_bytes(data)
check("FA08 sample bytes at 1088 header",
      list(samples[0]["data"].astype(int)) == list(range(16)))
check("FA08 periods", msdb.mod_pattern_periods(data) == {0: {678: 1}})

# audit: exact / alt-hash / wrong classification
with tempfile.TemporaryDirectory() as td:
    mod_path = os.path.join(td, "song.mod")
    with open(mod_path, "wb") as f:
        f.write(make_mod({(0, 0, 0): (1, 678)}))
    db_path = os.path.join(td, "mods.db")
    msdb.scan(td, db_path, None, write_audio=False, no_group=True)
    result = msdb.audit(db_path)
    check("audit exact", result["slots"]["exact"] == 1
          and result["slots"]["wrong"] == 0)
    # tamper: stored sha becomes alt-hash, then wrong
    _name, samples = msdb.parse_mod(mod_path)
    alt = msdb._alt_hash(samples[0])
    db = sqlite3.connect(db_path)
    db.execute("UPDATE occurrences SET sample_sha=?", (alt,))
    db.commit(); db.close()
    result = msdb.audit(db_path)
    check("audit alt-hash", result["slots"]["alt_hash"] == 1)
    db = sqlite3.connect(db_path)
    db.execute("UPDATE occurrences SET sample_sha=?",
               (hashlib.sha256(b"garbage").hexdigest(),))
    db.commit(); db.close()
    result = msdb.audit(db_path)
    check("audit wrong", result["slots"]["wrong"] == 1
          and result["wrong_samples"] == 1)

# fingerprint packing + conversion of a legacy DB
with tempfile.TemporaryDirectory() as td:
    mod_path = os.path.join(td, "song.mod")
    with open(mod_path, "wb") as f:
        f.write(make_mod({(0, 0, 0): (1, 678)}))
    db_path = os.path.join(td, "mods.db")
    msdb.scan(td, db_path, None, write_audio=False, no_group=True)
    db = sqlite3.connect(db_path)
    blob = db.execute("SELECT waveform_fp FROM samples").fetchone()[0]
    check("scan writes packed 512B waveform fp", len(blob) == 512)
    cols = [r[1] for r in db.execute("PRAGMA table_info(samples)")]
    check("new DB has no spectral fingerprint column",
          "fingerprint" not in cols)
    # simulate legacy DB: float32 waveform + spectral column
    vec = msdb.unpack_waveform_fp(blob)
    db.execute("ALTER TABLE samples ADD COLUMN fingerprint BLOB")
    db.execute("UPDATE samples SET waveform_fp=?, fingerprint=?",
               (vec.tobytes(), b"x" * 4096))
    db.commit(); db.close()
    result = msdb.convert_fingerprints(db_path)
    db = sqlite3.connect(db_path)
    blob2 = db.execute("SELECT waveform_fp FROM samples").fetchone()[0]
    cols = [r[1] for r in db.execute("PRAGMA table_info(samples)")]
    db.close()
    check("conversion packs and drops spectral",
          result["packed"] == 1 and len(blob2) == 512
          and "fingerprint" not in cols)
    check("packed cosine preserved",
          float(msdb.unpack_waveform_fp(blob2) @ vec) > 0.999)

# sweep features + rescue attestation (stubbed models)
curve = [(0.35, "Music", 0.05), (0.5, "Speech", 0.4),
         (0.71, "Speech", 0.8), (1.0, "Speech", 0.6),
         (1.41, "Music", 0.1), (2.0, "Speech", 0.5),
         (2.8, "Music", 0.05)]
consensus, peak, second, neigh = msdb._sweep_features(curve)
check("sweep consensus/peak/second",
      consensus == "Speech" and peak == (0.8, 0.71)
      and second == (0.5, 2.0))

with tempfile.TemporaryDirectory() as td:
    mod_path = os.path.join(td, "song.mod")
    with open(mod_path, "wb") as f:
        f.write(make_mod({(0, 0, 0): (1, 678)}))
    db_path = os.path.join(td, "mods.db")
    msdb.scan(td, db_path, None, write_audio=False, no_group=True)
    db = msdb.connect_db(db_path)
    sha = db.execute("SELECT sha256 FROM samples").fetchone()[0]
    db.execute("UPDATE samples SET n_samples=20000")
    db.commit()
    orig_classify = msdb._classify_panns_float
    msdb._classify_panns_float = lambda audio, rate, include_speech=False: [
        ("Speech", 0.8), ("Male speech, man speaking", 0.7)]
    try:
        done, skipped = msdb.classify_sweep(db)
    finally:
        msdb._classify_panns_float = orig_classify
    row = db.execute(
        "SELECT consensus_label, peak_score FROM speech_sweep"
    ).fetchone()
    check("classify-sweep stores consensus/peak",
          done == 1 and row == ("Speech", 0.8))
    orig_transcribe = msdb.transcribe_audio
    msdb.transcribe_audio = lambda audio, rate, temperature=0: {
        "text": "It began in Africa.", "model": "stub"}
    try:
        done, skipped, attested = msdb.rescue_transcribe(db)
    finally:
        msdb.transcribe_audio = orig_transcribe
    row = db.execute(
        "SELECT text, attestations FROM rescue_transcripts"
    ).fetchone()
    check("rescue attests repeated text",
          attested == 1 and row[0] == "It began in Africa."
          and row[1] >= 2)
    db.close()

# resample limit: five minutes, refuse rather than squeeze
audio40 = msdb.np.zeros(40 * 8287, dtype=msdb.np.float32)
out = msdb._resample(audio40, int(8287 * 0.35), 16000)
check("40s at 0.35x resamples unsqueezed",
      abs(len(out) - 40 / 0.35 * 16000) < 16000)
try:
    msdb._resample(msdb.np.zeros(400 * 8287, dtype=msdb.np.float32),
                   8287, 16000)
    refused = False
except ValueError:
    refused = True
check("over five minutes refused", refused)
check("fingerprint survives huge sample",
      len(msdb.waveform_fingerprint(
          msdb.np.random.default_rng(1).normal(size=400 * 8287),
          src_rate=8287)) == 512)

# reset-capped-sweep: only over-21s sweep/rescue rows go
with tempfile.TemporaryDirectory() as td:
    db = msdb.connect_db(os.path.join(td, "mods.db"))
    for sha, n in (("a" * 64, 20 * 8287), ("b" * 64, 40 * 8287)):
        db.execute(
            "INSERT INTO samples (sha256, waveform_fp, n_bytes, "
            "n_samples, loop_start, loop_len, wav_path, rate, "
            "reversed_sha256) VALUES (?,?,?,?,?,?,?,?,?)",
            (sha, bytes(512), n, n, 0, 0, None, 8287, None))
        db.execute("INSERT INTO speech_sweep VALUES "
                   "(?,?,?,?,?,?,?,?)",
                   (sha, "Speech", 0.8, 0.35, 0.0, None, 0.0, "[]"))
        db.execute("INSERT INTO rescue_transcripts VALUES "
                   "(?,?,?,?,?)", (sha, "words", 0.35, 3, "stub"))
    db.commit()
    counts = msdb.reset_capped_sweep(db)
    left = db.execute("SELECT COUNT(*) FROM speech_sweep").fetchone()[0]
    check("reset dry-run counts, deletes nothing",
          counts == (1, 1) and left == 2)
    counts = msdb.reset_capped_sweep(db, apply=True)
    left = (db.execute("SELECT COUNT(*) FROM speech_sweep").fetchone()[0],
            db.execute("SELECT COUNT(*) FROM rescue_transcripts")
            .fetchone()[0])
    check("reset apply deletes only capped rows",
          counts == (1, 1) and left == (1, 1))
    db.close()

# export-texts: three JSONL files keyed by sha256
with tempfile.TemporaryDirectory() as td:
    db = msdb.connect_db(os.path.join(td, "mods.db"))
    sha = "c" * 64
    for sample_sha, n_bytes in ((sha, 1000), ("d" * 64, 2000),
                                ("e" * 64, 1000)):
        db.execute(
            "INSERT INTO samples (sha256, waveform_fp, n_bytes, "
            "n_samples, loop_start, loop_len, wav_path, rate, "
            "reversed_sha256) VALUES (?,?,?,?,?,?,?,?,?)",
            (sample_sha, bytes(512), n_bytes, 1000, 0, 0, None,
             8287, None))
    db.execute("UPDATE samples SET n_samples=600 "
               "WHERE sha256=?", ("e" * 64,))
    db.execute("INSERT INTO rescue_transcripts VALUES (?,?,?,?,?)",
               ("e" * 64, "trimmed native words", 1.0, 3, "stub"))
    db.execute("INSERT INTO rescue_transcripts VALUES (?,?,?,?,?)",
               (sha, "alive in here", 2.352, 4, "stub"))
    db.execute("INSERT INTO rescue_transcripts VALUES (?,?,?,?,?)",
               ("d" * 64, "", 1.0, 0, None))
    db.execute("INSERT INTO transcripts VALUES "
               "(?,?,?,?,?,?,?,?,?)",
               (sha, "stub", "en", "original words", 0.9, 0.0,
                0, 0.0, 5))
    db.execute("INSERT INTO transcripts VALUES "
               "(?,?,?,?,?,?,?,?,?)",
               ("d" * 64, "stub", "en", "libxmp words", 0.9, 0.0,
                0, 0.0, 5))
    db.execute("INSERT INTO speech_sweep VALUES (?,?,?,?,?,?,?,?)",
               (sha, "Speech", 0.8, 0.71, 0.5, 2.0, 0.6,
                json.dumps([[0.71, "Speech", 0.8]])))
    db.commit()
    counts = msdb.export_texts(db, td)
    db.close()
    rescue = [json.loads(line) for line in
              open(os.path.join(td, "rescue-texts.jsonl"))]
    transcripts = [json.loads(line) for line in
                   open(os.path.join(td, "transcripts.jsonl"))]
    sweep = [json.loads(line) for line in
             open(os.path.join(td, "sweep-results.jsonl"))]
    check("export-texts writes three keyed files",
          counts == {"rescue-texts.jsonl": 2,
                     "transcripts.jsonl": 1,
                     "sweep-results.jsonl": 1}
          and {r["sha256"] for r in rescue} == {sha, "e" * 64}
          and {r["text"] for r in rescue}
              == {"alive in here", "trimmed native words"}
          and transcripts[0]["text"] == "original words"
          and sweep[0]["consensus_label"] == "Speech"
          and abs(sweep[0]["peak_rate"] - 0.71 * 8287) < 1
          and sweep[0]["consensus_count"] == 1
          and sweep[0]["rates_swept"] == 1
          and len(sweep[0]["curve"]) == 1
          and abs(sweep[0]["curve"][0]["rate"] - 0.71 * 8287) < 1
          and sweep[0]["curve"][0]["label"] == "Speech"
          and sweep[0]["curve"][0]["speech_score"] == 0.8
          and all(abs(r["rate"] - f * 8287) < 1
                  for r, f in zip(
                      sorted(rescue, key=lambda r: r["text"]),
                      (2.352, 1.0))))

print(f"{passed}/{passed + failed} checks passed")
sys.exit(1 if failed else 0)
