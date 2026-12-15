#!/usr/bin/env python3
"""Decision tests that need the GPU machine and the real DB.

Companion to TRANSCRIPTION-TESTS.md.  Runs tests 1, 2, 4, 5, 6:

  1  turbo rate-sweep confirmation (beganafrica)
  2  temperature A/B (ladder vs 0, VAD off, DB copies)
  4  rescue-trigger calibration (read-only queries)
  5  grid coverage (pattern-period intended factors, MOD only)
  6  beam width A/B (1 vs 5, DB copy)

Tests 3, 7, 8 run in the sandbox (Whisper small); see
TRANSCRIPTION-TESTS.md.

Safety: the real DB is only read.  A/B arms run on .backup
copies, deleted afterwards unless --keep-copies.  Nothing is
written to the real DB; migration must already have happened
(open the DB once with current mod-sample-db.py first).

    python3 decision_tests_gpu.py --db mods.db
    python3 decision_tests_gpu.py --db mods.db --tests 1,4 --limit 1000

Writes a markdown report (default decision-tests-report.md)
with metrics and the criterion for each test; fill in the
decision log in TRANSCRIPTION-TESTS.md from it.
"""
import argparse
import importlib.util
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "msdb", os.path.join(HERE, "mod-sample-db.py"))
msdb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msdb)

REPORT = []


def out(line=""):
    print(line, flush=True)
    REPORT.append(line)


def section(title):
    out()
    out(f"## {title}")
    out()


# ------------------------------------------------------------ test 1

def test1(db, args):
    section("Test 1 — turbo rate-sweep confirmation (beganafrica)")
    row = db.execute(
        "SELECT sha256 FROM samples WHERE sha256 LIKE ?",
        (args.sha + "%",)).fetchone()
    if not row:
        out(f"Sample {args.sha} not found in DB; skipping.")
        return
    sha = row[0]
    got = msdb._extract_sample_audio(db, sha)
    if got is None:
        out("Could not extract audio for the sample; skipping.")
        return
    audio, rate = got
    out(f"sample {sha[:16]} stored rate {rate} Hz")
    out()
    out("| factor | nsp | text |")
    out("|--------|-----|------|")
    for factor in (1.25, 1.0, 0.9, 0.8, 0.63, 0.5, 0.4, 0.33):
        r = msdb.transcribe_audio(audio, rate * factor,
                                  beam_size=5, vad_filter=False,
                                  temperature=0)
        if r is None:
            out("faster-whisper unavailable; aborting test 1.")
            return
        out(f"| {factor} | {r['no_speech_prob']:.3f} | {r['text']} |")
    out()
    out("Criterion: exact text over a contiguous range containing "
        "0.63, nsp minimum inside it, nsp separated from garbled "
        "factors. Small-model reference: exact 0.4–0.8, best nsp "
        "0.030 at 0.63, garbled nsp 0.26–0.58.")


# ------------------------------------------------------------ tests 2 + 6

def backup(db_path, copy_path):
    src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    dst = sqlite3.connect(copy_path)
    src.backup(dst)
    dst.close()
    src.close()


def run_arm(copy_path, extra_args, limit):
    cmd = [sys.executable, os.path.join(HERE, "mod-sample-db.py"),
           "transcribe", "--db", copy_path, "--limit", str(limit),
           *extra_args]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    if proc.returncode != 0:
        out(f"arm failed ({' '.join(extra_args) or 'defaults'}): "
            f"{proc.stderr.strip()[-500:]}")
        return None
    return wall


def compare_arms(path_a, path_b, where_a, where_b, label_a, label_b):
    db = sqlite3.connect(f"file:{path_a}?mode=ro", uri=True)
    db.execute("ATTACH ? AS b", (path_b,))
    row = db.execute(f"""
        SELECT COUNT(*),
               SUM(a.text <> b.text),
               SUM(a.text = '' AND b.text <> ''),
               SUM(b.text = '' AND a.text <> ''),
               SUM(a.text <> '' AND b.text <> '' AND a.text <> b.text
                   AND a.no_speech_prob < 0.2 AND b.no_speech_prob < 0.2)
        FROM transcripts a JOIN b.transcripts b
          ON b.sample_sha = a.sample_sha
        WHERE {where_a} AND {where_b}""").fetchone()
    db.close()
    compared, differs, a_empty, b_empty, low_nsp_diff = row
    out(f"compared {compared} samples: text differs {differs}, "
        f"{label_a}-empty only {a_empty}, {label_b}-empty only "
        f"{b_empty}, low-nsp disagreements {low_nsp_diff}")


def test2_6(args):
    section("Tests 2 + 6 — temperature and beam A/B (DB copies)")
    db_size = os.path.getsize(args.db)
    free = shutil.disk_usage(os.path.dirname(
        os.path.abspath(args.db))).free
    out(f"DB {db_size / 1e9:.2f} GB, free {free / 1e9:.2f} GB; "
        f"three copies need {3 * db_size / 1e9:.2f} GB")
    if free < 3.2 * db_size:
        out("Not enough free disk for three copies; skipping. "
            "Free space or run arms sequentially with --tests 2 "
            "then delete copies between runs.")
        return
    arms = [
        ("ladder", "ab-ladder.db", [],
         "a.vad = 0 AND a.temperature IS NULL"),
        ("temp0", "ab-temp0.db", ["--temperature", "0"],
         "b.vad = 0 AND b.temperature = 0"),
        ("beam1", "ab-beam1.db",
         ["--temperature", "0", "--beam-size", "1"],
         "b.vad = 0 AND b.temperature = 0 AND b.beam_size = 1"),
    ]
    walls = {}
    for label, copy_name, extra, _ in arms:
        copy_path = os.path.join(os.path.dirname(
            os.path.abspath(args.db)), copy_name)
        if os.path.exists(copy_path):
            os.remove(copy_path)
        backup(args.db, copy_path)
        wall = run_arm(copy_path, extra, args.limit)
        walls[label] = wall
        if wall:
            out(f"{label}: {args.limit} samples in {wall:.1f}s "
                f"({args.limit / wall:.2f}/s)")
    base = os.path.dirname(os.path.abspath(args.db))
    if walls.get("ladder") and walls.get("temp0"):
        out(f"temperature wall ratio ladder/temp0 = "
            f"{walls['ladder'] / walls['temp0']:.2f}")
        compare_arms(os.path.join(base, "ab-ladder.db"),
                     os.path.join(base, "ab-temp0.db"),
                     arms[0][3], arms[1][3], "ladder", "temp0")
        out("Criterion: temp0 adopted if materially faster and "
            "differences confined to high-nsp rows; ladder kept "
            "only if it rescues low-nsp speech greedy misses.")
    if walls.get("temp0") and walls.get("beam1"):
        out(f"beam wall ratio beam5/beam1 = "
            f"{walls['temp0'] / walls['beam1']:.2f}")
        compare_arms(os.path.join(base, "ab-temp0.db"),
                     os.path.join(base, "ab-beam1.db"),
                     "a.vad = 0 AND a.temperature = 0 AND a.beam_size = 5",
                     arms[2][3], "beam5", "beam1")
        out("Criterion: beam 1 adopted where differences are "
            "confined to high-nsp rows.")
    out("Caveats: --limit slice is a module-alphabetical cluster; "
        "paired ratios valid, absolute samples/s does not "
        "extrapolate. Later arms run warm-cache.")
    if not args.keep_copies:
        for _, copy_name, _, _ in arms:
            p = os.path.join(base, copy_name)
            if os.path.exists(p):
                os.remove(p)
        out("A/B copies deleted (use --keep-copies to retain).")


# ------------------------------------------------------------ test 4

def test4(db, args):
    section("Test 4 — rescue-trigger calibration (read-only)")
    out("Provenance distribution:")
    for row in db.execute(
            "SELECT vad, temperature, beam_size, COUNT(*) "
            "FROM transcripts GROUP BY vad, temperature, beam_size "
            "ORDER BY COUNT(*) DESC"):
        out(f"  vad={row[0]} temperature={row[1]} beam={row[2]}: {row[3]}")
    out()
    out("First-pass outcome (vad=0, temperature=0 rows):")
    row = db.execute("""
        SELECT COUNT(*), SUM(text <> ''),
               SUM(no_speech_prob < 0.2), SUM(no_speech_prob >= 0.2
                   AND no_speech_prob < 0.5),
               SUM(no_speech_prob >= 0.5), SUM(no_speech_prob IS NULL)
        FROM transcripts WHERE vad = 0 AND temperature = 0""").fetchone()
    out(f"  total {row[0]}, with text {row[1]}, nsp<0.2 {row[2]}, "
        f"0.2–0.5 {row[3]}, >=0.5 {row[4]}, nsp NULL {row[5]}")
    if not row[0]:
        out("  No VAD-off/temperature-0 rows yet; rerun after the "
            "restart has produced a few thousand.")
    out()
    out("PANNs speech label vs outcome (vad=0, temperature=0):")
    for lo, hi in ((0.5, 1.01), (0.2, 0.5), (0.05, 0.2), (0.0, 0.05)):
        row = db.execute("""
            SELECT COUNT(*), SUM(t.text <> ''),
                   SUM(t.no_speech_prob < 0.2)
            FROM labels l JOIN transcripts t
              ON t.sample_sha = l.sample_sha
            WHERE l.model = 'panns/cnn14-16k'
              AND l.label LIKE '%speech%'
              AND l.score >= ? AND l.score < ?
              AND t.vad = 0 AND t.temperature = 0""",
            (lo, hi)).fetchone()
        out(f"  speech score {lo}–{hi}: n={row[0]} "
            f"with-text={row[1]} nsp<0.2={row[2]}")
    out()
    out("Rescue-trigger size at candidate thresholds "
        "(failed first pass + PANNs speech evidence):")
    for nsp_t, score_t in ((0.2, 0.2), (0.5, 0.2), (0.2, 0.05),
                           (0.5, 0.05)):
        row = db.execute("""
            SELECT COUNT(DISTINCT t.sample_sha)
            FROM transcripts t JOIN labels l
              ON l.sample_sha = t.sample_sha
            WHERE t.vad = 0 AND t.temperature = 0
              AND (t.text = '' OR t.no_speech_prob >= ?)
              AND l.model = 'panns/cnn14-16k'
              AND l.label LIKE '%speech%' AND l.score >= ?""",
            (nsp_t, score_t)).fetchone()
        out(f"  nsp>={nsp_t} or empty, speech>={score_t}: {row[0]} samples")
    out()
    out("Criterion: thresholds with high trigger precision on "
        "spot-checks by ear and bounded rescue size; check for "
        "real speech below the trigger before locking it in.")


# ------------------------------------------------------------ test 5

def mod_pattern_periods(path):
    """MOD pattern data -> {slot: Counter(periods)}.

    4 channels x 64 rows x 4 bytes per pattern.  Period 0 means
    no note; sample number 0 means continue previous sample, so
    only rows with both count as a trigger at that period.
    """
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 1084 or raw[1080:1084] not in msdb.MAGICS_31:
        return {}
    song_len = raw[950]
    n_patterns = max(raw[952:952 + 128]) + 1 if song_len else 0
    periods = defaultdict(Counter)
    for p in range(n_patterns):
        base = 1084 + p * 1024
        for i in range(256):
            b = raw[base + i * 4: base + i * 4 + 4]
            if len(b) < 4:
                continue
            period = ((b[0] & 0x0F) << 8) | b[1]
            sample = (b[0] & 0xF0) | (b[2] >> 4)
            if period and sample:
                periods[sample][period] += 1
    return periods


def test5(db, args):
    section("Test 5 — grid coverage (pattern-period intended factors)")
    rows = db.execute("""
        SELECT DISTINCT m.path
        FROM mods m
        JOIN occurrences o ON o.mod_sha = m.mod_sha
        JOIN labels l ON l.sample_sha = o.sample_sha
        WHERE l.model = 'panns/cnn14-16k'
          AND l.label LIKE '%speech%' AND l.score >= 0.2
          AND lower(m.path) LIKE '%.mod'
        LIMIT ?""", (args.max_modules,)).fetchall()
    out(f"MOD modules containing speech-labelled samples: "
        f"{len(rows)} (cap {args.max_modules})")
    if not rows:
        out("None found (labels may not cover MODs yet); skipping.")
        return
    # sample_sha -> periods, via occurrences in scanned modules
    sha_periods = defaultdict(Counter)
    scanned = 0
    for (path,) in rows:
        if not os.path.exists(path):
            continue
        try:
            periods = mod_pattern_periods(path)
        except OSError:
            continue
        scanned += 1
        occ = db.execute(
            "SELECT o.slot, o.sample_sha FROM occurrences o "
            "JOIN mods m ON m.mod_sha = o.mod_sha WHERE m.path = ?",
            (path,)).fetchall()
        for slot, sha in occ:
            if slot in periods:
                sha_periods[sha].update(periods[slot])
    out(f"modules parsed: {scanned}; speech samples with period "
        f"evidence: {len(sha_periods)}")
    factors = []
    for sha, counter in sha_periods.items():
        modal_period, _ = counter.most_common(1)[0]
        factors.append(428 / modal_period)
    if factors:
        factors.sort()
        buckets = Counter()
        for f in factors:
            if f < 0.4:
                buckets["<0.4"] += 1
            elif f < 0.63:
                buckets["0.4–0.63"] += 1
            elif f < 0.8:
                buckets["0.63–0.8"] += 1
            elif f < 1.0:
                buckets["0.8–1.0"] += 1
            elif f < 1.26:
                buckets["1.0–1.26"] += 1
            elif f < 1.59:
                buckets["1.26–1.59"] += 1
            elif f < 2.0:
                buckets["1.59–2.0"] += 1
            elif f < 2.52:
                buckets["2.0–2.52"] += 1
            else:
                buckets[">=2.52"] += 1
        out("intended factor (428/modal period) distribution:")
        for k in ("<0.4", "0.4–0.63", "0.63–0.8", "0.8–1.0",
                  "1.0–1.26", "1.26–1.59", "1.59–2.0",
                  "2.0–2.52", ">=2.52"):
            out(f"  {k}: {buckets.get(k, 0)}")
        out(f"median intended factor: {factors[len(factors) // 2]:.2f}; "
            f"min {factors[0]:.2f}, max {factors[-1]:.2f}")
    out("Criterion: upward factors are already required (same "
        "line intended at 0.63x and 2.25x, 2026-12-14); grid "
        "must span roughly 0.4x-2.5x. This distribution settles "
        "tail weight and spacing. Cross-check a few samples "
        "by rate-sweep: exact range should contain intended factor.")


# ------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", required=True, help="real DB path (read-only)")
    ap.add_argument("--tests", default="1,2,4,5,6",
                    help="comma list from 1,2,4,5,6 (2 and 6 share copies)")
    ap.add_argument("--limit", type=int, default=1000,
                    help="samples per A/B arm (default 1000)")
    ap.add_argument("--sha", default="b6cd64e7",
                    help="test 1 sample SHA prefix (beganafrica)")
    ap.add_argument("--max-modules", type=int, default=2000,
                    help="test 5 module cap (default 2000)")
    ap.add_argument("--keep-copies", action="store_true",
                    help="keep A/B DB copies afterwards")
    ap.add_argument("--out", default="decision-tests-report.md",
                    help="report path")
    args = ap.parse_args()
    tests = {t.strip() for t in args.tests.split(",") if t.strip()}

    if not os.path.exists(args.db):
        ap.error(f"DB not found: {args.db}")
    db = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    cols = [r[1] for r in db.execute("PRAGMA table_info(transcripts)")]
    if "vad" not in cols:
        ap.error("transcripts has no provenance columns; open the DB "
                 "once with current mod-sample-db.py to migrate first")

    out("# Decision tests report (GPU machine)")
    out()
    out(f"DB: {args.db}  tests: {','.join(sorted(tests))}  "
        f"A/B limit: {args.limit}")
    try:
        if "1" in tests:
            test1(db, args)
        if tests & {"2", "6"}:
            test2_6(args)
        if "4" in tests:
            test4(db, args)
        if "5" in tests:
            test5(db, args)
    finally:
        db.close()
        with open(args.out, "w") as f:
            f.write("\n".join(REPORT) + "\n")
        print(f"\nReport written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
