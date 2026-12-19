"""Tests for AI-pass progress counters and the crash marker.

Run: python3 test_ai_progress.py
Monkeypatches the models; no GPU or model downloads needed.
"""
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout, redirect_stderr

import numpy as np

spec = importlib.util.spec_from_file_location(
    "msdb", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "mod-sample-db.py"))
msdb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msdb)

CHECKS = []


def check(label, cond):
    CHECKS.append((label, bool(cond)))
    print(("ok  " if cond else "FAIL"), label)


def seed_db(path, n=3):
    db = msdb.connect_db(path)
    db.execute("INSERT INTO mods VALUES ('modsha','/mods/song.mod','song',0,NULL)")
    shas = []
    for i in range(n):
        sha = hashlib.sha256(f"sample-{i}".encode()).hexdigest()
        shas.append(sha)
        db.execute(
            "INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?)",
            (sha, b"", 100, 100, 0, 0, None, 8287, None))
        db.execute(
            "INSERT INTO occurrences VALUES (NULL,?,?,?,?,?)",
            (sha, "modsha", i + 1, f"voice{i}", 64))
    db.commit()
    return db, shas


def main():
    tmp = tempfile.mkdtemp(prefix="msdb-ai-progress-")
    db_path = os.path.join(tmp, "mods.db")
    db, shas = seed_db(db_path)

    # Audio extraction stubbed: every sample has audio.
    msdb._extract_sample_audio = (
        lambda db_, sha, cache=None: (np.zeros(8000), 8000))
    results = iter([
        {"model": "m", "language": "en", "text": "hello world",
         "confidence": 0.9, "no_speech_prob": 0.05,
         "vad": 0, "temperature": 0.0, "beam_size": 5},
        {"model": "m", "language": "en", "text": "garbage",
         "confidence": 0.4, "no_speech_prob": 0.9,
         "vad": 0, "temperature": 0.0, "beam_size": 5},
        {"model": "m", "language": "en", "text": "",
         "confidence": None, "no_speech_prob": 1.0,
         "vad": 0, "temperature": 0.0, "beam_size": 5},
    ])
    msdb.transcribe_audio = lambda *a, **k: next(results)
    label_results = iter([[("Speech", 0.9)], [("Music", 0.9)],
                          [("Male speech, man speaking", 0.4)]])
    msdb.classify_audio = lambda *a, **k: next(label_results)

    out = io.StringIO()
    with redirect_stdout(out):
        done, skipped, _ = msdb._ai_pass(db, "both")
    text = out.getvalue()
    check("done=3", done == 3)
    check("progress shows text=2 speech=2 (PANNs-based)",
          "text=2" in text and "speech=2" in text)
    check("progress shows ETA and throughput", "ETA" in text and "/s" in text)
    check("progress shows current sample",
          "cur=" in text)
    check("marker removed after clean finish",
          not os.path.exists(db_path + ".current"))
    db.close()

    # Crash simulation: model raises mid-pass; marker must remain
    # naming the sample in flight, and the next run must report it.
    db2_path = os.path.join(tmp, "mods2.db")
    db, shas = seed_db(db2_path)
    calls = {"n": 0}

    def crashing(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated CUDA abort")
        return {"model": "m", "language": "en", "text": "hi",
                "confidence": 0.9, "no_speech_prob": 0.1,
                "vad": 0, "temperature": 0.0, "beam_size": 5}

    msdb.classify_audio = lambda *a, **k: [("Music", 0.9)]
    msdb.transcribe_audio = crashing
    try:
        with redirect_stdout(io.StringIO()):
            msdb._ai_pass(db, "both")
        crashed = False
    except RuntimeError:
        crashed = True
    check("crash propagates", crashed)
    marker = db2_path + ".current"
    check("marker remains after crash", os.path.exists(marker))
    if os.path.exists(marker):
        prev = json.load(open(marker))
        check("marker names stage/module/slot",
              prev["stage"] == "transcribe"
              and prev["module"] == "/mods/song.mod"
              and prev["slot"] in (1, 2, 3)
              and len(prev["sha"]) == 64)
    # Next run reports the leftover marker at startup.
    msdb.transcribe_audio = lambda *a, **k: {
        "model": "m", "language": "en", "text": "hi",
        "confidence": 0.9, "no_speech_prob": 0.1,
        "vad": 0, "temperature": 0.0, "beam_size": 5}
    err = io.StringIO()
    with redirect_stdout(io.StringIO()), redirect_stderr(err):
        msdb._ai_pass(db, "both")
    check("next run reports previous crash sample",
          "previous both run stopped at sample" in err.getvalue())
    check("marker cleared after recovery run",
          not os.path.exists(marker))
    db.close()

    # writer lock retry: job lands after lock release;
    # non-lock errors still raise immediately
    import sqlite3
    import threading
    import time as _time
    with tempfile.TemporaryDirectory() as td:
        lock_db = os.path.join(td, "lock.db")
        setup = msdb.connect_db(lock_db)
        setup.close()
        holder = sqlite3.connect(lock_db, check_same_thread=False)
        holder.execute("BEGIN EXCLUSIVE")
        holder.execute(
            "INSERT INTO mods VALUES ('x','p','s',0,NULL)")
        writer = sqlite3.connect(lock_db, timeout=0)
        payload = {"model": "test", "language": "en",
                   "text": "hello", "confidence": 0.9,
                   "no_speech_prob": 0.0, "vad": 0,
                   "temperature": 0.0, "beam_size": 5}
        def release():
            _time.sleep(0.4)
            holder.commit()
            holder.close()
        threading.Thread(target=release).start()
        msdb._write_with_lock_retry(
            writer, "transcribe", "sha1", payload, None,
            deadline_s=10, retry_delay_s=0.05)
        row = writer.execute(
            "SELECT text FROM transcripts WHERE sample_sha='sha1'"
        ).fetchone()
        check("write lands after lock release",
              row is not None and row[0] == "hello")
        try:
            msdb._write_with_lock_retry(
                writer, "transcribe", "sha2", {"model": "test"},
                None, deadline_s=10, retry_delay_s=0.05)
            check("non-lock error raises", False)
        except KeyError:
            check("non-lock error raises", True)
        writer.close()

    # dominant-rate classify: pending restricted to period
    # rows, rate from dominant period, dominant model name
    with tempfile.TemporaryDirectory() as td:
        dom_path = os.path.join(td, "dom.db")
        db, shas = seed_db(dom_path)
        db.execute("INSERT INTO sample_periods VALUES (?,?,?)",
                   (shas[0], 678, 3))
        db.execute("INSERT INTO sample_periods VALUES (?,?,?)",
                   (shas[0], 538, 1))
        db.commit()
        seen = []
        def fake_classify(audio, rate, backend="panns",
                          include_speech=False):
            seen.append((rate, include_speech))
            return [("Speech", 0.8), ("Music", 0.1)]
        msdb.classify_audio = fake_classify
        with redirect_stdout(io.StringIO()):
            done, skipped, _ = msdb._ai_pass(
                db, "classify", dominant_rate=True)
        check("dominant pending only period samples", done == 1)
        check("dominant rate from period 678",
              seen and abs(seen[0][0] - 3546895 / 678) < 1
              and seen[0][1] is True)
        rows = db.execute(
            "SELECT DISTINCT model FROM labels").fetchall()
        check("labels under dominant model name",
              rows == [(msdb.PANNS_DOMINANT_MODEL_NAME,)])
        db.close()

    failed = [label for label, ok in CHECKS if not ok]
    print(f"{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
