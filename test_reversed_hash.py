#!/usr/bin/env python3
"""Tests for exact reversed-sample hashes."""
import hashlib
import importlib.util
import os
import struct
import sys
import tempfile

import numpy as np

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

# unit: MOD int8 path
data = np.array([1, -2, 3, -4, 5], dtype=np.float64)
fwd, rev = msdb._sample_hashes({"data": data})
check("int8 forward hash",
      fwd == hashlib.sha256(data.astype(np.int8).tobytes()).hexdigest())
check("int8 reversed hash",
      rev == hashlib.sha256(data[::-1].astype(np.int8).tobytes()).hexdigest())
fwd2, rev2 = msdb._sample_hashes({"data": data[::-1]})
check("reversed copy forward == original reversed", fwd2 == rev)
check("reversal is involution", rev2 == fwd)

# unit: 16-bit hash_bytes path reverses elements, not bytes
pcm = np.array([1000, -2000, 30000, -32767], dtype=np.int16)
fwd, rev = msdb._sample_hashes({"data": pcm / 256.0,
                                "hash_bytes": pcm.tobytes()})
check("int16 reversed element-wise",
      rev == hashlib.sha256(pcm[::-1].tobytes()).hexdigest())
check("int16 not byte-reversed",
      rev != hashlib.sha256(pcm.tobytes()[::-1]).hexdigest())

def make_mod(sample_datas):
    raw = bytearray(1084)
    raw[0:7] = b"revtest"
    for i, d in enumerate(sample_datas):
        off = 20 + i * 30
        raw[off:off + 4] = f"s{i}".encode().ljust(4, b"\x00")
        struct.pack_into(">HBBHH", raw, off + 22,
                         len(d) // 2, 0, 64, 0, 1)
    raw[950] = 1
    raw[952] = 0
    raw[1080:1084] = b"M.K."
    return bytes(raw) + bytes(1024) + b"".join(sample_datas)

# end-to-end: forward + exact reversed copy in one MOD
fwd_data = bytes(range(1, 33))
rev_data = fwd_data[::-1]
with tempfile.TemporaryDirectory() as td:
    with open(os.path.join(td, "song.mod"), "wb") as f:
        f.write(make_mod([fwd_data, rev_data]))
    db_path = os.path.join(td, "mods.db")
    msdb.scan(td, db_path, os.path.join(td, "wav"), write_audio=False)
    db = msdb.connect_db(db_path)
    pairs = db.execute(
        "SELECT a.sha256, b.sha256 FROM samples a "
        "JOIN samples b ON a.reversed_sha256 = b.sha256 "
        "WHERE a.sha256 != b.sha256").fetchall()
    check("exact reverse pair joins both ways", len(pairs) == 2)
    # backfill after nulling (simulates pre-existing DB)
    db.execute("UPDATE samples SET reversed_sha256=NULL")
    db.commit()
    done, skipped, _ = msdb._backfill(db, "reversed_sha256")
    n = db.execute(
        "SELECT COUNT(*) FROM samples "
        "WHERE reversed_sha256 IS NOT NULL").fetchone()[0]
    check("backfill restores reversed hashes",
          done == 2 and skipped == 0 and n == 2)
    db.close()

# fingerprint matching: near-reversed copy (2 samples off by 1,
# like beganafrica) joins by cosine though exact hash does not
import random
random.seed(7)
base = bytes(random.randrange(256) for _ in range(4000))
near_rev = bytearray(base[::-1])
near_rev[100] = (near_rev[100] + 1) % 256
near_rev[2000] = (near_rev[2000] + 1) % 256
other = bytes(random.randrange(256) for _ in range(4000))
with tempfile.TemporaryDirectory() as td:
    with open(os.path.join(td, "song.mod"), "wb") as f:
        f.write(make_mod([base, bytes(near_rev), other]))
    db_path = os.path.join(td, "mods.db")
    msdb.scan(td, db_path, os.path.join(td, "wav"), write_audio=False)
    db = msdb.connect_db(db_path)
    exact = db.execute(
        "SELECT COUNT(*) FROM samples a JOIN samples b "
        "ON a.reversed_sha256=b.sha256 WHERE a.sha256!=b.sha256"
    ).fetchone()[0]
    check("near-reversed does not exact-join", exact == 0)
    pairs, self_matches = msdb.reversed_pairs(db)
    check("near-reversed found by fingerprint", len(pairs) == 1)
    if pairs:
        check("near-reversed cosine high",
              list(pairs.values())[0] > 0.98)
    db.close()

# migration: pre-existing DB without the column must connect
# (index creation must not run before the column exists)
import sqlite3
with tempfile.TemporaryDirectory() as td:
    path = os.path.join(td, "old.db")
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE samples(sha256 TEXT PRIMARY KEY, "
        "fingerprint BLOB, waveform_fp BLOB, n_bytes INT, "
        "n_samples INT, loop_start INT, loop_len INT, "
        "wav_path TEXT, rate INT)")
    db.execute("INSERT INTO samples VALUES "
               "('abc',NULL,NULL,1,1,0,0,NULL,8287)")
    db.commit(); db.close()
    db = msdb.connect_db(path)
    cols = [r[1] for r in db.execute("PRAGMA table_info(samples)")]
    check("old DB migrates reversed_sha256 column",
          "reversed_sha256" in cols)
    db.close()

# search surfaces reversed twins as annotated hits
with tempfile.TemporaryDirectory() as td:
    with open(os.path.join(td, "song.mod"), "wb") as f:
        f.write(make_mod([base, bytes(near_rev), other]))
    db_path = os.path.join(td, "mods.db")
    msdb.scan(td, db_path, os.path.join(td, "wav"), write_audio=False)
    db = msdb.connect_db(db_path)
    fwd_sha = hashlib.sha256(base).hexdigest()
    db.execute("INSERT INTO transcripts VALUES "
               "(?,?,?,?,?,NULL,0,0.0,5)",
               (fwd_sha, "test", "en", "It began in Africa.", 0.9))
    db.commit()
    # before reversed/backfill data exists for the near pair:
    # exact hash does not join it, no pairs yet -> one hit
    hits = msdb.search_db(db_path, text="Africa")
    check("no twin before reversed pass", len(hits) == 1)
    msdb.reversed_pairs(db)
    db.close()
    hits = msdb.search_db(db_path, text="Africa")
    check("twin appended after reversed pass", len(hits) == 2)
    if len(hits) == 2:
        check("twin annotated reversed_of",
              hits[1].get("reversed_of") == fwd_sha
              and hits[1].get("reversed_cosine", 0) > 0.98)
    # direct match on both: no duplication
    hits = msdb.search_db(db_path, name="s")
    shas = [h["sha256"] for h in hits]
    check("direct matches not duplicated",
          len(shas) == len(set(shas)))

print(f"{passed}/{passed + failed} checks passed")
sys.exit(1 if failed else 0)
