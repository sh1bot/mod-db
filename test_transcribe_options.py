#!/usr/bin/env python3
"""Tests for the transcription options: --temperature, VAD-off
default, and transcript provenance columns.

Self-contained: stub Whisper model, synthetic MOD files, temp
DBs.  No faster-whisper, GPU, or network needed (numpy only,
which mod-sample-db.py already requires).

    python3 test_transcribe_options.py

Exits 0 when every check passes, 1 otherwise.
"""
import importlib.util
import inspect
import io
import os
import sqlite3
import struct
import subprocess
import sys
import tempfile
import types
import wave
from contextlib import redirect_stdout

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "mod-sample-db.py")

spec = importlib.util.spec_from_file_location("msdb", SCRIPT)
msdb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msdb)

CHECKS = []


def check(name, cond, detail=""):
    CHECKS.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}"
          + (f"  ({detail})" if detail and not cond else ""))


# ------------------------------------------------------------ stub model

CALLS = []


class FakeSeg:
    def __init__(self, text=" hello", nsp=0.1, logprob=-0.2):
        self.text = text
        self.no_speech_prob = nsp
        self.avg_logprob = logprob


class FakeModel:
    segments = [FakeSeg()]

    def transcribe(self, audio, **kwargs):
        CALLS.append(kwargs)
        return iter(list(self.segments)), types.SimpleNamespace(language="en")


msdb._get_whisper = lambda name: FakeModel()


def last_kwargs():
    return CALLS[-1]


# ------------------------------------------------------------ synthetic MODs

def write_mod(path, seed):
    """Minimal 31-sample ProTracker MOD with two distinct samples."""
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(2):
        t = np.arange(2048)
        wave_data = np.sin(2 * np.pi * (3 + seed + i) * t / 2048) * 100
        wave_data += rng.normal(0, 5, 2048)
        samples.append(np.clip(wave_data, -127, 127).astype(np.int8))
    out = bytearray()
    out += f"test-{seed}".encode().ljust(20, b"\x00")
    for i in range(31):
        if i < 2:
            name = f"sample-{seed}-{i}".encode().ljust(22, b"\x00")
            out += name + struct.pack(">HBBHH", 1024, 0, 64, 0, 1)
        else:
            out += b"\x00" * 30
    out += bytes([1, 127])          # song length, restart
    out += bytes(128)               # pattern table: pattern 0
    out += b"M.K."
    out += bytes(1024)              # one empty pattern
    for s in samples:
        out += s.tobytes()
    with open(path, "wb") as f:
        f.write(out)


# ------------------------------------------------------------ temperature

def test_temperature(tmp):
    x = np.zeros(16000, dtype=np.float32)
    msdb._transcribe_float16k(x)
    check("temperature omitted by default (ladder applies)",
          "temperature" not in last_kwargs(), str(last_kwargs()))
    msdb._transcribe_float16k(x, beam_size=1, vad_filter=False, temperature=0)
    check("temperature=0 reaches the model",
          last_kwargs() == {"beam_size": 1, "vad_filter": False,
                            "temperature": 0}, str(last_kwargs()))
    msdb.transcribe_audio(np.zeros(8287), 8287, temperature=0.0)
    check("transcribe_audio threads temperature",
          last_kwargs().get("temperature") == 0.0, str(last_kwargs()))

    wav_path = os.path.join(tmp, "t16k.wav")
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(16000, dtype=np.int16).tobytes())
    msdb.transcribe_file(wav_path, temperature=0)
    check("transcribe_file threads temperature",
          last_kwargs().get("temperature") == 0, str(last_kwargs()))

    orig = msdb._read_wav_16k

    def boom(p):
        raise ValueError("bad wav")

    msdb._read_wav_16k = boom
    try:
        msdb.transcribe_file(os.path.join(tmp, "whatever.wav"), temperature=0)
    finally:
        msdb._read_wav_16k = orig
    check("transcribe_file fallback threads temperature",
          last_kwargs().get("temperature") == 0, str(last_kwargs()))


# ------------------------------------------------------------ VAD default

def test_vad_default():
    x = np.zeros(16000, dtype=np.float32)
    msdb._transcribe_float16k(x)
    check("VAD off by default in model kwargs",
          last_kwargs().get("vad_filter") is False, str(last_kwargs()))
    msdb._transcribe_float16k(x, vad_filter=True)
    check("explicit vad_filter=True reaches the model",
          last_kwargs().get("vad_filter") is True, str(last_kwargs()))
    for fn in (msdb._transcribe_float16k, msdb.transcribe_file,
               msdb.transcribe_audio, msdb._ai_pass, msdb.scan):
        default = inspect.signature(fn).parameters["vad_filter"].default
        check(f"{fn.__name__} vad_filter default is False", default is False)


# ------------------------------------------------------------ result dict

def test_segments_to_result():
    info = types.SimpleNamespace(language="en")
    r = msdb._segments_to_result([], info, "m")
    check("no segments: empty text, confidence None, nsp 1.0",
          r["text"] == "" and r["confidence"] is None
          and r["no_speech_prob"] == 1.0, str(r))
    segs = [FakeSeg(" a", 0.9), FakeSeg(" b", 0.01), FakeSeg(" c", 0.95)]
    r = msdb._segments_to_result(segs, info, "m",
                                 beam_size=1, vad_filter=True,
                                 temperature=0.2)
    check("nsp is the segment minimum", r["no_speech_prob"] == 0.01, str(r))
    check("provenance carried in result dict",
          (r["vad"], r["temperature"], r["beam_size"]) == (1, 0.2, 1), str(r))
    r = msdb._segments_to_result(segs, info, "m")
    check("default provenance: vad 0, temperature None, beam 5",
          (r["vad"], r["temperature"], r["beam_size"]) == (0, None, 5), str(r))


# ------------------------------------------------------------ provenance DB

def test_migration(tmp):
    path = os.path.join(tmp, "old.db")
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE transcripts(sample_sha TEXT PRIMARY KEY, "
                "model TEXT, language TEXT, text TEXT, confidence REAL, "
                "no_speech_prob REAL)")
    old.execute("INSERT INTO transcripts VALUES ('aaa','m','en','',NULL,NULL)")
    old.execute("INSERT INTO transcripts VALUES ('bbb','m','en','hi',0.9,NULL)")
    old.commit()
    old.close()
    db = msdb.connect_db(path)
    cols = [r[1] for r in db.execute("PRAGMA table_info(transcripts)")]
    check("migration adds provenance columns in order",
          cols == ["sample_sha", "model", "language", "text", "confidence",
                   "no_speech_prob", "vad", "temperature", "beam_size"],
          str(cols))
    rows = db.execute("SELECT vad, temperature, beam_size FROM transcripts "
                      "ORDER BY sample_sha").fetchall()
    check("legacy rows get NULL provenance",
          rows == [(None, None, None)] * 2, str(rows))
    db.close()
    db = msdb.connect_db(path)  # second open: migration is a no-op
    n = db.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0]
    check("migration idempotent on re-open", n == 2)
    db.close()


def test_ai_pass_provenance(tmp, mods_dir):
    db_path = os.path.join(tmp, "prov.db")
    with redirect_stdout(io.StringIO()):
        msdb.scan(mods_dir, db_path, None, write_audio=False, no_group=True)
    db = msdb.connect_db(db_path)
    with redirect_stdout(io.StringIO()):
        msdb._ai_pass(db, "transcribe", limit=2, beam_size=1,
                      vad_filter=False, temperature=0)
        msdb._ai_pass(db, "transcribe", limit=2)  # defaults
        msdb._ai_pass(db, "transcribe", limit=2, beam_size=3,
                      vad_filter=True, temperature=0.2)
    for beam, expect in ((1, (0, 0.0, 1)), (5, (0, None, 5)),
                         (3, (1, 0.2, 3))):
        rows = db.execute(
            "SELECT vad, temperature, beam_size FROM transcripts "
            "WHERE beam_size=?", (beam,)).fetchall()
        check(f"AI pass provenance beam={beam}: {expect}",
              rows == [expect] * 2, str(rows))
    db.close()


def test_inline_scan_provenance(tmp, mods_dir):
    db_path = os.path.join(tmp, "prov2.db")
    with redirect_stdout(io.StringIO()):
        msdb.scan(mods_dir, db_path, None, do_transcribe=True,
                  write_audio=False, beam_size=2, vad_filter=True,
                  temperature=0.4, limit=2, no_group=True)
    db = msdb.connect_db(db_path)
    rows = db.execute("SELECT DISTINCT vad, temperature, beam_size "
                      "FROM transcripts").fetchall()
    n = db.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0]
    check("inline scan provenance on every row",
          rows == [(1, 0.4, 2)] and n > 0, f"{rows} n={n}")
    db.close()


# ------------------------------------------------------------ CLI surface

def run_cli(*args):
    return subprocess.run([sys.executable, SCRIPT, *args],
                          capture_output=True, text=True)


def test_cli(tmp):
    for cmd in (["both", "--help"], ["transcribe", "--help"],
                ["rate-sweep", "--help"], ["--help"]):
        out = run_cli(*cmd).stdout
        label = " ".join(cmd)
        check(f"{label} shows --vad/--no-vad and --temperature",
              "--vad" in out and "--no-vad" in out
              and "--temperature" in out)
    out = run_cli("classify", "--help").stdout
    check("classify --help has no --vad/--temperature",
          "--vad" not in out and "--temperature" not in out)
    db = os.path.join(tmp, "x.db")
    for args in (["both", "--db", db, "--temperature", "2"],
                 ["both", "--db", db, "--vad", "--temperature", "2"],
                 ["both", "--db", db, "--no-vad", "--temperature", "2"],
                 ["rate-sweep", "--db", db, "--sha", "abc",
                  "--temperature=-0.5"],
                 [tmp, "--db", db, "--no-wav", "--temperature", "1.5"]):
        r = run_cli(*args)
        check(f"validation rejects {' '.join(args[-3:])}",
              r.returncode == 2
              and "--temperature must be between 0 and 1" in r.stderr,
              f"rc={r.returncode} stderr={r.stderr.strip()[-120:]}")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        mods_dir = os.path.join(tmp, "mods")
        os.makedirs(mods_dir)
        for seed in range(3):
            write_mod(os.path.join(mods_dir, f"test{seed}.mod"), seed)
        test_temperature(tmp)
        test_vad_default()
        test_segments_to_result()
        test_migration(tmp)
        test_ai_pass_provenance(tmp, mods_dir)
        test_inline_scan_provenance(tmp, mods_dir)
        test_cli(tmp)
    failed = [name for name, ok in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("FAILED:", "; ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
