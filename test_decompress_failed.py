"""Tests for decompression-first parsing and failed_modules.

Run: python3 test_decompress_failed.py
Self-contained: builds minimal MODs, compresses variants, scans.
"""
import bz2
import gzip
import hashlib
import importlib.util
import io
import lzma
import os
import sqlite3
import sys
import tempfile
import zipfile
import zlib

spec = importlib.util.spec_from_file_location(
    "msdb", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "mod-sample-db.py"))
msdb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msdb)

CHECKS = []


def check(label, cond):
    CHECKS.append((label, bool(cond)))
    print(("ok  " if cond else "FAIL"), label)


def make_mod(title, sample):
    raw = bytearray(1084 + 1024)
    raw[0:len(title)] = title.encode("latin-1")
    # sample 1 header at 20: name, length words, finetune, volume,
    # loop start, loop len
    raw[20:26] = b"sample"
    words = len(sample) // 2
    raw[42:44] = words.to_bytes(2, "big")
    raw[45] = 64
    raw[950] = 1                      # song length
    raw[1080:1084] = b"M.K."
    return bytes(raw) + sample


def main():
    tmp = tempfile.mkdtemp(prefix="msdb-decompress-")
    root = os.path.join(tmp, "mods")
    os.makedirs(root)
    db_path = os.path.join(tmp, "mods.db")

    mod_a = make_mod("alpha", bytes(range(256)) * 4)
    mod_b = make_mod("bravo", bytes(reversed(range(256))) * 4)
    mod_c = make_mod("charlie", b"\x40" * 512 + b"\xc0" * 512)
    mod_d = make_mod("delta", b"\x10\xf0" * 512)

    def write(name, data):
        with open(os.path.join(root, name), "wb") as f:
            f.write(data)

    write("a.mod", mod_a)
    write("b.mod.gz", gzip.compress(mod_a))          # same module
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("inner.mod", mod_a)               # same module
    write("c.mod", buf.getvalue())
    write("d.mod", zlib.compress(mod_b))
    write("e.mod", bz2.compress(mod_c))
    write("f.mod", lzma.compress(mod_d))
    write("g.mod", b"this is not a module at all" * 10)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("one.mod", mod_b)
        z.writestr("two.mod", mod_c)
    write("h.mod", buf.getvalue())                   # multi-module zip
    write("i.mod.gz", b"\x1f\x8b" + b"garbage" * 20)  # corrupt gzip
    # j.mod: valid, but pre-seeded as failed (parser-upgrade case)
    mod_e = make_mod("echo", b"\x7f" * 1024)
    write("j.mod", mod_e)

    db = msdb.connect_db(db_path)
    db.execute("INSERT INTO failed_modules VALUES (?,?,?,?,0)",
               (hashlib.sha256(mod_e).hexdigest(),
                os.path.join(root, "j.mod"), "old parser error", None))
    db.commit()
    db.close()

    stats, _ = msdb.scan(root, db_path, None, write_audio=False,
                         no_group=True)
    print({k: stats[k] for k in
           ("mods", "mods_skipped", "failed_skipped", "failed_new",
            "new_samples")})
    check("4 distinct modules indexed (a,d,e,f)",
          stats["mods"] == 4)
    check("gzip+zip copies of a skipped by expanded hash",
          stats["mods_skipped"] == 2)
    check("pre-seeded failure skipped by default",
          stats["failed_skipped"] == 1)
    check("3 new failures recorded (g,h,i)", stats["failed_new"] == 3)

    db = sqlite3.connect(db_path)
    mods = db.execute("SELECT COUNT(*) FROM mods").fetchone()[0]
    failed = db.execute(
        "SELECT path, error FROM failed_modules ORDER BY path").fetchall()
    check("mods table has 4 rows", mods == 4)
    check("failed_modules has 4 rows (g,h,i,j)", len(failed) == 4)
    check("multi-module zip error says so",
          any("archive with 2 entries" in e for _, e in failed))
    db.close()

    # Second scan: everything known, failures not re-attempted.
    stats, _ = msdb.scan(root, db_path, None, write_audio=False,
                         no_group=True)
    check("rescan indexes nothing new", stats["mods"] == 0)
    check("rescan records no new failures", stats["failed_new"] == 0)
    check("rescan skips 4 known failures",
          stats["failed_skipped"] == 4)

    # Retry: j.mod now parses and its failure row is deleted;
    # g/h/i fail again and stay recorded.
    stats, _ = msdb.scan(root, db_path, None, write_audio=False,
                         no_group=True, retry_failed=True)
    check("retry indexes j.mod", stats["mods"] == 1)
    check("retry re-records 3 still-failing", stats["failed_new"] == 3)
    db = sqlite3.connect(db_path)
    left = [os.path.basename(r[0]) for r in db.execute(
        "SELECT path FROM failed_modules ORDER BY path")]
    check("j.mod failure row deleted, g/h/i remain",
          left == ["g.mod", "h.mod", "i.mod.gz"])
    # Expanded-hash identity: a.mod row keyed by plain bytes hash.
    sha_a = hashlib.sha256(mod_a).hexdigest()
    check("a.mod keyed by expanded hash",
          db.execute("SELECT 1 FROM mods WHERE mod_sha=?",
                     (sha_a,)).fetchone() is not None)
    db.close()

    # _parse_module expands transparently (AI re-extraction path).
    name, samples = msdb._parse_module(os.path.join(root, "b.mod.gz"))
    check("_parse_module(gz) title", name == "alpha")
    check("_parse_module(gz) sample length",
          samples[0]["length"] == 1024)

    # Memo regression: DB from the old code, file_index keyed by
    # raw hash, compressed failure already recorded under the
    # expanded hash.  Rescans must skip it, not re-record it.
    root2 = os.path.join(tmp, "mods2")
    os.makedirs(root2)
    db2_path = os.path.join(tmp, "mods2.db")
    bad_gz = gzip.compress(b"not a module" * 50)
    bad_path = os.path.join(root2, "bad.mod.gz")
    with open(bad_path, "wb") as f:
        f.write(bad_gz)
    good_gz = gzip.compress(mod_a)
    good_path = os.path.join(root2, "good.mod.gz")
    with open(good_path, "wb") as f:
        f.write(good_gz)
    # .mdz: zip-compressed MOD under the standard name.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("song.mod", mod_b)
    with open(os.path.join(root2, "song.mdz"), "wb") as f:
        f.write(buf.getvalue())
    # Bomb: doubly-gzipped zeros, small on disk.
    bomb = gzip.compress(gzip.compress(b"\x00" * (300 * 1024 * 1024)))
    with open(os.path.join(root2, "bomb.mod.gz"), "wb") as f:
        f.write(bomb)
    check("bomb fixture is small", len(bomb) < 1024 * 1024)

    db = msdb.connect_db(db2_path)
    for path, raw in ((bad_path, bad_gz), (good_path, good_gz)):
        st = os.stat(path)
        db.execute("INSERT INTO file_index VALUES (?,?,?,?)",
                   (path, hashlib.sha256(raw).hexdigest(),
                    st.st_size, st.st_mtime))
    db.execute("INSERT INTO failed_modules VALUES (?,?,?,?,0)",
               (hashlib.sha256(b"not a module" * 50).hexdigest(),
                bad_path, "old failure", None))
    db.execute("INSERT INTO mods VALUES (?,?,?,0,NULL)",
               (hashlib.sha256(mod_a).hexdigest(), good_path, "alpha"))
    db.commit()
    db.close()

    for run in (1, 2):
        stats, _ = msdb.scan(root2, db2_path, None, write_audio=False,
                             no_group=True)
        check(f"memo run {run}: known failure skipped, not re-recorded",
              stats["failed_skipped"] >= 1)
        check(f"memo run {run}: only bomb fails new on run 1",
              stats["failed_new"] == (1 if run == 1 else 0))
    db = sqlite3.connect(db2_path)
    memo = dict(db.execute("SELECT path, mod_sha FROM file_index"))
    check("memo rewritten to expanded hash (bad)",
          memo[bad_path] ==
          hashlib.sha256(b"not a module" * 50).hexdigest())
    check("memo rewritten to expanded hash (good)",
          memo[good_path] == hashlib.sha256(mod_a).hexdigest())
    bomb_err = db.execute(
        "SELECT error FROM failed_modules WHERE path LIKE '%bomb%'"
    ).fetchone()
    check("bomb recorded as cap failure",
          bomb_err is not None and "cap" in bomb_err[0])
    check(".mdz collected and indexed",
          db.execute("SELECT 1 FROM mods WHERE mod_sha=?",
                     (hashlib.sha256(mod_b).hexdigest(),)
                     ).fetchone() is not None)
    db.close()

    # DefleMask .dmf: zlib-compressed chip format, extension
    # collision with X-Tracker DMF.  Clear recorded failure.
    try:
        msdb._parse_module_bytes(
            b".DelekDefleMask.\x18\x06title", "nightime 1.dmf")
        check("DefleMask rejected with clear error", False)
    except ValueError as e:
        check("DefleMask rejected with clear error",
              "DefleMask" in str(e))

    failed_checks = [label for label, ok in CHECKS if not ok]
    print(f"{len(CHECKS) - len(failed_checks)}/{len(CHECKS)} checks passed")
    return 1 if failed_checks else 0


if __name__ == "__main__":
    sys.exit(main())
