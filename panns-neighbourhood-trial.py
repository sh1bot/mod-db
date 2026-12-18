#!/usr/bin/env python3
"""Trial PANNs neighbourhood attestation strategies.

Sweeps classify factors around each candidate sample's dominant
pattern-period rate and records, per factor, the top label and
speech-family scores.  Writes JSON lines; does not touch the
labels table.  Analysis (peak shape, bimodality, strategy
comparison) is done from the JSONL afterwards.

Candidates: samples with sample_periods rows, phrase-length
duration at dominant period, ordered by SHA for determinism.
"""
import argparse
import importlib.util
import json
import os
import sys

spec = importlib.util.spec_from_file_location(
    "msdb", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "mod-sample-db.py"))
msdb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msdb)


def candidates(db, limit, min_dur, max_dur):
    """Selected candidates, sorted for extraction locality.

    Selection is deterministic (SHA order, duration filter and
    LIMIT in SQL so the prelude does not scale with the whole
    period table); execution order is then by first-occurrence
    module path so the parsed-module cache actually hits.
    """
    rows = db.execute(
        """
        SELECT s.sha256, s.n_samples, d.period, d.plays
        FROM samples s
        JOIN (SELECT sp.sample_sha,
                     (SELECT period FROM sample_periods sp2
                      WHERE sp2.sample_sha = sp.sample_sha
                      ORDER BY plays DESC, period LIMIT 1) AS period,
                     SUM(sp.plays) AS plays
              FROM sample_periods sp
              GROUP BY sp.sample_sha) d
          ON d.sample_sha = s.sha256
        WHERE s.n_samples * d.period BETWEEN ? AND ?
        ORDER BY s.sha256
        LIMIT ?
        """, (min_dur * 3546895, max_dur * 3546895,
              limit if limit else -1)).fetchall()
    out = []
    for sha, n, period, plays in rows:
        text_row = db.execute(
            "SELECT text FROM transcripts WHERE sample_sha=?",
            (sha,)).fetchone()
        names_row = db.execute(
            "SELECT group_concat(DISTINCT sample_name) "
            "FROM occurrences WHERE sample_sha=?",
            (sha,)).fetchone()
        path_row = db.execute(
            "SELECT m.path FROM occurrences o "
            "JOIN mods m ON m.mod_sha = o.mod_sha "
            "WHERE o.sample_sha=? ORDER BY o.id LIMIT 1",
            (sha,)).fetchone()
        out.append({"sha256": sha, "period": period,
                    "plays": plays,
                    "duration_s": round(n * period / 3546895, 3),
                    "factor": round(428 / period, 4),
                    "transcript": text_row[0] if text_row else None,
                    "names": names_row[0] if names_row else None,
                    "_path": path_row[0] if path_row else ""})
    out.sort(key=lambda c: (c["_path"] or "", c["sha256"]))
    for cand in out:
        del cand["_path"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--factors", default="0.84,0.94,1.0,1.06,1.19",
                    help="multipliers on the dominant rate")
    ap.add_argument("--min-duration", type=float, default=0.5)
    ap.add_argument("--max-duration", type=float, default=10.0)
    ap.add_argument("--out", default="panns-neighbourhood.jsonl")
    args = ap.parse_args(argv)
    factors = [float(f) for f in args.factors.split(",")]
    db = msdb.connect_db(args.db)
    cands = candidates(db, args.limit, args.min_duration,
                       args.max_duration)
    print(f"{len(cands)} candidates, factors {factors}",
          file=sys.stderr)
    cache = {}
    from collections import OrderedDict
    module_cache = OrderedDict()
    with open(args.out, "w", encoding="utf-8") as f:
        for i, cand in enumerate(cands):
            got = msdb._extract_sample_audio(
                db, cand["sha256"], module_cache)
            if got is None:
                continue
            audio, _rate = got
            base_rate = 3546895 / cand["period"]
            sweep = []
            for mult in factors:
                labels = msdb.classify_audio(
                    audio, base_rate * mult, backend="panns",
                    include_speech=True)
                if labels is None:
                    print("panns unavailable", file=sys.stderr)
                    return 1
                speech = {label: round(score, 4)
                          for label, score in labels
                          if label in msdb.PANNS_SPEECH_LABELS}
                sweep.append({
                    "mult": mult,
                    "top_label": labels[0][0],
                    "top_score": round(labels[0][1], 4),
                    "speech_max": max(speech.values(), default=0.0),
                    "speech": speech,
                })
            cand["sweep"] = sweep
            f.write(json.dumps(cand) + "\n")
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(cands)}", file=sys.stderr)
    db.close()
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
