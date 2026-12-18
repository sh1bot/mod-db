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
    rows = db.execute(
        """
        SELECT s.sha256, s.n_samples,
               (SELECT period FROM sample_periods sp
                WHERE sp.sample_sha = s.sha256
                ORDER BY plays DESC, period LIMIT 1) AS period,
               (SELECT SUM(plays) FROM sample_periods sp
                WHERE sp.sample_sha = s.sha256) AS plays,
               t.text,
               (SELECT group_concat(DISTINCT o.sample_name)
                FROM occurrences o
                WHERE o.sample_sha = s.sha256) AS names
        FROM samples s
        LEFT JOIN transcripts t ON t.sample_sha = s.sha256
        WHERE EXISTS (SELECT 1 FROM sample_periods sp
                      WHERE sp.sample_sha = s.sha256)
        ORDER BY s.sha256
        """).fetchall()
    out = []
    for sha, n, period, plays, text, names in rows:
        dur = n * period / 3546895
        if min_dur <= dur <= max_dur:
            out.append({"sha256": sha, "period": period,
                        "plays": plays, "duration_s": round(dur, 3),
                        "factor": round(428 / period, 4),
                        "transcript": text, "names": names})
        if limit and len(out) >= limit:
            break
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
