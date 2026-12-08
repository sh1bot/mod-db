#!/usr/bin/env python3
"""Diagnose the `both` AI pass's pending list for mod-sample-db.

Read-only: opens the DB with mode=ro, so it is safe to run while a
scan or another pass is writing (WAL readers do not block writers).

Answers the one question that decides whether a stopped `both` run
was real work or a mismatch: how many samples are pending, and why.

The `both` pending rule, exactly as _pending_shas implements it:
  - a sample is pending when it is missing a transcript (ANY model
    counts) OR missing labels for the exact classify model
    (default pann/cnn14-16k; --classify-model clap checks
    laion/clap-htsat-unfused instead).
So a huge pending count with plenty of labels stored under a
different model name means the pass is redoing work, not doing
new work.

Usage:
    python3 both-diagnosis.py --db mods.db [--classify-model pann|clap]
"""

import argparse
import sqlite3
import sys

PANNS_MODEL_NAME = "panns/cnn14-16k"
CLAP_MODEL_NAME = "laion/clap-htsat-unfused"


def main():
    ap = argparse.ArgumentParser(
        description="Diagnose why the both AI pass has N pending samples.")
    ap.add_argument("--db", required=True, help="path to mods.db")
    ap.add_argument("--classify-model", default="panns",
                    choices=["panns", "clap"],
                    help="classify backend the both pass checks "
                         "(default: panns)")
    args = ap.parse_args()

    label_model = (CLAP_MODEL_NAME if args.classify_model == "clap"
                   else PANNS_MODEL_NAME)

    db = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True, timeout=30)
    db.execute("PRAGMA query_only = ON")

    total = db.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    print(f"samples: {total}")

    print("transcripts by model:")
    for model, rows, samples in db.execute(
            "SELECT model, COUNT(*) AS n, COUNT(DISTINCT sample_sha) "
            "FROM transcripts GROUP BY model ORDER BY n DESC"):
        print(f"  {model}: {rows} rows, {samples} samples")
    n_transcribed = db.execute(
        "SELECT COUNT(DISTINCT sample_sha) FROM transcripts").fetchone()[0]
    print(f"  distinct samples with any transcript: {n_transcribed}")

    print("labels by model:")
    for model, rows, samples in db.execute(
            "SELECT model, COUNT(*) AS n, COUNT(DISTINCT sample_sha) "
            "FROM labels GROUP BY model ORDER BY n DESC"):
        print(f"  {model}: {rows} rows, {samples} samples")
    n_labelled = db.execute(
        "SELECT COUNT(DISTINCT sample_sha) FROM labels WHERE model=?",
        (label_model,)).fetchone()[0]
    print(f"  distinct samples with {label_model} labels: {n_labelled}")

    # The both pending rule, verbatim: missing transcript OR missing
    # labels for the exact model.  Broken down by which stage(s)
    # each pending sample still needs.
    missing_t_only, missing_c_only, missing_both, complete = db.execute(
        "SELECT "
        " SUM(CASE WHEN t IS NULL AND c IS NOT NULL THEN 1 ELSE 0 END),"
        " SUM(CASE WHEN t IS NOT NULL AND c IS NULL THEN 1 ELSE 0 END),"
        " SUM(CASE WHEN t IS NULL AND c IS NULL THEN 1 ELSE 0 END),"
        " SUM(CASE WHEN t IS NOT NULL AND c IS NOT NULL THEN 1 ELSE 0 END)"
        " FROM (SELECT s.sha256,"
        "  (SELECT 1 FROM transcripts WHERE sample_sha = s.sha256 LIMIT 1) AS t,"
        "  (SELECT 1 FROM labels WHERE sample_sha = s.sha256 AND model = ? LIMIT 1) AS c"
        "  FROM samples s)",
        (label_model,)).fetchone()
    pending = (missing_t_only or 0) + (missing_c_only or 0) + (missing_both or 0)
    print(f"both pending (label model {label_model}): {pending}")
    print(f"  missing transcript only: {missing_t_only or 0}")
    print(f"  missing labels only:     {missing_c_only or 0}")
    print(f"  missing both:            {missing_both or 0}")
    print(f"  complete (both stages):  {complete or 0}")
    if pending:
        # 6.6 samples/s was the rate observed on the real DB run.
        hours = pending / 6.6 / 3600
        print(f"  at 6.6 samples/s that is about {hours:.1f} hours")
    if missing_c_only and not missing_t_only and not missing_both:
        print("  note: every pending sample already has a transcript; "
              "the pass is labels-only work.")
    if n_labelled == 0 and db.execute(
            "SELECT COUNT(DISTINCT sample_sha) FROM labels").fetchone()[0]:
        print("  WARNING: labels exist, but none under the model name "
              f"this pass checks ({label_model}) — the pending list "
              "may be a model-name mismatch, not missing work.")
    db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
