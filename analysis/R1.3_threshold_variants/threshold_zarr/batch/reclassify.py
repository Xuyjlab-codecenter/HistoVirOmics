#!/usr/bin/env python3
"""Re-evaluate per-sample results with the stale-orphan-chunk rule.

The first pass (run_shard.py) used strict node-set equality. Xenium-style old
stores contain stale label chunk files beyond the array's live chunk range;
the builder removes them, so file sets differ while all data checks pass.
This script audits every such difference and rewrites per-sample status plus
shard summaries accordingly. Raw verifier reports are not re-generated and
samples are not rebuilt.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_lib import apply_x_audit, evaluate_report  # noqa: E402
from orphan_audit import audit_stale_label_chunks  # noqa: E402

THRESHOLDS = ("0.1", "0.3", "0.5", "0.7")


def now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: str, obj) -> None:
    tmp = path + f".tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, path)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-list", required=True)
    ap.add_argument("--sizes-json", required=True)
    ap.add_argument("--source-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--reports-root", required=True)
    ap.add_argument("--nshards", type=int, default=4)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    with open(args.sample_list) as fh:
        samples = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    with open(args.sizes_json) as fh:
        sizes = {r["sample"]: int(r["n_obs"]) for r in json.load(fh)}

    per_dir = os.path.join(args.reports_root, "per_sample")
    raw_dir = os.path.join(args.reports_root, "raw")

    reclassified, still_failed, already_ok, no_raw, orphan_accepted = [], [], [], [], []
    audit_cache = {}

    for s in samples:
        sp = os.path.join(per_dir, s + ".json")
        if not os.path.isfile(sp):
            still_failed.append({"sample": s, "reason": "missing per-sample status"})
            continue
        with open(sp) as fh:
            status = json.load(fh)
        if status.get("ok") is True:
            already_ok.append(s)
            continue
        raw_path = os.path.join(raw_dir, s + ".json")
        if not os.path.isfile(raw_path):
            still_failed.append({"sample": s, "reason": "no raw verifier report"})
            continue
        try:
            with open(raw_path) as fh:
                report = json.load(fh)
        except Exception as exc:
            still_failed.append({"sample": s, "reason": f"raw report unreadable: {exc!r}"})
            continue

        old_store_root = os.path.join(
            args.source_root, s, "geneXprotein", "gene_protein_correlations.zarr"
        )
        orphan_audits = {}
        try:
            for st in report.get("stores", []):
                ns = st.get("node_set") or {}
                if not ns.get("identical") and not ns.get("extra_in_new"):
                    ttag = f"{float(st['threshold']):.1f}"
                    orphan_audits[ttag] = audit_stale_label_chunks(
                        old_store_root, st.get("new_path")
                    )
        except Exception as exc:
            still_failed.append({"sample": s, "reason": f"orphan audit error: {exc!r}"})
            continue
        if orphan_audits and all(a.get("ok") for a in orphan_audits.values()):
            orphan_accepted.append(s)

        ev = evaluate_report(report, orphan_audits=orphan_audits)
        apply_x_audit(ev, status.get("audit"))

        # keep per-store sizes and any existing t=0.1 extras
        for t in THRESHOLDS:
            old_e = (status.get("thresholds") or {}).get(t) or {}
            new_e = (ev.get("thresholds") or {}).get(t)
            if new_e is not None:
                if old_e.get("store_apparent_bytes") is not None:
                    new_e["store_apparent_bytes"] = old_e["store_apparent_bytes"]

        status["thresholds"] = ev["thresholds"]
        status["failures"] = ev["failures"]
        status["anomalies"] = ev["anomalies"]
        status["notes"] = ev["notes"]
        status["ok"] = bool(ev["ok"])
        status["n_pairs"] = 53
        status["n_thresholds"] = len(ev["thresholds"])
        status["n_obs"] = ev.get("n_obs") or sizes.get(s)
        if orphan_audits:
            status["orphan_chunk_audits"] = orphan_audits
        status["reclassified_utc"] = now_iso()
        atomic_json(sp, status)
        if ev["ok"]:
            reclassified.append(s)
        else:
            still_failed.append({"sample": s, "reason": "; ".join(ev["failures"]) or "unknown"})

    # ---- refresh shard summaries ----
    order = sorted(samples, key=lambda s: (-sizes[s], s))
    refreshed = []
    for i in range(args.nshards):
        p = os.path.join(args.reports_root, f"shard_{i}_summary.json")
        if not os.path.isfile(p):
            continue
        with open(p) as fh:
            summary = json.load(fh)
        mine = [s for j, s in enumerate(order) if j % args.nshards == i]
        ok_list, fail_list, skipped_list = [], [], []
        for s in mine:
            sp = os.path.join(per_dir, s + ".json")
            st = {}
            if os.path.isfile(sp):
                try:
                    with open(sp) as fh:
                        st = json.load(fh)
                except Exception:
                    st = {}
            if st.get("ok") is True:
                ok_list.append(s)
            else:
                fail_list.append(
                    {
                        "sample": s,
                        "reason": "; ".join(st.get("failures") or ["missing result"]),
                    }
                )
        summary["ok"] = ok_list
        summary["failed"] = fail_list
        summary["n_ok"] = len(ok_list)
        summary["n_failed"] = len(fail_list)
        summary["n_assigned"] = len(mine)
        summary["refreshed_utc"] = now_iso()
        atomic_json(p, summary)
        refreshed.append(
            {
                "shard_id": i,
                "n_assigned": len(mine),
                "n_ok": len(ok_list),
                "n_failed": len(fail_list),
            }
        )

    result = {
        "generated_utc": now_iso(),
        "n_samples": len(samples),
        "n_already_ok": len(already_ok),
        "n_reclassified_ok": len(reclassified),
        "n_still_failed": len(still_failed),
        "n_orphan_audit_accepted": len(orphan_accepted),
        "n_no_raw_report": len(no_raw),
        "reclassified_samples": reclassified,
        "still_failed": still_failed,
        "shards": refreshed,
    }
    out = os.path.join(args.reports_root, "reclassification.json")
    atomic_json(out, result)
    print(
        json.dumps(
            {
                "reclassification": out,
                "already_ok": len(already_ok),
                "reclassified_ok": len(reclassified),
                "still_failed": len(still_failed),
                "orphan_audit_accepted": len(orphan_accepted),
            },
            indent=2,
        )
    )
    return 0 if not still_failed else 1


if __name__ == "__main__":
    sys.exit(main())
