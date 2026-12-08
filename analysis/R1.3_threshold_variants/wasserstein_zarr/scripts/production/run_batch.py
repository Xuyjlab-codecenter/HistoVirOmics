#!/usr/bin/env python
"""Cohort orchestrator: run the EXPLORATORY v2 geneXprotein_wa pipeline for
all samples with a bounded number of workers, resuming completed outputs.

  * 4 workers by default (peak RSS per worker is ~1 GB with the column-
    selective gene loader; the pilot's 4.6 GB estimate assumed reading the full
    15,414-gene matrix);
  * each worker is a fresh process (run_sample.py) capped to one BLAS/numba
    thread and niced by 5, so the 4 workers do not oversubscribe the host;
  * completed four-store outputs are skipped; failures are logged and the
    batch continues;
  * state is checkpointed to reports/production/batch_state.json after every
    finished sample, so an interrupted batch can simply be re-run.

Usage:
  run_batch.py [--workers 4] [--force] [--limit N] [--samples S ...]
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

import prod_common as pc

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_SAMPLE = os.path.join(HERE, "run_sample.py")
STATE_PATH = os.path.join(pc.REPORTS, "batch_state.json")


def worker_env():
    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMBA_NUM_THREADS"):
        env[k] = "1"
    env["MPLBACKEND"] = "Agg"
    env["PYTHONHASHSEED"] = "0"
    return env


def nice_preexec():
    try:
        os.nice(5)
    except Exception:
        pass


def load_result(sample, returncode):
    p = os.path.join(pc.PER_SAMPLE_REPORTS, sample + ".json")
    try:
        with open(p) as f:
            r = json.load(f)
        if r.get("sample") != sample:
            raise ValueError("sample mismatch")
        return r
    except Exception:
        return {"sample": sample, "status": "failed" if returncode else "unknown",
                "error": "no per-sample report (returncode %s)" % returncode}


class Batch:
    def __init__(self, workers, force, limit, sample_filter):
        self.workers = workers
        self.force = force
        self.limit = limit
        self.sample_filter = sample_filter
        self.procs = {}
        self.results = {}
        self.started = time.time()
        self.stopping = False
        self.samples_all = pc.all_samples()
        if sample_filter:
            keep = set(sample_filter)
            missing = sorted(keep - set(self.samples_all))
            if missing:
                raise SystemExit("unknown samples: %s" % missing[:5])
            self.samples_all = [s for s in self.samples_all if s in keep]
        self.todo = []
        self.skipped = []
        for s in self.samples_all:
            ok, _reason = pc.is_complete(s)
            if ok and not force:
                self.skipped.append(s)
            else:
                self.todo.append(s)
        if limit:
            self.todo = self.todo[:limit]

    # -- state ---------------------------------------------------------
    def state(self, status):
        done = [s for s, r in self.results.items()]
        ok = [s for s in done if self.results[s].get("status") in ("ok", "skipped")]
        failed = [s for s in done if self.results[s].get("status") == "failed"]
        peak = max([float(self.results[s].get("peak_rss_mb") or 0) for s in done]
                   or [0.0])
        store_bytes = sum(int(self.results[s].get("store_bytes") or 0) for s in done)
        return {
            "status": status,
            "started_epoch": self.started,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started)),
            "updated_epoch": time.time(),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "wall_s": time.time() - self.started,
            "workers": self.workers,
            "n_samples": len(self.samples_all),
            "n_skipped_before_run": len(self.skipped),
            "n_todo": len(self.todo),
            "n_finished": len(done),
            "n_ok": len(ok),
            "n_failed": len(failed),
            "peak_rss_mb_observed": peak,
            "store_bytes_finished": store_bytes,
            "running": sorted(self.procs),
            "failures": [{"sample": s, "error": self.results[s].get("error")}
                         for s in failed],
            "samples": self.results,
        }

    def checkpoint(self, status="running"):
        os.makedirs(pc.REPORTS, exist_ok=True)
        pc.atomic_write_json(STATE_PATH, self.state(status))

    # -- process control ----------------------------------------------
    def launch(self, sample):
        os.makedirs(pc.LOGS, exist_ok=True)
        log_path = os.path.join(pc.LOGS, sample + ".log")
        log = open(log_path, "w")
        cmd = [sys.executable, RUN_SAMPLE, sample]
        if self.force:
            cmd.append("--force")
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=worker_env(),
            preexec_fn=nice_preexec, cwd=HERE)
        proc._log = log  # keep the handle open until the child exits
        proc._sample = sample
        proc._t0 = time.time()
        self.procs[sample] = proc

    def reap(self):
        finished = []
        for sample, proc in list(self.procs.items()):
            rc = proc.poll()
            if rc is None:
                continue
            wall = time.time() - proc._t0
            try:
                proc._log.close()
            except Exception:
                pass
            r = load_result(sample, rc)
            r["returncode"] = rc
            r["worker_wall_s"] = wall
            if rc != 0 and r.get("status") == "ok":
                r["status"] = "failed"
                r["error"] = "worker exit code %s" % rc
            self.results[sample] = r
            del self.procs[sample]
            finished.append(sample)
            print("[batch] %s %s in %.1fs (rc=%s)"
                  % (sample, r.get("status", "?").upper(), wall, rc), flush=True)
        return finished

    def run(self):
        pc.ensure_dirs()
        print("[batch] samples=%d skipped=%d todo=%d workers=%d"
              % (len(self.samples_all), len(self.skipped), len(self.todo),
                 self.workers), flush=True)
        self.checkpoint("running")

        def handle_signal(signum, _frame):
            print("[batch] signal %s: stopping" % signum, flush=True)
            self.stopping = True

        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)

        queue = list(self.todo)
        while (queue or self.procs) and not self.stopping:
            finished = self.reap()
            if finished:
                self.checkpoint("running")
            while queue and len(self.procs) < self.workers and not self.stopping:
                self.launch(queue.pop(0))
            time.sleep(1.0)

        if self.stopping:
            for proc in list(self.procs.values()):
                proc.terminate()
            deadline = time.time() + 30
            while self.procs and time.time() < deadline:
                self.reap()
                time.sleep(1.0)
            for proc in list(self.procs.values()):
                proc.kill()
            self.reap()
            self.checkpoint("interrupted")
            return 130

        self.checkpoint("completed")
        st = self.state("completed")
        print(json.dumps({k: st[k] for k in [
            "status", "wall_s", "n_samples", "n_skipped_before_run", "n_todo",
            "n_finished", "n_ok", "n_failed", "peak_rss_mb_observed",
            "store_bytes_finished"]}, indent=1), flush=True)
        if st["failures"]:
            print("[batch] FAILURES:", flush=True)
            for f in st["failures"]:
                print("  %s: %s" % (f["sample"], f["error"]), flush=True)
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--samples", nargs="*", default=None)
    args = ap.parse_args()
    b = Batch(args.workers, args.force, args.limit, args.samples)
    return b.run()


if __name__ == "__main__":
    raise SystemExit(main())
