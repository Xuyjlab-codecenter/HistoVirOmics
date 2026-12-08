"""Parallel k-sweep runner for all samples (resumable).

Usage:
  python runner.py --workers 16                # all 1007 samples
  python runner.py --workers 16 --limit 5      # smoke test
  python runner.py --workers 16 --resume       # skip completed samples
"""
import os
# Must be set before numpy/scipy import: tiny BLAS ops otherwise spawn 32 threads.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'

import sys, json, time, argparse, traceback
import numpy as np
import pandas as pd
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kcore

ROOT = '/path/to/histoviriomics/slices'
BASE = '/path/to/histoviriomics/analysis/R1.3_sensitivity/k_sweep'
RES = os.path.join(BASE, 'results')
PSDIR = os.path.join(RES, 'per_sample')
PPDIR = os.path.join(RES, 'per_pair')
ERRDIR = os.path.join(RES, 'errors')
LOGDIR = os.path.join(BASE, 'logs')
FORCE = False


def _paths(sample):
    return (os.path.join(PSDIR, sample + '.csv'),
            os.path.join(PPDIR, sample + '.csv'))


def run_one(sample):
    """Process one sample; write its two CSVs. Returns a summary dict."""
    t0 = time.time()
    ps, pp = _paths(sample)
    if (not FORCE) and os.path.exists(ps) and os.path.exists(pp):
        try:
            df = pd.read_csv(ps)
            if len(df) == len(kcore.KS):
                return dict(sample=sample, status='cached', n_spots=int(df.n_spots.iloc[0]),
                            total_s=float(df.total_s.iloc[0]), seconds=0.0)
        except Exception:
            pass
    try:
        rows, prow, _ = kcore.process_sample(os.path.join(ROOT, sample), ks=kcore.KS)
        pd.DataFrame(rows).to_csv(ps, index=False)
        pd.DataFrame(prow).to_csv(pp, index=False)
        return dict(sample=sample, status='ok', n_spots=int(rows[0]['n_spots']),
                    total_s=float(rows[0]['total_s']), seconds=time.time() - t0)
    except Exception as e:
        os.makedirs(ERRDIR, exist_ok=True)
        with open(os.path.join(ERRDIR, sample + '.txt'), 'w') as f:
            f.write(traceback.format_exc())
        return dict(sample=sample, status='error', n_spots=None, total_s=None,
                    seconds=time.time() - t0, error=f'{type(e).__name__}: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--force', action='store_true', help='recompute even if outputs exist')
    ap.add_argument('--samples', type=str, default=None,
                    help='optional file with one sample name per line')
    args = ap.parse_args()
    global FORCE
    FORCE = args.force

    for d in (PSDIR, PPDIR, RES, LOGDIR):
        os.makedirs(d, exist_ok=True)

    if args.samples:
        with open(args.samples) as f:
            samples = [ln.strip() for ln in f if ln.strip()]
    else:
        samples = sorted(os.listdir(ROOT))
    if args.limit:
        samples = samples[:args.limit]

    run_id = time.strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(LOGDIR, f'run_{run_id}.log')
    manifest = dict(run_id=run_id, root=ROOT, n_samples=len(samples),
                    workers=args.workers, ks=kcore.KS, ref_k=kcore.REF_K,
                    threshold=kcore.R_THRESHOLD,
                    numpy=np.__version__, started=time.strftime('%Y-%m-%d %H:%M:%S'))
    with open(os.path.join(LOGDIR, f'manifest_{run_id}.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

    def log(msg):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'
        print(line, flush=True)
        with open(log_path, 'a') as f:
            f.write(line + '\n')

    log(f'start run {run_id}: {len(samples)} samples, {args.workers} workers, ks={kcore.KS}')
    t0 = time.time()
    results = []
    ctx = get_context('fork')
    with ctx.Pool(args.workers, maxtasksperchild=50) as pool:
        for i, rec in enumerate(pool.imap_unordered(run_one, samples, chunksize=1), 1):
            results.append(rec)
            if i % 10 == 0 or i == len(samples):
                ok = sum(r['status'] in ('ok', 'cached') for r in results)
                err = sum(r['status'] == 'error' for r in results)
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0
                eta = (len(samples) - i) / rate if rate > 0 else float('nan')
                log(f'{i}/{len(samples)} done ({ok} ok, {err} err) '
                    f'{elapsed:.0f}s elapsed, {rate:.2f} samples/s, ETA {eta:.0f}s')
    dfr = pd.DataFrame(results)
    dfr.to_csv(os.path.join(RES, f'run_results_{run_id}.csv'), index=False)
    manifest['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    manifest['wall_seconds'] = time.time() - t0
    manifest['n_ok'] = int((dfr.status != 'error').sum())
    manifest['n_error'] = int((dfr.status == 'error').sum())
    with open(os.path.join(LOGDIR, f'manifest_{run_id}.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    log(f'finished in {time.time()-t0:.1f}s: '
        f'{int((dfr.status != "error").sum())}/{len(dfr)} successful')
    if (dfr.status == 'error').any():
        log('errors: ' + ', '.join(dfr.loc[dfr.status == 'error', 'sample'].tolist()[:20]))
    print('RUN_ID', run_id)


if __name__ == '__main__':
    main()
