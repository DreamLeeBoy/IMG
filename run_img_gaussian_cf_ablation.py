#!/usr/bin/env python3
"""Sequential 3x2x2 Gaussian IMG counterfactual sensitivity experiment.

Run with the IMG environment's Python. --dry-run needs no training dependencies.
All 12 jobs use the same data cache, seed and base IMG configuration.
"""
import argparse
import csv
from datetime import datetime
from itertools import product
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DELTAS = ('0.2', '0.3', '0.5')
BETAS = ('0.0', '0.9')
LAMBDAS = ('0.5', '1.0')
SUMMARY_FIELDS = (
    'index', 'cf_delta_max', 'cf_beta', 'cf_lamb', 'seed', 'suffix',
    'status', 'exit_code', 'log_path', 'checkpoint_dir', 'selection_policy',
    'split', 'epoch', 'step', 'cf_delta', 'r1i3', 'r1i5', 'r1i7', 'miou',
)


def shell_join(args):
    """Render argv for logs/dry-run, including on Python 3.6/3.7."""
    # shlex.join() was added in Python 3.8; shlex.quote predates it.
    return ' '.join(shlex.quote(arg) for arg in args)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu-idx', '--gpu_idx', default=os.environ.get('GPU_IDX', '0'))
    p.add_argument('--seed', type=int, default=515)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--chunk-size', type=int, default=3)
    p.add_argument('--python-bin', default=os.environ.get('PYTHON_BIN', sys.executable))
    p.add_argument('--checkpoint-selection', choices=('test', 'val', 'auto', 'latest'), default='test')
    p.add_argument('--model-dir', default='ckpt')
    p.add_argument('--log-root', default='logs/gaussian_cf_ablation')
    p.add_argument('--run-tag', default=None, help='unique directory/suffix tag; default timestamp + PID')
    p.add_argument('--only', type=int, choices=range(1, 13), nargs='+',
                   help='optional 1-based grid indices (default all 12)')
    p.add_argument('--dry-run', action='store_true', help='print commands; do not train or create files')
    args = p.parse_args(argv)
    if args.seed <= 0 or args.epochs <= 10 or args.batch_size <= 0 or args.chunk_size <= 0:
        p.error('seed, batch size and chunk size must be positive; epochs must exceed 10')
    if args.run_tag is None:
        args.run_tag = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + str(os.getpid())
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_tag):
        p.error('--run-tag may contain only letters, digits, underscores and hyphens')
    return args


def plan_runs(args):
    cache_suffix = 'gaussian_cf_grid_' + args.run_tag + '_seed%04d' % args.seed
    base = [args.python_bin, '-u', 'main.py', '--task', 'charades', '--mode', 'train',
            '--visual_features', 'i3d', '--gpu_idx', args.gpu_idx, '--seed', str(args.seed),
            '--epochs', str(args.epochs), '--batch_size', str(args.batch_size),
            '--w_cdl', '2.0', '--cdl_type', 'gaussian', '--gaussian_sigma', '0.3',
            '--enable_cf', '--cf_mode', 'simple', '--cf_chunk_size', str(args.chunk_size),
            '--cf_checkpoint_selection', args.checkpoint_selection,
            '--model_dir', args.model_dir, '--dataset_cache_suffix', cache_suffix]
    for index, (delta, beta, weight) in enumerate(product(DELTAS, BETAS, LAMBDAS), 1):
        if args.only is not None and index not in args.only:
            continue
        suffix = ('gaussian_cf_simple_' + args.run_tag + '_d' + delta.replace('.', 'p')
                  + '_b' + beta.replace('.', 'p') + '_l' + weight.replace('.', 'p')
                  + '_seed%04d' % args.seed)
        cmd = base + ['--cf_delta_max', delta, '--cf_beta', beta, '--cf_lamb', weight, '--suffix', suffix]
        checkpoint_dir = Path(args.model_dir) / ('IMG_charades_i3d_v_128_a_256_' + suffix) / 'model'
        yield dict(index=index, cf_delta_max=delta, cf_beta=beta, cf_lamb=weight,
                   seed=args.seed, suffix=suffix, checkpoint_dir=str(checkpoint_dir)), cmd


def selected_metrics(checkpoint_dir):
    """Use only the last *actually saved* active checkpoint's evaluation row."""
    path = checkpoint_dir / 'eval_metrics.csv'
    with path.open(newline='', encoding='utf-8') as stream:
        rows = [row for row in csv.DictReader(stream)
                if row['cf_active'] == '1' and row['checkpoint_saved'] == '1']
    if not rows:
        raise ValueError('no evaluated active checkpoint in ' + str(path))
    row = rows[-1]  # best ties are overwritten by the later checkpoint; latest uses last epoch
    checkpoint = checkpoint_dir / ('IMG_' + row['step'] + '.t7')
    if not checkpoint.is_file():
        raise ValueError('selected checkpoint missing: ' + str(checkpoint))
    return {field: row[field] for field in
            ('selection_policy', 'split', 'epoch', 'step', 'cf_delta', 'r1i3', 'r1i5', 'r1i7', 'miou')}


def main(argv=None):
    args = parse_args(argv)
    jobs = list(plan_runs(args))
    print('Grid: %d/%d jobs | seed=%d | selection=%s | run=%s' %
          (len(jobs), len(DELTAS)*len(BETAS)*len(LAMBDAS), args.seed,
           args.checkpoint_selection, args.run_tag), flush=True)
    if args.checkpoint_selection == 'test':
        print('Historical test-best protocol; these test scores are not independent validation.', flush=True)
    if args.dry_run:
        for spec, cmd in jobs:
            print('[%02d/12] %s' % (spec['index'], shell_join(cmd)))
        return 0

    output = ROOT / args.log_root / args.run_tag
    # Do not overwrite a previous run or silently reuse its checkpoints.
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env['PYTHONHASHSEED'] = str(args.seed)
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as stream, \
            (output / 'commands.txt').open('w', encoding='utf-8') as manifest:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        stream.flush()
        for spec, cmd in jobs:
            manifest.write('%02d %s\n' % (spec['index'], shell_join(cmd)))
        manifest.flush()
        for spec, cmd in jobs:
            log = output / ('%02d_%s.log' % (spec['index'], spec['suffix']))
            checkpoint_dir = ROOT / spec['checkpoint_dir']
            row = dict(spec, log_path=str(log), status='failed', exit_code='')
            print('[%02d/12] %s | log: %s' % (spec['index'], spec['suffix'], log), flush=True)
            try:
                if any(checkpoint_dir.glob('*.t7')):
                    raise ValueError('checkpoint already exists; choose a new --run-tag')
                with log.open('x', encoding='utf-8') as dest:
                    dest.write(shell_join(cmd) + '\n')
                    dest.flush()
                    completed = subprocess.run(cmd, cwd=ROOT, env=env,
                                               stdout=dest, stderr=subprocess.STDOUT, check=False)
                row['exit_code'] = completed.returncode
                if completed.returncode:
                    raise RuntimeError('training exited with code %d' % completed.returncode)
                row.update(selected_metrics(checkpoint_dir))
                row['status'] = 'completed'
                print('  selected epoch=%s, %s R1@0.7=%s, mIoU=%s' %
                      (row['epoch'], row['split'], row['r1i7'], row['miou']), flush=True)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                print('FAILED: %s; check %s' % (exc, log), file=sys.stderr, flush=True)
                writer.writerow(row)
                stream.flush()
                return 1
            writer.writerow(row)
            stream.flush()
    print('Completed %d jobs. Results: %s' % (len(jobs), output / 'summary.csv'), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
