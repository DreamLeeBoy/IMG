"""Pure-Python validation of simplified config, schedule and 12-run protocol."""
import csv
from itertools import product
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import contextlib
import io
import shlex

from util.cf_config import configure_counterfactual, counterfactual_objective
from warm_up import counterfactual_delta
import run_img_gaussian_cf_ablation as grid
from run_img_gaussian_cf_ablation import (
    DELTAS, BETAS, LAMBDAS, parse_args, plan_runs, selected_metrics,
)


def config(**overrides):
    base = dict(enable_cf=True, cf_mode='simple', cf_inference='auto', cf_delta_max=None,
                cf_beta=0.9, cf_lamb=None, cf_chunk_size=3, mode='train', epochs=100)
    base.update(overrides)
    return SimpleNamespace(**base)


class SimpleConfigTests(unittest.TestCase):
    def test_default_objective_and_schedule(self):
        cfg = config()
        configure_counterfactual(cfg)
        self.assertEqual((cfg.cf_delta_max, cfg.cf_beta, cfg.cf_lamb), (0.3, .9, 1.0))
        self.assertEqual((cfg.cf_start_epoch, cfg.cf_ramp_epochs), (10, 0))
        self.assertEqual((cfg.cf_eval_lamb, cfg.cf_margin, cfg.cf_l1), (0, 0, 0))
        configure_counterfactual(cfg)  # persisted checkpoint config is idempotent
        self.assertEqual(counterfactual_objective(cfg, dict(parameter_loss=2, refine_loss=3)), 5)
        cfg.cf_lamb = .5
        self.assertEqual(counterfactual_objective(cfg, dict(parameter_loss=2, refine_loss=3)), 2.5)
        radius = lambda e: counterfactual_delta(e, cfg.cf_start_epoch, cfg.cf_beta,
                                                cfg.cf_delta_max, cfg.cf_ramp_epochs)
        self.assertEqual(radius(9), 0)
        self.assertAlmostEqual(radius(10), .03)
        self.assertGreater(radius(30), radius(29))
        self.assertGreater(radius(99), .2999)
        self.assertLessEqual(radius(99), .3)
        self.assertAlmostEqual(counterfactual_delta(10, 10, 0, .3, 0), .3)

    def test_reject_incompatible_options(self):
        for kwargs in (dict(cf_ramp_epochs=20), dict(cf_start_epoch=20),
                       dict(cf_margin=.1), dict(cf_eval_lamb=1), dict(cf_l1=.1),
                       dict(cf_refine_lamb=.5), dict(cf_inference='search'),
                       dict(cf_lamb=0), dict(cf_lamb=float('nan')), dict(epochs=10),
                       dict(cf_beta=1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                configure_counterfactual(config(**kwargs))

    def test_legacy_defaults_and_objective(self):
        for mode in ('learned', 'search'):
            cfg = config(cf_mode=mode)
            configure_counterfactual(cfg)
            self.assertEqual((cfg.cf_delta_max, cfg.cf_ramp_epochs, cfg.cf_eval_lamb), (.5, 20, 1))
            self.assertEqual(counterfactual_objective(cfg, dict(parameter_loss=2, refine_loss=3,
                                                               evaluator_loss=4)), 9)
            with self.assertRaises(ValueError):
                configure_counterfactual(config(cf_mode=mode, cf_lamb=1))


class GridTests(unittest.TestCase):
    def test_shell_join_without_python38_api(self):
        # The executable path and argument strings may contain spaces or quotes.
        argv = ['/path with spaces/python', '-u', 'main.py', "a'b", '', '$HOME', '中文']
        with patch.object(grid.shlex, 'join', None, create=True):
            self.assertEqual(shlex.split(grid.shell_join(argv)), argv)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(grid.main(['--dry-run', '--run-tag', 'py37']), 0)
            self.assertEqual(sum(line.startswith('[') for line in output.getvalue().splitlines()), 12)

    def test_exact_grid_and_shared_data(self):
        args = parse_args(['--dry-run', '--run-tag', 'unit', '--gpu-idx', '0'])
        jobs = list(plan_runs(args))
        self.assertEqual(len(jobs), 12)
        self.assertEqual({(s['cf_delta_max'], s['cf_beta'], s['cf_lamb']) for s, _ in jobs},
                         set(product(DELTAS, BETAS, LAMBDAS)))
        self.assertEqual(len({s['suffix'] for s, _ in jobs}), 12)
        caches = set()
        for spec, cmd in jobs:
            for key in ('cf_delta_max', 'cf_beta', 'cf_lamb', 'suffix'):
                self.assertEqual(cmd[cmd.index('--'+key)+1], spec[key])
            self.assertEqual(cmd[cmd.index('--cf_mode')+1], 'simple')
            self.assertEqual(cmd[cmd.index('--seed')+1], '515')
            caches.add(cmd[cmd.index('--dataset_cache_suffix')+1])
            self.assertNotIn('--cf_eval_lamb', cmd)
            self.assertNotIn('--cf_ramp_epochs', cmd)
        self.assertEqual(len(caches), 1)
        subset = list(plan_runs(parse_args(['--dry-run', '--only', '3', '12', '--run-tag', 'unit'])))
        self.assertEqual([s['index'] for s, _ in subset], [3, 12])

    def test_runner_sequential_smoke_with_mock_subprocess(self):
        # No GPU/dataset: simulate a successful training process writing the
        # exact evaluation schema; check the runner itself for all 12 jobs.
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            def fake_run(cmd, **kwargs):
                suffix = cmd[cmd.index('--suffix')+1]
                directory = root / 'ckpt' / ('IMG_charades_i3d_v_128_a_256_' + suffix) / 'model'
                directory.mkdir(parents=True)
                (directory/'IMG_110.t7').touch()
                (directory/'eval_metrics.csv').write_text(
                    'epoch,step,split,r1i3,r1i5,r1i7,miou,cf_active,cf_delta,checkpoint_saved,selection_policy\n'
                    '11,110,test,1,2,3,4,1,0.3,1,best\n')
                return SimpleNamespace(returncode=0)
            with patch.object(grid.shlex, 'join', None, create=True), patch.object(grid, 'ROOT', root), patch.object(grid.subprocess, 'run', side_effect=fake_run) as runner, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(grid.main(['--run-tag','test']), 0)
            self.assertEqual(runner.call_count, 12)
            output = root/'logs'/'gaussian_cf_ablation'/'test'
            with (output/'summary.csv').open(newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 12)
            self.assertTrue(all(r['status'] == 'completed' for r in rows))
            self.assertEqual(len(list(output.glob('*.log'))), 12)
            self.assertEqual(len((output/'commands.txt').read_text().splitlines()), 12)

    def test_summary_uses_saved_checkpoint_not_highest_unselected_score(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            directory = Path(tmp)
            fields = ['epoch','step','split','r1i3','r1i5','r1i7','miou','cf_active',
                      'cf_delta','checkpoint_saved','selection_policy']
            with (directory/'eval_metrics.csv').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(fields)
                writer.writerows([
                    (10, 100, 'test', 80, 70, 60, 55, 0, 0, 0, 'best'),
                    (11, 110, 'test', 80, 70, 50, 45, 1, .03, 1, 'best'),
                    (12, 120, 'test', 90, 80, 50, 46, 1, .057, 1, 'best'),
                    (13, 130, 'test', 90, 80, 49, 47, 1, .08, 0, 'best'),
                ])
            (directory/'IMG_120.t7').touch()
            selected = selected_metrics(directory)
            self.assertEqual((selected['step'], selected['epoch'], selected['r1i7']), ('120','12','50'))
            (directory/'IMG_120.t7').unlink()
            with self.assertRaises(ValueError):
                selected_metrics(directory)


if __name__ == '__main__':
    unittest.main()
