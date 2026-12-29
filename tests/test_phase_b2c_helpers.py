"""Phase B2/C checks for resumable checkpoints and structured RMSD evaluation.

Unit-level only: the checkpoint round-trip uses a tiny torch module, and the
``is_ts`` mapping check uses the committed pilot parquet (no synthetic data).
Real-data sampling evidence lives in the Phase B2/C runs.
"""

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import calc_rmsd  # noqa: E402
from units.utils import Queue, load_resume_checkpoint  # noqa: E402


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 2)

    def forward(self, x):
        return self.linear(x)


def _make_state():
    model = _TinyModel()
    model_ema = _TinyModel()
    model_ema.load_state_dict(model.state_dict())
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="min", patience=10)
    queue = Queue()
    queue.add(3000.0)
    x = torch.randn(8, 4)
    loss = model(x).pow(2).mean()
    loss.backward()
    optim.step()
    scheduler.step(3.0)
    # EMA lags the raw model (as in train.py after a training step).
    model_ema.load_state_dict(model.state_dict())
    with torch.no_grad():
        model_ema.linear.weight.add_(0.01)
    return model, model_ema, optim, scheduler, queue


class ResumeCheckpointTests(unittest.TestCase):
    def test_roundtrip_restores_epoch_metrics_and_optimizer(self):
        model, model_ema, optim, scheduler, queue = _make_state()
        with tempfile.TemporaryDirectory() as directory:
            torch.save({
                "model": model.state_dict(),
                "model_ema": model_ema.state_dict(),
                "optim": optim.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": 4,
                "best_loss": 58.25,
                "best_rcloss": 0.0,
                "best_nll": 58.25,
                "gradnorm_queue": [3000.0, 12.5],
                "rng_state": {},
                "encoders_released": False,
                "config": {},
            }, os.path.join(directory, "last_full_model.pth"))
            fresh_model = _TinyModel()
            fresh_ema = _TinyModel()
            fresh_optim = torch.optim.AdamW(fresh_model.parameters(), lr=1e-3)
            fresh_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(fresh_optim, mode="min", patience=10)
            fresh_queue = Queue()
            start_epoch, best_loss, best_rcloss, best_nll = load_resume_checkpoint(
                directory, fresh_model, fresh_ema, fresh_optim, fresh_scheduler, fresh_queue)
            self.assertEqual(start_epoch, 5)
            self.assertAlmostEqual(best_loss, 58.25)
            self.assertAlmostEqual(best_rcloss, 0.0)
            self.assertAlmostEqual(best_nll, 58.25)
            self.assertEqual(fresh_queue.items, [3000.0, 12.5])
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, fresh_model.state_dict()[key]))
            for key, value in model_ema.state_dict().items():
                self.assertTrue(torch.equal(value, fresh_ema.state_dict()[key]))
            # The EMA copy is distinct from the raw model (not overwritten by 'model').
            self.assertFalse(torch.equal(fresh_model.linear.weight, fresh_ema.linear.weight))
            # Optimizer LR (possibly stepped by ReduceLROnPlateau) is restored.
            self.assertAlmostEqual(fresh_optim.param_groups[0]["lr"], optim.param_groups[0]["lr"])
            self.assertEqual(fresh_scheduler.last_epoch, scheduler.last_epoch)

    def test_missing_checkpoint_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            model = _TinyModel()
            with self.assertRaises(FileNotFoundError):
                load_resume_checkpoint(directory, model, _TinyModel(),
                                       torch.optim.AdamW(model.parameters()),
                                       types.SimpleNamespace(load_state_dict=lambda state: None),
                                       Queue())


class RmsdSummaryHelperTests(unittest.TestCase):
    def test_iter_records_handles_per_record_and_legacy_batch_dicts(self):
        per_record = {
            3: {"truth_xyz": np.zeros((5, 3)), "pred_xyz": np.zeros((5, 1, 5, 3)),
                "node_mask": np.ones((1, 5, 1)), "mol_atoms": np.zeros((1, 5, 1))},
            7: {"truth_xyz": np.zeros((6, 3)), "pred_xyz": np.zeros((5, 1, 6, 3)),
                "node_mask": np.ones((1, 6, 1)), "mol_atoms": np.zeros((1, 6, 1))},
        }
        records = list(calc_rmsd._iter_records(per_record))
        self.assertEqual([idx for idx, _ in records], [3, 7])
        self.assertEqual(records[1][1]["truth_xyz"].shape, (6, 3))

        legacy = {
            1: {"truth_xyz": [np.zeros((5, 3)), np.zeros((6, 3))],
                "pred_xyz": np.zeros((5, 2, 6, 3)),
                "node_mask": [np.ones((1, 6, 1)), np.ones((1, 6, 1))],
                "mol_atoms": [np.zeros((1, 6, 1)), np.zeros((1, 6, 1))]},
        }
        legacy_records = list(calc_rmsd._iter_records(legacy))
        self.assertEqual([idx for idx, _ in legacy_records], [0, 1])
        self.assertEqual(legacy_records[1][1]["truth_xyz"].shape, (6, 3))

    def test_valid_xyz_rejects_nan_and_collapsed(self):
        self.assertTrue(calc_rmsd._is_valid_xyz(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])))
        self.assertFalse(calc_rmsd._is_valid_xyz(np.array([[np.nan, 0.0, 0.0], [1.0, 0.0, 0.0]])))
        self.assertFalse(calc_rmsd._is_valid_xyz(np.zeros((4, 3))))

    def test_load_is_ts_from_committed_parquet(self):
        parquet_path = str(REPO_ROOT / "dataset" / "bh_conformer" / "pilot_full_clean" / "units_records.parquet")
        is_ts_map = calc_rmsd._load_is_ts(parquet_path, "test")
        self.assertEqual(len(is_ts_map), 472)
        self.assertEqual(sum(is_ts_map.values()), 250)
        self.assertIn(True, is_ts_map.values())
        self.assertIn(False, is_ts_map.values())

    def test_group_summary_skips_missing_top5(self):
        per_record = {
            "0": {"top1": 1.0, "top5": 0.5, "top10": 0.5, "valid_geometry": True},
            "1": {"top1": None, "top5": None, "top10": None, "valid_geometry": False},
        }
        summary = calc_rmsd._group_summary(per_record, [0, 1], {0: True, 1: False}, True)
        self.assertEqual(summary["n_records"], 1)
        self.assertEqual(summary["top1"]["mean"], 1.0)
        self.assertEqual(summary["valid_geometry_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
