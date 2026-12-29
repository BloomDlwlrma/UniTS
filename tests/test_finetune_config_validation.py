"""Phase A checks for hierarchical fine-tuning config defaults and startup validation.

Pure config validation only: JSON schema / backward compatibility and every
startup ``ValueError`` case. No model instantiation, no synthetic data, no
training loops (those belong to Phase B on real checkpoint + real data).
"""

import json
import logging
import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from units.finetune_config import (  # noqa: E402
    FINETUNE_CONFIG_DEFAULTS,
    apply_finetune_defaults,
    validate_finetune_config,
)

BASE_CONFIG = REPO_ROOT / "config" / "train_hiegnn_unitslib_1GPU.json"
FINETUNE_DIR = REPO_ROOT / "configs" / "2026-12-28"
FINETUNE_CONFIGS = {
    "finetune_full.json": {
        "tag": "finetune_full",
        "init_checkpoint": "units/model_path/units_hiegnn/best_full_model.pth",
        "freeze_mol_encoder": False,
        "freeze_rct_cent_encoder": False,
        "learning_rate": 0.0001,
    },
    "finetune_frozen_encoder.json": {
        "tag": "finetune_frozen_encoder",
        "init_checkpoint": "units/model_path/units_hiegnn/best_full_model.pth",
        "freeze_mol_encoder": True,
        "freeze_rct_cent_encoder": True,
        "learning_rate": 0.0001,
    },
    "finetune_scratch.json": {
        "tag": "finetune_scratch",
        "init_checkpoint": None,
        "freeze_mol_encoder": False,
        "freeze_rct_cent_encoder": False,
        "learning_rate": 0.0005,
    },
}
SHARED_FINETUNE_KEYS = {
    "dataset_path": "results/bh_conformer/pilot_full_clean",
    "name_regrex": "bh_train_0.npy",
    "validation_name_regrex": "bh_val_0.npy",
    "test_name_regrex": "bh_test_0.npy",
    "specific_test": True,
    "train_ratio": 0.9,
    "valid_ratio": 0.1,
    "dataset_type": 2,
    "link_rc": False,
    "data_enhance": False,
    "n_epochs": 100,
    "batch_size": 4,
    "reduceonplateau_metric": "val_loss",
    "rpllr_patience": 10,
    "ema_decay": 0.999,
    "seed": 42,
    "test_epochs": 1,
    "scheduler_type": "reduceonplateau",
    "encoder_learning_rate": None,
    "unfreeze_epoch": None,
}
# Base keys a finetune config is allowed to change (the locked #9 diff).
ALLOWED_BASE_DIFF_KEYS = {
    "dataset_path", "name_regrex", "test_name_regrex", "batch_size", "n_epochs",
    "learning_rate", "rpllr_patience", "tag", "train_ratio", "specific_test",
    "validation_name_regrex", "reduceonplateau_metric", "init_checkpoint",
    "freeze_mol_encoder", "freeze_rct_cent_encoder",
}


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _make_args(**overrides):
    """Build a minimal args namespace for pure config validation."""
    args = types.SimpleNamespace(
        scheduler_type="reduceonplateau",
        specific_test=False,
        validation_name_regrex="",
        test_name_regrex="",
        use_context=True,
        use_rct_cent=True,
        freeze_mol_encoder=False,
        freeze_rct_cent_encoder=False,
        encoder_learning_rate=None,
        unfreeze_epoch=None,
        reduceonplateau_metric="train_nll",
        n_epochs=10,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class ConfigSchemaTests(unittest.TestCase):
    def test_base_config_has_all_finetune_defaults_explicitly(self):
        cfg = _load_json(BASE_CONFIG)
        for key, default in FINETUNE_CONFIG_DEFAULTS.items():
            self.assertIn(key, cfg, f"base config missing {key}")
            self.assertEqual(cfg[key], default, f"base config {key} != default")

    def test_base_config_still_passes_validation(self):
        cfg = _load_json(BASE_CONFIG)
        args = types.SimpleNamespace(**cfg)
        apply_finetune_defaults(args)
        validate_finetune_config(args)

    def test_backward_compatible_defaults_for_legacy_config_without_new_keys(self):
        legacy = {"scheduler_type": "reduceonplateau", "specific_test": False,
                  "use_context": True, "use_rct_cent": True, "n_epochs": 10,
                  "test_name_regrex": ""}
        args = types.SimpleNamespace(**legacy)
        apply_finetune_defaults(args)
        for key, default in FINETUNE_CONFIG_DEFAULTS.items():
            self.assertTrue(hasattr(args, key))
            self.assertEqual(getattr(args, key), default)
        validate_finetune_config(args)

    def test_explicit_null_is_kept_as_none(self):
        args = types.SimpleNamespace(
            init_checkpoint=None, freeze_mol_encoder=False,
            freeze_rct_cent_encoder=False, encoder_learning_rate=None,
            unfreeze_epoch=None, reduceonplateau_metric="val_loss",
            validation_name_regrex="", scheduler_type="reduceonplateau",
            specific_test=False, use_context=True, use_rct_cent=True,
            n_epochs=10, test_name_regrex="",
        )
        apply_finetune_defaults(args)
        self.assertIsNone(args.init_checkpoint)
        self.assertIsNone(args.encoder_learning_rate)
        self.assertIsNone(args.unfreeze_epoch)
        self.assertEqual(args.reduceonplateau_metric, "val_loss")

    def test_three_finetune_configs_schema(self):
        base = _load_json(BASE_CONFIG)
        for filename, arm in FINETUNE_CONFIGS.items():
            path = FINETUNE_DIR / filename
            self.assertTrue(path.exists(), f"missing {path}")
            cfg = _load_json(path)
            for key in FINETUNE_CONFIG_DEFAULTS:
                self.assertIn(key, cfg, f"{filename} missing {key}")
            for key, expected in SHARED_FINETUNE_KEYS.items():
                self.assertEqual(cfg[key], expected, f"{filename}: {key}")
            for key, expected in arm.items():
                self.assertEqual(cfg[key], expected, f"{filename}: {key}")
            self.assertAlmostEqual(cfg["train_ratio"] + cfg["valid_ratio"], 1.0)
            changed = {k for k in set(base) | set(cfg) if base.get(k) != cfg.get(k)}
            self.assertEqual(changed - ALLOWED_BASE_DIFF_KEYS, set(),
                             f"{filename} changed unexpected keys: {changed - ALLOWED_BASE_DIFF_KEYS}")
            args = types.SimpleNamespace(**cfg)
            apply_finetune_defaults(args)
            validate_finetune_config(args)


class ValidationErrorTests(unittest.TestCase):
    def assertInvalid(self, **overrides):
        args = _make_args(**overrides)
        apply_finetune_defaults(args)
        with self.assertRaises(ValueError) as ctx:
            validate_finetune_config(args)
        return str(ctx.exception)

    def test_resume_from_in_config_is_rejected(self):
        msg = self.assertInvalid(resume_from="/some/run_dir")
        self.assertIn("resume_from", msg)

    def test_resume_from_none_in_config_is_allowed(self):
        args = _make_args(resume_from=None)
        validate_finetune_config(args)

    def test_bad_reduceonplateau_metric(self):
        msg = self.assertInvalid(reduceonplateau_metric="val_nll")
        self.assertIn("reduceonplateau_metric", msg)

    def test_val_loss_requires_reduceonplateau_scheduler(self):
        msg = self.assertInvalid(reduceonplateau_metric="val_loss", scheduler_type="steplr")
        self.assertIn("reduceonplateau", msg)

    def test_validation_name_regrex_requires_specific_test(self):
        msg = self.assertInvalid(validation_name_regrex="bh_val_0.npy",
                                 specific_test=False, test_name_regrex="bh_test_0.npy")
        self.assertIn("specific_test", msg)

    def test_validation_name_regrex_requires_test_name_regrex(self):
        msg = self.assertInvalid(validation_name_regrex="bh_val_0.npy",
                                 specific_test=True, test_name_regrex="")
        self.assertIn("test_name_regrex", msg)

    def test_encoder_learning_rate_with_all_encoders_frozen_forever(self):
        msg = self.assertInvalid(encoder_learning_rate=1e-4,
                                 freeze_mol_encoder=True, freeze_rct_cent_encoder=True,
                                 unfreeze_epoch=None)
        self.assertIn("encoder_learning_rate", msg)

    def test_encoder_learning_rate_without_any_encoder(self):
        msg = self.assertInvalid(encoder_learning_rate=1e-4,
                                 use_context=False, use_rct_cent=False)
        self.assertIn("encoder_learning_rate", msg)

    def test_freeze_mol_encoder_without_mol_encoder(self):
        msg = self.assertInvalid(freeze_mol_encoder=True, use_context=False,
                                 use_rct_cent=False)
        self.assertIn("freeze_mol_encoder", msg)

    def test_freeze_rct_cent_encoder_without_rct_cent_encoder(self):
        msg = self.assertInvalid(freeze_rct_cent_encoder=True, use_context=True,
                                 use_rct_cent=False)
        self.assertIn("freeze_rct_cent_encoder", msg)

    def test_unfreeze_epoch_without_any_freeze(self):
        msg = self.assertInvalid(unfreeze_epoch=1,
                                 freeze_mol_encoder=False, freeze_rct_cent_encoder=False)
        self.assertIn("unfreeze_epoch", msg)

    def test_unfreeze_epoch_rejects_bool(self):
        for bad in (True, False):
            msg = self.assertInvalid(unfreeze_epoch=bad, freeze_mol_encoder=True)
            self.assertIn("unfreeze_epoch", msg)

    def test_unfreeze_epoch_rejects_non_int(self):
        for bad in (1.0, 1.5, "1"):
            msg = self.assertInvalid(unfreeze_epoch=bad, freeze_mol_encoder=True)
            self.assertIn("unfreeze_epoch", msg)

    def test_unfreeze_epoch_must_be_at_least_one(self):
        for bad in (0, -1):
            msg = self.assertInvalid(unfreeze_epoch=bad, freeze_mol_encoder=True,
                                     n_epochs=10)
            self.assertIn("unfreeze_epoch", msg)

    def test_unfreeze_epoch_must_not_exceed_n_epochs(self):
        msg = self.assertInvalid(unfreeze_epoch=11, freeze_mol_encoder=True,
                                 n_epochs=10)
        self.assertIn("n_epochs", msg)

    def test_unfreeze_epoch_requires_reduceonplateau_scheduler(self):
        msg = self.assertInvalid(unfreeze_epoch=1, freeze_mol_encoder=True,
                                 scheduler_type="steplr")
        self.assertIn("reduceonplateau", msg)

    def test_unfreeze_epoch_valid_with_reduceonplateau(self):
        args = _make_args(unfreeze_epoch=1, freeze_mol_encoder=True,
                          scheduler_type="reduceonplateau")
        validate_finetune_config(args)

    def test_encoder_learning_rate_valid_when_encoder_trains(self):
        args = _make_args(encoder_learning_rate=1e-4)
        validate_finetune_config(args)

    def test_encoder_learning_rate_valid_with_unfreeze(self):
        args = _make_args(encoder_learning_rate=1e-4, unfreeze_epoch=2,
                          freeze_mol_encoder=True, freeze_rct_cent_encoder=True,
                          n_epochs=10)
        validate_finetune_config(args)

    def test_warning_when_encoder_learning_rate_set_with_frozen_initial_stage(self):
        args = _make_args(encoder_learning_rate=1e-4, unfreeze_epoch=2,
                          freeze_mol_encoder=True, freeze_rct_cent_encoder=True,
                          n_epochs=10)
        with self.assertLogs(level="WARNING") as cm:
            validate_finetune_config(args)
        self.assertTrue(any("encoder_learning_rate" in line for line in cm.output))

    def test_no_warning_when_encoders_train_from_start(self):
        args = _make_args(encoder_learning_rate=1e-4)
        with self.assertNoLogs(level="WARNING"):
            validate_finetune_config(args)


if __name__ == "__main__":
    unittest.main()
