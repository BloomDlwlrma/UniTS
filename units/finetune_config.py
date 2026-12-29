"""Hierarchical fine-tuning configuration defaults and startup validation.

The seven fine-tuning keys are optional in config JSON files. Their defaults
live here only and are applied in ``train.py`` right after ``args = Args(**args)``
for keys absent from the JSON (an explicit ``null`` is kept as ``None``).
"""

import logging

FINETUNE_CONFIG_DEFAULTS = {
    "init_checkpoint": None,
    "freeze_mol_encoder": False,
    "freeze_rct_cent_encoder": False,
    "encoder_learning_rate": None,
    "unfreeze_epoch": None,
    "reduceonplateau_metric": "train_nll",
    "validation_name_regrex": "",
}

REDUCEONPLATEAU_METRICS = ("train_nll", "val_loss")


def apply_finetune_defaults(args):
    """Fill in fine-tuning keys that are absent from ``args``.

    Keys that are present are left untouched, including explicit ``None`` values.
    """
    for key, default in FINETUNE_CONFIG_DEFAULTS.items():
        if not hasattr(args, key):
            setattr(args, key, default)
    return args


def validate_finetune_config(args):
    """Validate the fine-tuning configuration at startup.

    Raises ``ValueError`` with a clear message for every invalid combination.
    Logs a warning when ``encoder_learning_rate`` is set while encoders are
    frozen during the initial stage (before ``unfreeze_epoch``).
    """
    metric = args.reduceonplateau_metric
    scheduler_type = str(getattr(args, "scheduler_type", "")).lower()

    # resume_from is a CLI flag (--resume_from), never a config-file key: a
    # stray key in a JSON/npy config would silently skip init_checkpoint.
    if getattr(args, "resume_from", None) is not None:
        raise ValueError(
            "resume_from must be passed on the command line (--resume_from), not in the "
            f"config file (got {args.resume_from!r})"
        )

    if metric not in REDUCEONPLATEAU_METRICS:
        raise ValueError(
            f"Invalid reduceonplateau_metric {metric!r}; expected one of "
            f"{list(REDUCEONPLATEAU_METRICS)}"
        )
    if metric == "val_loss" and scheduler_type != "reduceonplateau":
        raise ValueError(
            "reduceonplateau_metric='val_loss' requires scheduler_type='reduceonplateau', "
            f"got scheduler_type={getattr(args, 'scheduler_type', None)!r}"
        )

    validation_name_regrex = args.validation_name_regrex
    if validation_name_regrex != "" and not args.specific_test:
        raise ValueError(
            f"validation_name_regrex is set ({validation_name_regrex!r}) but "
            "specific_test is false; validation_name_regrex requires specific_test=true"
        )
    if validation_name_regrex != "" and getattr(args, "test_name_regrex", "") == "":
        raise ValueError(
            f"validation_name_regrex is set ({validation_name_regrex!r}) but "
            "test_name_regrex is empty; an explicit test file is required"
        )

    has_mol_encoder = bool(getattr(args, "use_context", False))
    has_rct_cent_encoder = bool(getattr(args, "use_rct_cent", False))

    if args.freeze_mol_encoder and not has_mol_encoder:
        raise ValueError(
            "freeze_mol_encoder is true but the model has no mol_encoder "
            "(use_context is false)"
        )
    if args.freeze_rct_cent_encoder and not has_rct_cent_encoder:
        raise ValueError(
            "freeze_rct_cent_encoder is true but the model has no rct_cent_encoder "
            "(use_rct_cent is false)"
        )

    unfreeze_epoch = args.unfreeze_epoch
    if unfreeze_epoch is not None:
        if isinstance(unfreeze_epoch, bool) or not isinstance(unfreeze_epoch, int):
            raise ValueError(
                f"unfreeze_epoch must be an integer >= 1 or null, got {unfreeze_epoch!r}"
            )
        if unfreeze_epoch < 1:
            raise ValueError(f"unfreeze_epoch must be >= 1, got {unfreeze_epoch}")
        if unfreeze_epoch > args.n_epochs:
            raise ValueError(
                f"unfreeze_epoch={unfreeze_epoch} must not exceed n_epochs={args.n_epochs}"
            )
        if not (args.freeze_mol_encoder or args.freeze_rct_cent_encoder):
            raise ValueError(
                "unfreeze_epoch is set but neither freeze_mol_encoder nor "
                "freeze_rct_cent_encoder is true; there is nothing to unfreeze"
            )
        if scheduler_type != "reduceonplateau":
            raise ValueError(
                "unfreeze_epoch is only supported with scheduler_type='reduceonplateau', "
                f"got scheduler_type={getattr(args, 'scheduler_type', None)!r}"
            )

    existing_encoders = []
    if has_mol_encoder:
        existing_encoders.append("mol_encoder")
    if has_rct_cent_encoder:
        existing_encoders.append("rct_cent_encoder")

    initially_frozen = []
    if has_mol_encoder and args.freeze_mol_encoder:
        initially_frozen.append("mol_encoder")
    if has_rct_cent_encoder and args.freeze_rct_cent_encoder:
        initially_frozen.append("rct_cent_encoder")
    initially_training = [name for name in existing_encoders if name not in initially_frozen]
    encoder_will_train = bool(initially_training) or (
        unfreeze_epoch is not None and bool(initially_frozen)
    )

    if args.encoder_learning_rate is not None and not encoder_will_train:
        raise ValueError(
            f"encoder_learning_rate is set ({args.encoder_learning_rate}) but no encoder "
            "will ever train (all existing encoders are frozen and unfreeze_epoch is null, "
            "or neither use_context nor use_rct_cent is enabled)"
        )

    if args.encoder_learning_rate is not None and initially_frozen:
        logging.warning(
            "[WARNING] encoder_learning_rate=%s is set while encoder(s) %s are frozen in "
            "the initial stage (unfreeze_epoch=%s); the encoder learning rate applies "
            "once they train",
            args.encoder_learning_rate,
            initially_frozen,
            unfreeze_epoch,
        )
