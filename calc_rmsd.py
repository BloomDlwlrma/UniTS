import logging, argparse, os, json
from datetime import datetime
import numpy as np
from rdkit import Chem
from units.eval import calc_rmsd
from units.utils import setup_logger
pt = Chem.GetPeriodicTable()


def _iter_records(truth_pred_results_dict):
    """Yield ``(record_index, record_dict)`` for both per-record and legacy batch dicts.

    ``traj_sampling.py`` writes one dict per held-out record keyed by the
    0-based test record index (``truth_xyz`` is an ``(n_atoms, 3)`` array).
    Older outputs stored one dict per batch with a list of molecules; both
    forms are accepted, with legacy molecules numbered sequentially.
    """
    sequential_id = 0
    for key in sorted(truth_pred_results_dict.keys()):
        entry = truth_pred_results_dict[key]
        truth = entry['truth_xyz']
        if isinstance(truth, list):
            pred_ensemble = entry['pred_xyz']
            node_mask = entry['node_mask']
            mol_atoms = entry['mol_atoms']
            for local_idx in range(len(truth)):
                yield sequential_id, {
                    'truth_xyz': truth[local_idx],
                    'pred_xyz': pred_ensemble[:, local_idx],
                    'node_mask': node_mask[local_idx],
                    'mol_atoms': mol_atoms[local_idx],
                }
                sequential_id += 1
        else:
            yield int(key), entry
            sequential_id = max(sequential_id, int(key) + 1)


def _empty_record():
    return {
        "top1": None, "top5": None, "top10": None, "rmsd_per_repeat": [],
        "valid_repeat_rate": None, "valid_geometry": False, "is_ts": None, "n_atoms": 0,
    }


def _is_valid_xyz(xyz):
    """Geometry validity: all coordinates finite and not collapsed to one point."""
    if xyz is None:
        return False
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        return False
    return float(arr.std(axis=0).max()) > 1e-3


def _load_is_ts(parquet_path, split):
    """Return ``{record_index: is_ts}`` from the committed pilot parquet.

    The ``bh_{split}_0.npy`` files are written in parquet row order for that
    split (verified against ``symbols``), so the parquet row position equals
    the sampling record index.
    """
    if not parquet_path or not os.path.exists(parquet_path):
        return {}
    import pandas as pd
    frame = pd.read_parquet(parquet_path)
    frame = frame[frame['split'] == split].reset_index(drop=True)
    return {int(i): bool(value) for i, value in enumerate(frame['is_ts'].tolist())}


def _summary_stats(values):
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if values.size == 0:
        return {"n": 0, "mean": None, "median": None}
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
    }


def _group_summary(per_record, record_indices, is_ts_map, is_ts_value=None):
    selected = [idx for idx in record_indices
                if is_ts_value is None or is_ts_map.get(idx) == is_ts_value]
    out = {"n_records": len(selected)}
    for name in ("top1", "top5", "top10"):
        out[name] = _summary_stats([per_record.get(str(idx), {}).get(name) for idx in selected])
    valid = [per_record.get(str(idx), {}).get("valid_geometry", False) for idx in selected]
    out["valid_geometry_rate"] = float(np.mean(valid)) if valid else None
    out["n_valid_geometry"] = int(np.sum(valid)) if valid else 0
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_path", type=str, default="./sample_traj")
    parser.add_argument("--result_tag", type=str, default="traj-sample-repeat-10-transition1x_egnn-2025-12-26-01-24-57")
    parser.add_argument("--rmsd_result_path", type=str, default="./rmsd_calc")
    parser.add_argument("--timeout", type=int, default=10)
    parser.add_argument("--parquet_path", type=str,
                        default="dataset/bh_conformer/pilot_full_clean/units_records.parquet")
    parser.add_argument("--is_ts_split", type=str, default="test")
    parser.add_argument("--summary_name", type=str, default="summary.json")
    args = parser.parse_args()
    result_path = args.result_path
    rmsd_result_path = args.rmsd_result_path
    result_tag = args.result_tag
    timeout = args.timeout

    save_path = f"{rmsd_result_path}/rmsd-calc-{result_tag}-{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}"
    os.makedirs(save_path, exist_ok=True)
    setup_logger(save_path)
    logging.info(str(args))
    truth_pred_path = f"{result_path}/{result_tag}/truth_pred_traj.npy"
    if not os.path.exists(truth_pred_path):
        truth_pred_path = f"{result_path}/{result_tag}/truth_pred.npy"
    truth_pred_results_dict = np.load(truth_pred_path, allow_pickle=True).item()
    is_ts_map = _load_is_ts(args.parquet_path, args.is_ts_split)

    # Resume per-record RMSD if an earlier run stopped part way.
    per_record_path = f"{save_path}/per_record_rmsd.json"
    partial_candidates = sorted(
        f for f in os.listdir(rmsd_result_path) if f.startswith(f"rmsd-calc-{result_tag}-")
    ) if os.path.isdir(rmsd_result_path) else []
    for previous in reversed(partial_candidates[:-1]):
        candidate = os.path.join(rmsd_result_path, previous, "per_record_rmsd.json")
        if os.path.exists(candidate):
            with open(candidate, "r", encoding="utf-8") as fh:
                per_record = json.load(fh)
            logging.info(f"[INFO] Resuming RMSD from {candidate} ({len(per_record)} records)")
            break
    else:
        per_record = {}

    logging.info(result_tag)
    records = list(_iter_records(truth_pred_results_dict))
    logging.info(f"[INFO] {len(records)} held-out records to evaluate")
    total_repeats = 0
    if records:
        total_repeats = len(records[0][1]['pred_xyz'])
    logging.info(f"[INFO] repeat count: {total_repeats}")

    for record_index, record in records:
        if str(record_index) in per_record:
            continue
        truth_xyz = np.asarray(record['truth_xyz'])
        pred_xyz_ensemble = np.asarray(record['pred_xyz'])
        node_mask = record['node_mask']
        mol_atoms = record['mol_atoms']

        _node_mask = np.asarray(node_mask).reshape(-1).astype(bool)
        _truth_xyz = truth_xyz[_node_mask] if truth_xyz.shape[0] != int(_node_mask.sum()) else truth_xyz
        _mol_atoms_arr = np.asarray(mol_atoms).reshape(-1)[_node_mask]
        _mol_atoms = [pt.GetElementSymbol(int(_mol_atom)) for _mol_atom in _mol_atoms_arr]

        rmsd_batch_repeat = []
        repeat_valid = []
        for repeat_id in range(len(pred_xyz_ensemble)):
            pred_xyz = pred_xyz_ensemble[repeat_id]
            _pred_xyz = np.asarray(pred_xyz)[_node_mask]
            valid = _is_valid_xyz(_pred_xyz)
            repeat_valid.append(bool(valid))
            if not valid:
                rmsd_batch_repeat.append(np.nan)
                logging.info(f"record {record_index} repeat {repeat_id + 1} / {len(pred_xyz_ensemble)}: invalid geometry (non-finite or collapsed), skipping RMSD")
                continue
            rmsd = calc_rmsd(_mol_atoms, _truth_xyz, _pred_xyz, timeout=timeout)
            logging.info(f"record {record_index} / {len(records)} repeat {repeat_id + 1} / {len(pred_xyz_ensemble)} atom num: {len(_mol_atoms)} RMSD: {rmsd:.4f}")
            rmsd_batch_repeat.append(float(rmsd))
        rmsd_array = np.asarray(rmsd_batch_repeat, dtype=np.float64)
        finite = rmsd_array[np.isfinite(rmsd_array)]
        per_record_record = dict(_empty_record())
        per_record_record.update({
            "rmsd_per_repeat": [float(v) if np.isfinite(v) else None for v in rmsd_array],
            "valid_repeat_rate": float(np.mean(repeat_valid)) if repeat_valid else None,
            "valid_geometry": bool(repeat_valid and all(repeat_valid)),
            "is_ts": is_ts_map.get(record_index),
            "n_atoms": int(len(_mol_atoms)),
        })
        if rmsd_array.size and np.isfinite(rmsd_array[0]):
            per_record_record["top1"] = float(rmsd_array[0])
        first_five = rmsd_array[:5]
        if first_five.size and np.isfinite(first_five).any():
            per_record_record["top5"] = float(np.nanmin(first_five))
        first_ten = rmsd_array[:10]
        if first_ten.size and np.isfinite(first_ten).any():
            per_record_record["top10"] = float(np.nanmin(first_ten))
        per_record[str(record_index)] = per_record_record
        with open(per_record_path, "w", encoding="utf-8") as fh:
            json.dump(per_record, fh, indent=2)

    record_indices = [idx for idx, _ in records]
    if record_indices or per_record:
        for idx in per_record:
            if int(idx) not in record_indices:
                record_indices.append(int(idx))
    all_rmsd = np.concatenate([
        [v for v in per_record.get(str(idx), {}).get("rmsd_per_repeat", []) if v is not None]
        for idx in record_indices
    ]) if record_indices else np.asarray([])
    # Record-level summaries are computed from per-record arrays only when the
    # stored dict is complete for those records (resumed runs may add records).
    summary = {
        "schema": "bh_conformer.pilot_eval.record_summary.v1",
        "result_tag": result_tag,
        "truth_pred_path": truth_pred_path,
        "parquet_path": args.parquet_path,
        "n_records": len(record_indices),
        "repeat_count": int(total_repeats),
        "all": _group_summary(per_record, record_indices, is_ts_map),
        "overall_per_repeat": _summary_stats(all_rmsd.tolist()),
        "split_by_is_ts": {
            "is_ts_true": _group_summary(per_record, record_indices, is_ts_map, True),
            "is_ts_false": _group_summary(per_record, record_indices, is_ts_map, False),
        },
        "is_ts_source": {"parquet_path": args.parquet_path, "split": args.is_ts_split,
                          "mapped_records": int(len(is_ts_map))},
    }
    summary_path = os.path.join(save_path, args.summary_name)
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logging.info(f"[INFO] summary written to {summary_path}")
    logging.info(f"all top1: {summary['all']['top1']}, top5: {summary['all']['top5']}, top10: {summary['all']['top10']}, valid_geometry_rate: {summary['all']['valid_geometry_rate']}")
    if is_ts_map:
        logging.info(f"is_ts=True top1: {summary['split_by_is_ts']['is_ts_true']['top1']}, top5: {summary['split_by_is_ts']['is_ts_true']['top5']}")
        logging.info(f"is_ts=False top1: {summary['split_by_is_ts']['is_ts_false']['top1']}, top5: {summary['split_by_is_ts']['is_ts_false']['top5']}")


if __name__ == '__main__':
    main()
