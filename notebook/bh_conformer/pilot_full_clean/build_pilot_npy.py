"""Deterministic builder for the bh_conformer pilot .npy dataset (UniTS #8).

Reads the staged parquet::

    dataset/bh_conformer/pilot_full_clean/units_records.parquet

and writes the three MultiDatasetV2-compatible split files::

    results/bh_conformer/pilot_full_clean/bh_train_0.npy
    results/bh_conformer/pilot_full_clean/bh_val_0.npy
    results/bh_conformer/pilot_full_clean/bh_test_0.npy

plus ``manifest.json`` and ``verify_report.json`` in the same results directory.

Builder rules (single source of truth; locked in #6)
---------------------------------------------------
* ``rdmol``: start from ``units_smiles`` parsed with ``removeHs=False``
  (staged atom order, no dative), then add every Pd ``DATIVE`` bond from
  ``Chem.AddHs(Chem.MolFromSmiles(smiles))`` mapped into staged order via
  ``smiles_to_input_order``. For ``DEP-TS-*`` records the base partner fragment
  already sits at ``partner_atom_range`` in the staged layout; the builder
  validates that range against ``symbols`` and never hardcodes partner SMILES
  or relies on trailing-atom conventions.
* ``edge_attr`` stays 5 columns; all Pd ``DATIVE`` bonds map to bond-type
  index 4 (``BOND_TYPE_LST`` index of ``DATIVE``).
* ``template == "L"``: ``reactive_atoms`` in the tuple is 20 x ``-1`` (the
  parquet column is left untouched).
* ``reactive_atom_indexes`` from the staged parquet is authoritative.
* ``MultiDatasetV2``-compatible tuple (same as ``units/data.py``)::

      [mol_atoms, mol_coords, x_edge_index_attr, rdmol, blk_idxs, reactive_atoms]

  with ``x_edge_index_attr = [node_attr, edge_index, edge_attr, atom_mass,
  new_edge_index (2,0), new_edge_attr (0,5)]`` — ``link_rc=False``,
  ``data_enhance=False``.
* ``generate_rc_geometry_indices(max_bond_num=25, max_angle_num=25)`` unchanged
  (k=7 cap: 10 of 35 angle triplets dropped for 1,121 records).
* ``blk_idxs`` groups the fragments of the rebuilt (DATIVE-aware) graph, so a
  Pd complex is one connected fragment (the upstream dative-stripped
  ``n_fragments`` remains provenance only).

All paths are repo-relative and derived from ``--repo-root`` (default: the
repository root this script lives in). No personal or host-specific path is
hardcoded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_or_abs(path: Path, repo_root: Path) -> str:
    """Repo-relative POSIX path when inside repo_root, else the path string."""
    path = Path(path).resolve()
    repo_root = Path(repo_root).resolve()
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return path.as_posix()


def _parse_units(units_smiles: str):
    from rdkit import Chem

    ps = Chem.SmilesParserParams()
    ps.removeHs = False
    ps.sanitize = True
    mol = Chem.MolFromSmiles(units_smiles, ps)
    if mol is None:
        raise ValueError(f"Failed to parse units_smiles: {units_smiles[:80]}")
    return mol


def build_record(row: dict[str, Any]):
    """Build one MultiDatasetV2-compatible tuple from a staged parquet row.

    Returns ``(record, stats)``.
    """
    from rdkit import Chem
    from rdkit.Chem import rdmolops

    symbols = list(row["symbols"])
    n_atoms = int(row["n_atoms"])
    if len(symbols) != n_atoms:
        raise AssertionError(f"{row['conformer_id']}: len(symbols) != n_atoms")

    full = _parse_units(str(row["units_smiles"]))
    if full.GetNumAtoms() != n_atoms:
        raise AssertionError(
            f"{row['conformer_id']}: units_smiles atoms {full.GetNumAtoms()} != n_atoms {n_atoms}"
        )
    if [a.GetSymbol() for a in full.GetAtoms()] != symbols:
        raise AssertionError(
            f"{row['conformer_id']}: units_smiles symbol order != parquet symbols"
        )

    # ``smiles_to_input_order`` is the upstream ``_smilesAtomOutputOrder``:
    # orig_to_staged[i] = staged (parquet / units_smiles) position of AddHs
    # atom i. For DEP-TS records the map covers only the AddHs atom block and
    # the partner fragment occupies ``partner_atom_range``; for every other
    # record it is a complete permutation of the staged atoms.
    orig_to_staged = [int(x) for x in row["smiles_to_input_order"]]
    partner_range = row["partner_atom_range"]

    addhs = Chem.AddHs(Chem.MolFromSmiles(str(row["smiles"])))
    if len(orig_to_staged) != addhs.GetNumAtoms():
        raise AssertionError(
            f"{row['conformer_id']}: len(smiles_to_input_order) {len(orig_to_staged)} != "
            f"AddHs atoms {addhs.GetNumAtoms()}"
        )
    if len(set(orig_to_staged)) != len(orig_to_staged):
        raise AssertionError(f"{row['conformer_id']}: duplicate staged index in smiles_to_input_order")

    # Validate the staging layout: the AddHs atom block covers its staged
    # atoms; the staged atoms NOT covered must be exactly partner_atom_range.
    staged_covered = set(orig_to_staged)
    uncovered = set(range(n_atoms)) - staged_covered
    if partner_range is None:
        if uncovered:
            raise AssertionError(
                f"{row['conformer_id']}: partner_atom_range is null but {len(uncovered)} staged atoms are unmapped"
            )
    else:
        start, end = int(partner_range[0]), int(partner_range[1])
        if not (0 <= start < end <= n_atoms):
            raise AssertionError(f"{row['conformer_id']}: invalid partner_atom_range {partner_range}")
        if uncovered != set(range(start, end)):
            raise AssertionError(
                f"{row['conformer_id']}: staged atoms outside smiles_to_input_order != partner_atom_range"
            )
        # The partner block must be a whole connected fragment of the staged graph.
        frags = rdmolops.GetMolFrags(full, asMols=False)
        block = set(range(start, end))
        if not any(set(f) == block for f in frags):
            raise AssertionError(
                f"{row['conformer_id']}: partner_atom_range {partner_range} is not a connected fragment"
            )
        # Validate partner range against symbols: require heavy atoms only from
        # the organic element set (never a trailing-fragment assumption).
        got = symbols[start:end]
        if not got or all(s == "H" for s in got):
            raise AssertionError(f"{row['conformer_id']}: partner range has no heavy atoms")
        for s in got:
            if s not in ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H", "Si", "B"):
                raise AssertionError(f"{row['conformer_id']}: unexpected partner element {s}")

    # Add the Pd DATIVE bonds from AddHs(smiles). `smiles_to_input_order` is
    # the upstream `_smilesAtomOutputOrder`: `orig_to_staged[i]` == staged
    # position of pre-layout AddHs atom i (forward map; the staged graph places
    # AddHs atom i at position orig_to_staged[i]).
    rw = Chem.RWMol(full)
    n_dative = 0
    for b in addhs.GetBonds():
        if b.GetBondType() != Chem.BondType.DATIVE:
            continue
        a1 = orig_to_staged[b.GetBeginAtomIdx()]
        a2 = orig_to_staged[b.GetEndAtomIdx()]
        if rw.GetBondBetweenAtoms(a1, a2) is not None:
            raise AssertionError(
                f"{row['conformer_id']}: dative bond ({a1},{a2}) already exists as covalent"
            )
        rw.AddBond(a1, a2, Chem.BondType.DATIVE)
        nb = rw.GetBondBetweenAtoms(a1, a2)
        nb.SetBondDir(b.GetBondDir())
        nb.SetStereo(b.GetStereo())
        n_dative += 1

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    # Assign stereochemistry from the parsed graph; keep ring info initialized.
    Chem.FastFindRings(mol)

    has_pd = "Pd" in symbols
    if has_pd != (n_dative > 0):
        raise AssertionError(
            f"{row['conformer_id']}: Pd present={has_pd} but rebuilt DATIVE bonds={n_dative}"
        )

    # mol2graphinfo computes node/edge features, bond type index of DATIVE == 4.
    from units.data import mol2graphinfo

    node_attr, edge_index, edge_attr, atom_mass = mol2graphinfo(
        mol, chrg=int(row["charge"]), multi=int(row["multiplicity"])
    )

    # Sanity: dative bond rows must carry bond_type index 4.
    from units.data import BOND_TYPE_LST

    dative_idx = BOND_TYPE_LST.index(Chem.BondType.DATIVE)
    if dative_idx != 4:
        raise AssertionError(f"DATIVE bond-type index changed: {dative_idx}")
    if n_dative > 0 and not bool((edge_attr[:, 0] == dative_idx).any()):
        raise AssertionError(f"{row['conformer_id']}: DATIVE rows missing from edge_attr")

    new_edge_index = torch_empty((2, 0), dtype=None)
    new_edge_attr = torch_empty((0, 5), dtype=None)
    x_edge_index_attr = [
        node_attr,
        edge_index,
        edge_attr,
        atom_mass,
        new_edge_index,
        new_edge_attr,
    ]

    mol_atoms = symbols
    mol_coords = np.asarray(row["coords"], dtype=np.float32)
    if mol_coords.shape != (n_atoms, 3):
        raise AssertionError(
            f"{row['conformer_id']}: coords shape {mol_coords.shape} != ({n_atoms}, 3)"
        )
    if not np.isfinite(mol_coords).all():
        raise AssertionError(f"{row['conformer_id']}: non-finite coordinates")

    # ``blk_idxs`` groups the connected fragments of the rebuilt graph. The
    # rebuilt graph includes Pd DATIVE bonds, so Pd-containing complexes are one
    # connected fragment (unlike the dative-stripped upstream ``n_fragments``
    # export column).
    blk_idxs = tuple(tuple(int(i) for i in f) for f in rdmolops.GetMolFrags(mol))
    covered = sorted(i for f in blk_idxs for i in f)
    if covered != list(range(n_atoms)):
        raise AssertionError(f"{row['conformer_id']}: blk_idxs do not cover all atoms")
    if len(blk_idxs) > int(row["n_fragments"]):
        raise AssertionError(
            f"{row['conformer_id']}: dative-aware fragments {len(blk_idxs)} > n_fragments {row['n_fragments']}"
        )

    if str(row["template"]) == "L":
        reactive_atoms = [-1] * 20
    else:
        reactive_atoms = [int(x) for x in row["reactive_atom_indexes"]]
        for x in reactive_atoms:
            if not (0 <= x < n_atoms):
                raise AssertionError(
                    f"{row['conformer_id']}: reactive atom {x} out of range [0,{n_atoms})"
                )

    record = [mol_atoms, mol_coords, x_edge_index_attr, mol, blk_idxs, reactive_atoms]
    stats = {
        "n_atoms": n_atoms,
        "n_bonds_dative": n_dative,
        "n_fragments": len(blk_idxs),
        "partner_atom_range": [int(partner_range[0]), int(partner_range[1])] if partner_range else None,
        "template": str(row["template"]),
    }
    return record, stats


def torch_empty(shape, dtype=None):
    import torch

    return torch.empty(*shape, dtype=dtype or torch.long)


def expected_rc(record: list[Any]):
    """Compute expected rc_bond_indices / rc_angle_indices for a record."""
    import torch
    from units.data import generate_rc_geometry_indices

    reactive_atoms = torch.tensor([record[5]], dtype=torch.long)
    return generate_rc_geometry_indices(reactive_atoms)


def build_all(
    staged_parquet: Path,
    results_dir: Path,
    repo_root: Path,
    make_manifest: bool = True,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    rows = pq.read_table(staged_parquet).to_pylist()
    n_rows = len(rows)

    splits = {"train": [], "val": [], "test": []}
    per_record_stats: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        split = str(row["split"])
        if split not in splits:
            raise AssertionError(f"{row['conformer_id']}: unknown split {split!r}")
        record, stats = build_record(row)
        splits[split].append(record)
        per_record_stats.append(
            {
                "conformer_id": str(row["conformer_id"]),
                "split": split,
                "ts_class": str(row["ts_class"]),
                **stats,
            }
        )
        if (i + 1) % 500 == 0 or i + 1 == n_rows:
            print(f"[build] built {i + 1}/{n_rows}", flush=True)

    results_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, dict[str, Any]] = {}
    for split in ("train", "val", "test"):
        out_path = results_dir / f"bh_{split}_0.npy"
        arr = np.empty(len(splits[split]), dtype=object)
        for j, rec in enumerate(splits[split]):
            arr[j] = rec
        np.save(out_path, arr, allow_pickle=True)
        outputs[split] = {
            "path": rel_or_abs(out_path, repo_root),
            "file": out_path.name,
            "sha256": sha256_file(out_path),
            "bytes": out_path.stat().st_size,
            "n_records": len(splits[split]),
        }

    # rc-geometry checks: builder expectation vs. rc tensors that MultiDatasetV2
    # will derive from the tuple's reactive_atoms.
    k7_records = 0
    k7_angle_dropped = 0
    rc_checks = {"n_checked": 0, "n_failed": 0}
    for rec in [r for split in ("train", "val", "test") for r in splits[split]]:
        rc_bond, rc_angle = expected_rc(rec)
        rc_checks["n_checked"] += 1
        if len(rec[0]) != rec[2][0].shape[0]:
            rc_checks["n_failed"] += 1
        reactive = [int(x) for x in rec[5] if int(x) >= 0]
        if len(reactive) == 7:
            k7_records += 1
        # generate_rc_geometry_indices fills the valid combinations of
        # reactive atoms in fixed-shape (25,2)/(25,3) buffers (rest stays -1).
        # For k=7 it fills 25 of C(7,3)=35 angle triplets (10 dropped).
        expected_bonds = min(len(reactive) * (len(reactive) - 1) // 2, 25)
        expected_angles = min(
            len(reactive) * (len(reactive) - 1) * (len(reactive) - 2) // 6, 25
        ) if len(reactive) >= 3 else 0
        if int(rc_bond.shape[0]) != 25 or int(rc_angle.shape[0]) != 25:
            rc_checks["n_failed"] += 1
        n_bonds_filled = int((rc_bond >= 0).all(dim=1).sum().item())
        n_angles_filled = int((rc_angle >= 0).all(dim=1).sum().item())
        if n_bonds_filled != expected_bonds:
            rc_checks["n_failed"] += 1
        if n_angles_filled != expected_angles:
            rc_checks["n_failed"] += 1
        if len(reactive) == 7:
            k7_angle_dropped += 35 - n_angles_filled
    if rc_checks["n_failed"] != 0:
        raise AssertionError(f"rc geometry check failures: {rc_checks}")

    if make_manifest:
        manifest = {
            "schema": "bh_conformer.pilot_full_clean.results.v1",
            "source_parquet": {
                "path": rel_or_abs(staged_parquet, repo_root),
                "sha256": sha256_file(staged_parquet),
                "rows": n_rows,
                "split_counts": {k: len(v) for k, v in splits.items()},
            },
            "builder": {
                "script": "notebook/bh_conformer/pilot_full_clean/build_pilot_npy.py",
                "link_rc": False,
                "data_enhance": False,
                "rules": {
                    "mol_rebuild": "units_smiles (removeHs=False) + DATIVE bonds from AddHs(MolFromSmiles(smiles)) mapped via smiles_to_input_order; DEP-TS partner fragment from partner_atom_range validated against symbols",
                    "template_L_reactive_atoms": "20 x -1 in the .npy tuple; parquet reactive_atom_indexes unchanged",
                    "reactive_atom_indexes": "authoritative from staged parquet (non-L records)",
                    "rc_geometry": "generate_rc_geometry_indices(max_bond_num=25, max_angle_num=25) unchanged",
                    "k7_cap": {
                        "records_with_k7": k7_records,
                        "angle_triplets_per_k7_record": 35,
                        "angle_cap": 25,
                        "dropped_per_k7_record": 10,
                        "note": "known pilot limitation from #6 Q5",
                    },
                    "bond_type_columns": 5,
                    "pd_dative_bond_type_index": 4,
                },
            },
            "outputs": outputs,
            "total_records": sum(len(v) for v in splits.values()),
        }
        (results_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8"
        )

    summary = {
        "n_rows": n_rows,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "outputs": outputs,
        "per_record_stats": per_record_stats,
        "k7_records": k7_records,
        "k7_angle_dropped": k7_angle_dropped,
        "rc_checks": rc_checks,
        "records": splits,
    }
    return summary


def peak_rss_mb() -> float:
    """Peak resident set size in MiB (Linux ru_maxrss is KiB)."""
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _records_equal(rec_a, rec_b, split: str, idx: int) -> None:
    """Assert an on-disk record equals the in-memory builder expectation."""
    import torch
    from rdkit import Chem

    a_atoms, a_coords, a_xe, a_mol, a_blk, a_rxn = rec_a
    b_atoms, b_coords, b_xe, b_mol, b_blk, b_rxn = rec_b
    if list(a_atoms) != list(b_atoms):
        raise AssertionError(f"{split}[{idx}] mol_atoms mismatch")
    if not np.array_equal(np.asarray(a_coords), np.asarray(b_coords)):
        raise AssertionError(f"{split}[{idx}] mol_coords mismatch")
    for k, (ta, tb) in enumerate(zip(a_xe, b_xe)):
        if not torch.equal(ta, tb):
            raise AssertionError(f"{split}[{idx}] x_edge_index_attr[{k}] mismatch")
    if tuple(a_blk) != tuple(b_blk):
        raise AssertionError(f"{split}[{idx}] blk_idxs mismatch")
    if [int(x) for x in a_rxn] != [int(x) for x in b_rxn]:
        raise AssertionError(f"{split}[{idx}] reactive_atoms mismatch")
    if a_mol.GetNumAtoms() != b_mol.GetNumAtoms():
        raise AssertionError(f"{split}[{idx}] rdmol atoms mismatch")
    a_bonds = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondType(), b.IsInRing(), b.GetIsConjugated())
        for b in a_mol.GetBonds()
    ]
    b_bonds = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondType(), b.IsInRing(), b.GetIsConjugated())
        for b in b_mol.GetBonds()
    ]
    if a_bonds != b_bonds:
        raise AssertionError(f"{split}[{idx}] rdmol bonds mismatch")
    a_syms = [a.GetSymbol() for a in a_mol.GetAtoms()]
    b_syms = [b.GetSymbol() for b in b_mol.GetAtoms()]
    if a_syms != b_syms:
        raise AssertionError(f"{split}[{idx}] rdmol symbols mismatch")


def verify_npy_files(results_dir: Path, repo_root: Path, expected_records=None) -> dict[str, Any]:
    """Verify on-disk .npy files record-by-record.

    When ``expected_records`` (``{split: [record, ...]}``) is given, also assert
    each on-disk record equals the in-memory builder output exactly.
    """
    from rdkit import Chem

    report: dict[str, Any] = {"splits": {}, "checks": {}, "all_passed": True}

    expected_counts = {"train": 3092, "val": 553, "test": 472}
    total_records = 0
    n_dative_records = 0
    n_l_records = 0
    n_nonfinite = 0
    total_atoms = 0
    total_edges = 0
    n_builder_compared = 0

    for split in ("train", "val", "test"):
        arr = np.load(results_dir / f"bh_{split}_0.npy", allow_pickle=True)
        # np.save of a 1-D object array of 6-element lists (matches the
        # MultiDatasetV2 loader: iterating gives the 6-tuples directly).
        if arr.shape != (expected_counts[split],) or arr.ndim != 1 or arr.dtype != object:
            raise AssertionError(f"bh_{split}_0.npy shape {arr.shape} dtype {arr.dtype}")
        if expected_records is not None:
            exp = expected_records[split]
            if len(exp) != arr.shape[0]:
                raise AssertionError(f"{split}: builder records {len(exp)} != npy {arr.shape[0]}")
        per_split = {
            "n_records": int(arr.shape[0]),
            "n_atoms_total": 0,
            "n_edges_total": 0,
            "n_with_dative": 0,
            "n_template_L": 0,
            "x_feat_dims": [],
            "edge_attr_dims": [],
        }
        for j in range(arr.shape[0]):
            rec = arr[j]
            if expected_records is not None:
                _records_equal(rec, expected_records[split][j], split, j)
                n_builder_compared += 1
            mol_atoms, mol_coords, xe, mol, blk_idxs, reactive_atoms = rec
            n_atoms = len(mol_atoms)
            per_split["n_atoms_total"] += n_atoms
            if isinstance(mol_coords, np.ndarray):
                if mol_coords.shape != (n_atoms, 3) or mol_coords.dtype != np.float32:
                    raise AssertionError(f"{split}[{j}] coords shape/dtype")
                if not np.isfinite(mol_coords).all():
                    n_nonfinite += 1
            else:
                raise AssertionError(f"{split}[{j}] coords not ndarray")
            node_attr, edge_index, edge_attr, atom_mass, ne, na = xe
            if tuple(node_attr.shape) != (n_atoms, 10):
                raise AssertionError(f"{split}[{j}] node_attr {tuple(node_attr.shape)}")
            if tuple(edge_attr.shape[1:]) != (5,):
                raise AssertionError(f"{split}[{j}] edge_attr cols {tuple(edge_attr.shape)}")
            if tuple(ne.shape) != (2, 0) or tuple(na.shape) != (0, 5):
                raise AssertionError(f"{split}[{j}] link_rc tensors not empty")
            if int(edge_index.shape[1]) != int(edge_attr.shape[0]):
                raise AssertionError(f"{split}[{j}] edge_index/edge_attr mismatch")
            if tuple(atom_mass.shape) != (n_atoms,):
                raise AssertionError(f"{split}[{j}] atom_mass shape")
            # mol is RDKit Mol with proper atoms/bonds
            if not isinstance(mol, Chem.Mol):
                raise AssertionError(f"{split}[{j}] rdmol type {type(mol)}")
            if mol.GetNumAtoms() != n_atoms:
                raise AssertionError(f"{split}[{j}] rdmol atoms {mol.GetNumAtoms()} != {n_atoms}")
            # dative bonds present in edge_attr (col 0 == 4) and rdmol
            mol_dative = sum(
                1 for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.DATIVE
            )
            ea_dative = int((edge_attr[:, 0] == 4).sum()) // 2
            if mol_dative != ea_dative:
                raise AssertionError(
                    f"{split}[{j}] dative count mol {mol_dative} vs edge_attr {ea_dative}"
                )
            if mol_dative > 0:
                n_dative_records += 1
                per_split["n_with_dative"] += 1
            has_pd = any(s == "Pd" for s in mol_atoms)
            if has_pd and mol_dative == 0:
                raise AssertionError(f"{split}[{j}] Pd record without DATIVE bond")
            if not has_pd and mol_dative != 0:
                raise AssertionError(f"{split}[{j}] non-Pd record with DATIVE bond")
            # reactive_atoms
            if isinstance(reactive_atoms, list) and len(reactive_atoms) == 20 and all(
                int(x) == -1 for x in reactive_atoms
            ):
                n_l_records += 1
                per_split["n_template_L"] += 1
            else:
                for x in reactive_atoms:
                    if not (0 <= int(x) < n_atoms):
                        raise AssertionError(f"{split}[{j}] reactive atom {x} out of range")
            # blk_idxs
            if len(blk_idxs) < 1:
                raise AssertionError(f"{split}[{j}] empty blk_idxs")
            total_edges += int(edge_index.shape[1])
            total_atoms += n_atoms
            per_split["n_edges_total"] += int(edge_index.shape[1])
            if len(per_split["x_feat_dims"]) < 1:
                per_split["x_feat_dims"].append(list(node_attr.shape))
                per_split["edge_attr_dims"].append(list(edge_attr.shape))
        total_records += int(arr.shape[0])
        report["splits"][split] = per_split

    if total_records != 4117:
        raise AssertionError(f"total records {total_records} != 4117")
    if sum(int(report["splits"][s]["n_records"]) for s in ("train", "val", "test")) != 4117:
        raise AssertionError("split counts mismatch")
    if n_nonfinite != 0:
        raise AssertionError(f"{n_nonfinite} records have non-finite coords")
    if n_dative_records != 3975:
        raise AssertionError(f"records with DATIVE {n_dative_records} != 3975")
    if n_l_records != 142:
        raise AssertionError(f"L-template records {n_l_records} != 142")

    report["checks"] = {
        "expected_split_counts": expected_counts,
        "total_records": total_records,
        "total_atoms": total_atoms,
        "total_edges_directed": total_edges,
        "n_records_with_dative": n_dative_records,
        "n_records_template_L": n_l_records,
        "n_records_nonfinite_coords": n_nonfinite,
        "n_builder_records_compared": n_builder_compared,
    }
    report["all_passed"] = True
    return report


def multidataset_v2_readback(results_dir: Path) -> dict[str, Any]:
    """Read back each .npy through MultiDatasetV2 and verify all records."""
    from units.data import MultiDatasetV2

    out: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        t0 = time.perf_counter()
        ds = MultiDatasetV2(root=str(results_dir), name_regrex=f"bh_{split}_0.npy")
        load_s = time.perf_counter() - t0
        n = len(ds)
        if n == 0:
            raise AssertionError(f"MultiDatasetV2 {split} empty")
        if len(ds.data_num_lst) != 1 or ds.data_num_lst[0] != n:
            raise AssertionError(
                f"{split}: internal data_num_lst {ds.data_num_lst} != [{n}]"
            )
        first = ds[0]
        last = ds[n - 1]
        # Walk every record and assert the tensor shapes match the builder
        # expectation (number of atoms / edges / reactive atoms / rc filled).
        n_checked = 0
        n_rc_bond_filled = 0
        n_rc_angle_filled = 0
        for i in range(n):
            d = ds[i]
            n_atoms = int(d.x.shape[0])
            if int(d.x.shape[1]) != 11:
                raise AssertionError(f"{split}[{i}] x.shape {tuple(d.x.shape)}")
            if int(d.edge_attr.shape[1]) != 5:
                raise AssertionError(f"{split}[{i}] edge_attr.shape {tuple(d.edge_attr.shape)}")
            if int(d.edge_index.shape[1]) != int(d.edge_attr.shape[0]):
                raise AssertionError(f"{split}[{i}] edge_index/edge_attr mismatch")
            if tuple(d.mol_coords.shape) != (n_atoms, 3):
                raise AssertionError(f"{split}[{i}] mol_coords shape {tuple(d.mol_coords.shape)}")
            if tuple(d.frame_batch.shape) != (n_atoms,):
                raise AssertionError(f"{split}[{i}] frame_batch shape {tuple(d.frame_batch.shape)}")
            if int(d.sub_atom_num.item()) != 1:
                raise AssertionError(f"{split}[{i}] sub_atom_num != 1")
            if tuple(d.reactive_atoms.shape) != (1, 20):
                raise AssertionError(f"{split}[{i}] reactive_atoms shape {tuple(d.reactive_atoms.shape)}")
            if tuple(d.rc_bond_indices.shape) != (1, 25, 2):
                raise AssertionError(f"{split}[{i}] rc_bond shape {tuple(d.rc_bond_indices.shape)}")
            if tuple(d.rc_angle_indices.shape) != (1, 25, 3):
                raise AssertionError(f"{split}[{i}] rc_angle shape {tuple(d.rc_angle_indices.shape)}")
            # check rc filled counts against the stored reactive_atoms
            rxn = [int(x) for x in d.reactive_atoms[0].tolist() if int(x) >= 0]
            exp_b = min(len(rxn) * (len(rxn) - 1) // 2, 25)
            exp_a = min(len(rxn) * (len(rxn) - 1) * (len(rxn) - 2) // 6, 25) if len(rxn) >= 3 else 0
            got_b = int((d.rc_bond_indices[0] >= 0).all(dim=1).sum().item())
            got_a = int((d.rc_angle_indices[0] >= 0).all(dim=1).sum().item())
            if got_b != exp_b or got_a != exp_a:
                raise AssertionError(
                    f"{split}[{i}] rc filled bond/angle {got_b}/{got_a} != expected {exp_b}/{exp_a}"
                )
            # Coords/atom count must match the .npy record
            n_rc_bond_filled += got_b
            n_rc_angle_filled += got_a
            n_checked += 1
        dims = {
            "n": n,
            "x_dim": int(first.x.shape[1]),
            "edge_attr_dim": int(first.edge_attr.shape[1]),
            "first_x_shape": list(first.x.shape),
            "last_x_shape": list(last.x.shape),
            "has_reactive_atoms": hasattr(first, "reactive_atoms"),
            "reactive_atoms_shape": list(first.reactive_atoms.shape),
            "rc_bond_indices_shape": list(first.rc_bond_indices.shape),
            "rc_angle_indices_shape": list(first.rc_angle_indices.shape),
            "frame_batch_shape": list(first.frame_batch.shape),
            "sub_atom_num": int(first.sub_atom_num.item()),
            "n_records_checked": n_checked,
            "rc_bond_filled_total": n_rc_bond_filled,
            "rc_angle_filled_total": n_rc_angle_filled,
        }
        out[split] = dims
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument(
        "--staged-parquet",
        type=Path,
        default=None,
        help="Staged parquet (default: <repo>/dataset/bh_conformer/pilot_full_clean/units_records.parquet)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Results directory (default: <repo>/results/bh_conformer/pilot_full_clean)",
    )
    ap.add_argument("--skip-build", action="store_true", help="Verify existing .npy only")
    ap.add_argument("--skip-readback", action="store_true", help="Skip MultiDatasetV2 read-back")
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    staged_parquet = (
        args.staged_parquet
        or repo_root / "dataset" / "bh_conformer" / "pilot_full_clean" / "units_records.parquet"
    ).resolve()
    results_dir = (
        args.out_dir or repo_root / "results" / "bh_conformer" / "pilot_full_clean"
    ).resolve()
    # make `units` importable from the repo root
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import pyarrow
    import rdkit
    import torch
    import torch_geometric
    from rdkit import Chem

    report: dict[str, Any] = {
        "schema": "bh_conformer.pilot_full_clean.verify.v1",
        "source_parquet": {
            "path": rel_or_abs(staged_parquet, repo_root),
            "sha256": sha256_file(staged_parquet),
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
            "rdkit": rdkit.__version__,
            "pyarrow": pyarrow.__version__,
            "numpy": np.__version__,
        },
    }
    t_all = time.perf_counter()
    expected_records = None
    if not args.skip_build:
        t_build = time.perf_counter()
        build_summary = build_all(staged_parquet, results_dir, repo_root)
        # build_all returns the per-split records so the on-disk .npy can be
        # compared record-by-record against the builder expectation.
        expected_records = build_summary.get("records")
        report["timings_s"] = {"conversion_build": time.perf_counter() - t_build}
        report["build_summary"] = {
            "n_rows": build_summary["n_rows"],
            "split_counts": build_summary["split_counts"],
            "k7_records": build_summary["k7_records"],
            "k7_angle_dropped": build_summary["k7_angle_dropped"],
            "outputs": build_summary["outputs"],
        }
    else:
        report["timings_s"] = {}

    t_ver = time.perf_counter()
    verify = verify_npy_files(results_dir, repo_root, expected_records=expected_records)
    report["npy_checks"] = verify
    report["all_passed"] = bool(verify.get("all_passed", False))

    readback = None
    if not args.skip_readback:
        # first build of processed/*.pt + then warm reload timing
        proc_dir = results_dir / "processed"
        pre_existing = proc_dir.exists() and any(proc_dir.glob("*.pt"))
        t_rb = time.perf_counter()
        readback = multidataset_v2_readback(results_dir)
        report["timings_s"]["multidataset_v2_readback_first_call_s"] = (
            time.perf_counter() - t_rb
        )
        # warm reload: new instance picks up existing processed .pt
        t_warm = time.perf_counter()
        readback_warm = multidataset_v2_readback(results_dir)
        report["timings_s"]["multidataset_v2_warm_reload_s"] = time.perf_counter() - t_warm
        report["multidataset_v2_readback"] = readback
        report["multidataset_v2_readback_warm"] = {
            k: {"n": v["n"], "x_dim": v["x_dim"], "edge_attr_dim": v["edge_attr_dim"]}
            for k, v in readback_warm.items()
        }
        report["processed_pt_pre_existing"] = pre_existing

    report["timings_s"]["verify_total_s"] = time.perf_counter() - t_ver
    report["timings_s"]["total_s"] = time.perf_counter() - t_all
    report["peak_rss_mb"] = peak_rss_mb()

    # generated disk bytes: npy + processed pt
    gen = {}
    total_bytes = 0
    for p in sorted(results_dir.glob("bh_*_0.npy")):
        gen[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        total_bytes += p.stat().st_size
    proc_dir = results_dir / "processed"
    if proc_dir.exists():
        for p in sorted(proc_dir.glob("*.pt")):
            gen[f"processed/{p.name}"] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            total_bytes += p.stat().st_size
    report["generated_disk_bytes"] = {"files": gen, "total_bytes": total_bytes}

    (results_dir / "verify_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "all_passed": report["all_passed"],
                "timings_s": report["timings_s"],
                "peak_rss_mb": report["peak_rss_mb"],
                "generated_disk_bytes_total": total_bytes,
            },
            indent=2,
        )
    )
    if not report["all_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
