"""Stage the bh_conformer pilot dataset (units_dataset_pilot_full_clean) for UniTS.

Reads the upstream export directory and writes the staged, repo-relative pilot
bundle:

    dataset/bh_conformer/pilot_full_clean/
      units_records.parquet     # +smiles_to_input_order, +partner_atom_range, coords_uma->coords
      dataset_summary.json      # sanitized (no personal/host paths)
      excluded_records.jsonl
      verify/units_verify_report.json
      manifest.json

No personal or host-specific path is hardcoded: the upstream directory is
passed with ``--source-dir`` and every output path is derived from
``--repo-root`` (default: the repository root this script lives in).

Derivation of the two added columns
-----------------------------------
``smiles_to_input_order``
    list[int], length = AddHs atom count. ``smiles_to_input_order[i]`` is the
    staged parquet position of atom i of
    ``Chem.AddHs(Chem.MolFromSmiles(smiles))`` (AddHs order -> staged parquet
    order). RDKit dative bonds (Pd ``->`` / ``<-``) are kept. For DEP-TS records
    the external base partner fragment is appended after the AddHs atom block,
    in the same order as the upstream export (base ``AddHs`` order), and is not
    part of this map.

``partner_atom_range``
    ``[start, end)`` atom range of the external base partner fragment
    (``DEP-TS-tBuO`` / ``DEP-TS-MTBD``) inside the staged atom order; ``null`` for
    every other record. The range is located from the laid-out ``units_smiles``
    fragment boundary, not from a trailing-atom convention, and is validated
    against ``symbols[range]`` (composition, acceptor element, graph, reactive
    atom inside range).

The script asserts on every (all 4,117) record that the re-derived
``units_smiles`` and the mapped ``symbols`` are identical to the staged parquet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem

SCHEMA_VERSION = "bh_conformer.pilot_full_clean.staged.v1"

# Upstream export constants (BH_CONFORMER BASE_SPECS). Used ONLY to validate
# that the laid-out partner range holds the expected base composition; the
# range itself is derived from the laid-out fragment boundary and the builder
# consumes ``partner_atom_range`` from the parquet (no BASE_SPECS in the builder).
PARTNER_SPECS = {
    "DEP-TS-tBuO": {
        "name": "tBuO",
        "smiles": "CC(C)(C)[O-]",
        "expected_acceptor_symbol": "O",
    },
    "DEP-TS-MTBD": {
        "name": "MTBD",
        "smiles": "CN1CCCN2CCCN=C12",
        "expected_acceptor_symbol": "N",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _addhs_stripped(smiles: str) -> Chem.Mol:
    """Rebuild ``AddHs(MolFromSmiles(smiles))`` with Pd DATIVE bonds stripped.

    Mirrors the upstream export recipe: strip DATIVE, sanitize, clean
    stereochemistry, drop spurious chiral tags, then emit non-canonical
    explicit-H SMILES.
    """
    m0 = Chem.MolFromSmiles(str(smiles))
    if m0 is None:
        raise ValueError(f"Could not parse smiles: {smiles[:80]}...")
    mh = Chem.AddHs(m0)
    rw = Chem.RWMol(mh)
    for b in list(rw.GetBonds()):
        if b.GetBondType() == Chem.BondType.DATIVE:
            rw.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    real = {i for i, _ in Chem.FindMolChiralCenters(mol, includeUnassigned=True)}
    for atom in mol.GetAtoms():
        if atom.GetIdx() not in real:
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return mol


def _base_mol(ts_class: str) -> Chem.Mol:
    spec = PARTNER_SPECS[ts_class]
    mol = Chem.AddHs(Chem.MolFromSmiles(spec["smiles"]))
    if mol is None:
        raise ValueError(f"Could not build partner mol for {ts_class}")
    return mol


def derive_record(row: dict[str, Any]) -> dict[str, Any]:
    """Derive smiles_to_input_order and partner_atom_range for one record."""
    units_smiles = str(row["units_smiles"])
    symbols = list(row["symbols"])
    ts_class = str(row["ts_class"])
    n_atoms = int(row["n_atoms"])
    if len(symbols) != n_atoms:
        raise AssertionError(f"{row['conformer_id']}: len(symbols) != n_atoms")

    mol = _addhs_stripped(str(row["smiles"]))
    n_addhs = mol.GetNumAtoms()

    if ts_class in PARTNER_SPECS:
        base = _base_mol(ts_class)
        check_mol = Chem.CombineMols(mol, base)
        partner_start, partner_end = n_addhs, n_addhs + base.GetNumAtoms()
        if partner_end != n_atoms:
            raise AssertionError(
                f"{row['conformer_id']}: {ts_class} atom count {n_atoms} != "
                f"AddHs({n_addhs}) + base({base.GetNumAtoms()})"
            )
    else:
        check_mol = mol
        partner_start = partner_end = None
        if n_addhs != n_atoms:
            raise AssertionError(
                f"{row['conformer_id']}: {ts_class} atom count {n_atoms} != AddHs {n_addhs}"
            )

    out_smi = Chem.MolToSmiles(
        check_mol, canonical=False, isomericSmiles=True, allHsExplicit=False
    )
    if out_smi != units_smiles:
        raise AssertionError(
            f"{row['conformer_id']}: re-derived units_smiles != staged units_smiles"
        )

    raw_order = check_mol.GetProp("_smilesAtomOutputOrder")
    order = [int(x) for x in re.findall(r"\d+", raw_order)]
    if len(order) != n_atoms or sorted(order) != list(range(n_atoms)):
        raise AssertionError(f"{row['conformer_id']}: invalid _smilesAtomOutputOrder")

    mol_symbols = [a.GetSymbol() for a in check_mol.GetAtoms()]
    mapped_symbols = [mol_symbols[i] for i in order]
    if mapped_symbols != symbols:
        raise AssertionError(
            f"{row['conformer_id']}: mapped symbols != staged parquet symbols"
        )

    partner_range = None
    if partner_start is not None:
        # ``order[staged_pos]`` == pre-layout atom index printed at staged
        # position. The staged parquet is laid out in smiles (units_smiles)
        # order, so the partner fragment occupies the staged positions p where
        # order[p] is a partner atom. Require it to be one contiguous fragment.
        staged_positions = [
            p for p, orig in enumerate(order) if partner_start <= orig < partner_end
        ]
        if len(staged_positions) != partner_end - partner_start:
            raise AssertionError(f"{row['conformer_id']}: partner atom count mismatch")
        if staged_positions != list(range(staged_positions[0], staged_positions[-1] + 1)):
            raise AssertionError(
                f"{row['conformer_id']}: partner atoms not contiguous in staged order"
            )
        laid_start, laid_end = staged_positions[0], staged_positions[-1] + 1
        partner_range = [int(laid_start), int(laid_end)]

        # Validate against staged symbols: composition + acceptor element.
        spec = PARTNER_SPECS[ts_class]
        base = Chem.MolFromSmiles(spec["smiles"])
        exp_counts: dict[str, int] = {}
        for a in base.GetAtoms():
            exp_counts[a.GetSymbol()] = exp_counts.get(a.GetSymbol(), 0) + 1
            exp_counts["H"] = exp_counts.get("H", 0) + a.GetTotalNumHs()
        got = symbols[laid_start:laid_end]
        got_counts: dict[str, int] = {}
        for s in got:
            got_counts[s] = got_counts.get(s, 0) + 1
        if got_counts != exp_counts:
            raise AssertionError(
                f"{row['conformer_id']}: partner range {partner_range} symbols {got} "
                f"do not match {spec['name']} composition {exp_counts}"
            )
        if spec["expected_acceptor_symbol"] not in got:
            raise AssertionError(
                f"{row['conformer_id']}: partner range lacks acceptor {spec['expected_acceptor_symbol']}"
            )

        # Rebuild the partner block in staged order from the laid-out graph and
        # compare its (non-isomeric) canonical SMILES to the renamed base mol.
        staged_block = [order[p] for p in range(laid_start, laid_end)]
        idxmap = {orig: new for new, orig in enumerate(staged_block)}
        rw = Chem.RWMol()
        for orig in staged_block:
            a = check_mol.GetAtomWithIdx(orig)
            na = Chem.Atom(a.GetAtomicNum())
            na.SetFormalCharge(a.GetFormalCharge())
            rw.AddAtom(na)
        for b in check_mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if u in idxmap and v in idxmap:
                rw.AddBond(idxmap[u], idxmap[v], b.GetBondType())
        partner_block_mol = rw.GetMol()
        Chem.SanitizeMol(partner_block_mol)
        base_mol = _base_mol(ts_class)
        inv = [o - partner_start for o in staged_block]
        base_ren = Chem.RenumberAtoms(base_mol, inv)
        if Chem.MolToSmiles(partner_block_mol, isomericSmiles=False) != Chem.MolToSmiles(
            base_ren, isomericSmiles=False
        ):
            raise AssertionError(
                f"{row['conformer_id']}: partner block graph != {spec['name']}"
            )

        rxn = [int(x) for x in row["reactive_atom_indexes"]]
        if not any(laid_start <= x < laid_end for x in rxn):
            raise AssertionError(
                f"{row['conformer_id']}: no reactive atom inside partner range {partner_range}"
            )

    # Forward map: AddHs atom i -> staged position (for the AddHs atom block).
    forward = [0] * n_addhs
    for staged_pos, orig in enumerate(order):
        if orig < n_addhs:
            forward[orig] = staged_pos

    return {
        "smiles_to_input_order": [int(x) for x in forward],
        "partner_atom_range": partner_range,
    }


def sanitize_obj(obj: Any, source_dir: str) -> Any:
    """Recursively strip personal/host paths from JSON-like objects."""
    if isinstance(obj, str):
        out = obj.replace(source_dir, "<source-dir>")
        out = re.sub(r"/home/[^/\s\"']+", "<home>", out)
        return out
    if isinstance(obj, list):
        return [sanitize_obj(x, source_dir) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_obj(v, source_dir) for k, v in obj.items()}
    return obj


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Upstream units_dataset_pilot_full_clean directory on the staging host",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Staged output directory (default: <repo>/dataset/bh_conformer/pilot_full_clean)",
    )
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    source_dir = args.source_dir.resolve()
    out_dir = (
        args.out_dir or repo_root / "dataset" / "bh_conformer" / "pilot_full_clean"
    ).resolve()
    (out_dir / "verify").mkdir(parents=True, exist_ok=True)

    src_parquet = source_dir / "units_records.parquet"
    rows = pq.read_table(src_parquet).to_pylist()
    n = len(rows)
    print(f"[stage] read {n} rows from {src_parquet.name}")

    out_rows: list[dict[str, Any]] = []
    n_partner = 0
    n_dative_smiles = 0
    for i, row in enumerate(rows):
        derived = derive_record(row)
        if derived["partner_atom_range"] is not None:
            n_partner += 1
        if "->" in str(row["smiles"]) or "<-" in str(row["smiles"]):
            n_dative_smiles += 1
        new_row = dict(row)
        new_row["coords"] = new_row.pop("coords_uma")
        new_row["smiles_to_input_order"] = derived["smiles_to_input_order"]
        new_row["partner_atom_range"] = derived["partner_atom_range"]
        out_rows.append(new_row)
        if (i + 1) % 500 == 0 or i + 1 == n:
            print(f"[stage] derived {i + 1}/{n}")

    # Put coords right after symbols to keep the canonical column order readable.
    cols = list(rows[0].keys())
    cols = ["coords" if c == "coords_uma" else c for c in cols]
    cols += ["smiles_to_input_order", "partner_atom_range"]
    out_table = pa.Table.from_pylist(out_rows).select(cols)
    out_parquet = out_dir / "units_records.parquet"
    pq.write_table(out_table, out_parquet)
    print(
        f"[stage] wrote {out_parquet} ({len(out_rows)} rows, {out_parquet.stat().st_size} bytes)"
    )

    parquet_sha = sha256_file(out_parquet)
    split_counts: dict[str, int] = {}
    for r in out_rows:
        split_counts[r["split"]] = split_counts.get(r["split"], 0) + 1

    manifest = {
        "schema": SCHEMA_VERSION,
        "purpose": "Staged input for notebook/bh_conformer/pilot_full_clean/build_pilot_npy.py",
        "source_dataset": "units_dataset_pilot_full_clean",
        "source_schema": "bh_conformer.units_dataset.v1",
        "staged_parquet": {
            "path": "dataset/bh_conformer/pilot_full_clean/units_records.parquet",
            "sha256": parquet_sha,
            "bytes": out_parquet.stat().st_size,
            "n_rows": len(out_rows),
            "n_columns": len(out_table.column_names),
            "columns": out_table.column_names,
        },
        "row_count": len(out_rows),
        "split_counts": split_counts,
        "derived_columns": {
            "smiles_to_input_order": (
                "list[int] length n_atoms; atom i of Chem.AddHs(Chem.MolFromSmiles(smiles)) "
                "maps to staged atom smiles_to_input_order[i]. RDKit DATIVE bonds kept. "
                "For DEP-TS records the external base partner fragment (AddHs order) is "
                "appended after the AddHs atom block before layout."
            ),
            "partner_atom_range": (
                "null, or [start, end) covering the external base partner fragment in staged "
                "atom order; present only on DEP-TS-tBuO (tBuO, 14 atoms) and DEP-TS-MTBD "
                "(MTBD, 26 atoms) records."
            ),
        },
        "renamed_columns": {"coords_uma": "coords"},
        "provenance_columns_kept": ["opt_conv_tier", "geometry_level", "dataset_gate"],
        "counts": {
            "n_with_dative_smiles": n_dative_smiles,
            "n_with_partner_atom_range": n_partner,
            "n_partner_by_class": {
                k: sum(1 for r in out_rows if r["ts_class"] == k) for k in PARTNER_SPECS
            },
            "n_template_L": sum(1 for r in out_rows if r["template"] == "L"),
        },
        "excluded_note": (
            "excluded_records.jsonl lists upstream-excluded candidate graphs (not part of "
            "the 4,117 staged rows)."
        ),
        "builder_rules": {
            "script": "notebook/bh_conformer/pilot_full_clean/build_pilot_npy.py",
            "mol_rebuild": "Chem.AddHs(Chem.MolFromSmiles(smiles)) then renumber into staged order via smiles_to_input_order; DEP partner appended from partner_atom_range",
            "template_L_reactive_atoms": "set reactive_atoms to 20 x -1 (parquet reactive_atom_indexes unchanged)",
            "rc_geometry": "generate_rc_geometry_indices(max_bond_num=25, max_angle_num=25); k=7 cap: 10 of 35 angle triplets dropped for 1,121 records",
            "link_rc": False,
            "data_enhance": False,
            "bond_type_columns": 5,
            "pd_dative_bond_type_index": 4,
        },
        "not_staged": [
            "sdfs/",
            "xyzs/",
            "units_records.jsonl",
            "units_records.csv",
            "units_bench_manifest.json",
            "pyg_raw/",
            "bh_dm_inputs/",
        ],
        "generated_outputs": {
            "dataset_summary": "dataset/bh_conformer/pilot_full_clean/dataset_summary.json",
            "excluded_records": "dataset/bh_conformer/pilot_full_clean/excluded_records.jsonl",
            "units_verify_report": "dataset/bh_conformer/pilot_full_clean/verify/units_verify_report.json",
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )

    summary = json.loads((source_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    summary = sanitize_obj(summary, str(source_dir))
    if isinstance(summary, dict):
        summary.pop("files", None)
        summary["sanitized"] = True
        summary["staged_parquet_sha256"] = parquet_sha
    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )

    excl_lines = []
    for line in (source_dir / "excluded_records.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        excl_lines.append(
            json.dumps(sanitize_obj(json.loads(line), str(source_dir)), sort_keys=False)
        )
    (out_dir / "excluded_records.jsonl").write_text(
        "\n".join(excl_lines) + ("\n" if excl_lines else ""), encoding="utf-8"
    )

    ver = json.loads(
        (source_dir / "verify" / "units_verify_report.json").read_text(encoding="utf-8")
    )
    ver = sanitize_obj(ver, str(source_dir))
    (out_dir / "verify" / "units_verify_report.json").write_text(
        json.dumps(ver, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "staged_parquet": str(out_parquet.relative_to(repo_root)),
                "sha256": parquet_sha,
                "bytes": out_parquet.stat().st_size,
                "rows": len(out_rows),
                "split_counts": split_counts,
                "n_with_dative_smiles": n_dative_smiles,
                "n_with_partner_atom_range": n_partner,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
