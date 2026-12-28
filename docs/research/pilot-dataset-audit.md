# Pilot 3D Dataset Audit: Schema, Provenance, Compatibility, and Git-Size Constraints

**Ticket:** [BloomDlwlrma/UniTS#3](https://github.com/BloomDlwlrma/UniTS/issues/3)  
**Date:** 2026-12-28  
**Sources inspected:**
- Remote host `sg-ubuntu`: `/home/shiwei/bh_conformer_work/units_dataset_pilot_full_clean/` and `/home/shiwei/bh_conformer_work/units_dataset_pilot_minima_clean/` (Python `/home/shiwei/venvs/units-py311/bin/python`)
- Local untracked inputs: `dataset/bh_dm_inputs/{export_dm_inputs.py,sample_pilot.py,dm_graphs.parquet,pilot_graphs.parquet}`
- Repo sources (`origin/main` at `a714702`): [`units/data.py`](../../units/data.py), [`units/en_diffusion.py`](../../units/en_diffusion.py), [`units/encoder/graph_encoder.py`](../../units/encoder/graph_encoder.py), [`units/hiegnn/model.py`](../../units/hiegnn/model.py), [`units/hiegnn/hiegnn.py`](../../units/hiegnn/hiegnn.py), [`units/utils.py`](../../units/utils.py), [`train.py`](../../train.py), [`config/train_hiegnn_*.json`](../../config/), [`notebook/process_dataset.ipynb`](../../notebook/process_dataset.ipynb), [`.gitignore`](../../.gitignore)
- GitHub Docs: [About large files on GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

---

## Executive Summary

1. **Git-size blocker:** `units_dataset_pilot_full_clean/pyg_raw/bh_all_0.npy` is **114,021,115 bytes (108.74 MiB)**, exceeding GitHub's **100 MiB hard block**. `bh_train_0.npy` is **85,311,292 bytes (81.36 MiB)**, exceeding GitHub's **50 MiB warning**. `.gitignore` already excludes `dataset/*.npy`, `dataset/*.tar.gz`, `dataset/processed`, and `*.pt`. Do **not** commit `bh_all_0.npy` or raw `sdfs/`/`xyzs/` (8,234 small files in `full_clean`) directly to git; commit only `units_records.parquet` (11.23 MiB / 5.11 MiB) + compact metadata/manifests directly, or track sharded/split `.npy` via Git LFS (`git-lfs/3.8.1` is installed locally; no `.gitattributes` exists yet).
2. **All Pd coordination bonds are stripped in the 3D export:** In `units_dataset_pilot_full_clean`, `smiles` retains RDKit dative arrows (`->`/`<-`) on **3,975 / 4,117** records (every Pd-containing record), whereas `units_smiles` and `rdmol` inside `pyg_raw/*.npy` (and sampled SDFs) contain **0 `DATIVE` bonds**. Every Pd atom (3,975/3,975) has `degree=0`, `valence=0`, and sits in its own disconnected fragment (`blk_idxs` has 2–6 fragments). `L_dative` vs `X_covalent` distinction from `dataset/bh_dm_inputs/export_dm_inputs.py` is completely absent from both `units_records.parquet` and `pyg_raw/*.npy`.
3. **Free-ligand (`L`) `reactive_atom_indexes` are placeholders (`[0]`):** All 142 `L` records store `reactive_atom_indexes = [0]` (`input_reactive_atom_indexes = [0]`), pointing to 139 `C` (111 deg-4, 29 deg-3), 1 `F`, 1 `N`, 1 `O` — never `P` and never a carbene (`num_radical_electrons = 0` on all 142).
4. **Geometry provenance is sampling-only xTB MD (no UMA or ORCA energies):** All 4,117 records (`1,924` minima + `2,193` TS) have `dataset_gate = "sampling_only_for_units_training"`, `n_sp_pending = 4117`, `n_uma_converged = 0`, `uma_opt_skipped = true`, and null `uma_energy_ha` / `orca_energy_ha`.
5. **Multiple `train.py` / `EnVariationalDiffusion` traps:** `new_edge_index` is empty `(2, 0)` on all records (`link_rc=True` drops every bond); `train.py` ignores the pre-defined ligand-grouped `split` unless `specific_test=True` with explicit `bh_train_0.npy` + `bh_val_0.npy` (still re-splitting train/val randomly); `MultiDatasetV2`'s regex sort (`int(x.split('.')[-2].split('_')[-1])`) collides across `bh_{all,train,val,test}_0.npy`; `generate_rc_geometry_indices` silently truncates **10 of 35** angle triplets for all 1,121 `k=7` reactive-atom records; and `node_feat[:, 2]` stores **total complex charge + 3**, not per-atom formal charge.

---

## 1. File Inventory and Git-Size Constraints

GitHub enforces (per [GitHub Docs: About large files on GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)):
- **> 25 MiB:** rejected by web browser UI upload
- **> 50 MiB:** warning on `git push` (allowed, degrades clone performance)
- **> 100 MiB:** hard block on `git push` (must use Git LFS or external storage)

Currently `origin/main` tracks only `dataset/data_source.csv` (18,902 bytes). `.gitignore` lines 1–3, 25 ignore `dataset/*.npy`, `dataset/*.tar.gz`, `dataset/processed`, `dataset/*.txt`, and `*.pt`. Local environment has `git-lfs/3.8.1` installed; the repository has no `.gitattributes`.

### 1.1 `units_dataset_pilot_full_clean` (`sg-ubuntu`, 4,117 records)

`du -sh`: **347M** (`du -sb`: **345,615,420 bytes**)

| Path | Exact Bytes | Size (MiB) | `du -sh` | GitHub Limit Status |
| --- | ---: | ---: | ---: | --- |
| `pyg_raw/bh_all_0.npy` | 114,021,115 | 108.74 | 109M | **BLOCK (> 100 MiB)** — redundant with train+val+test |
| `pyg_raw/bh_train_0.npy` | 85,311,292 | 81.36 | 82M | **WARN (> 50 MiB)** — LFS or shard into 2× ~41 MiB |
| `pyg_raw/bh_val_0.npy` | 15,957,071 | 15.22 | 16M | OK (< 25 MiB) |
| `pyg_raw/bh_test_0.npy` | 12,742,441 | 12.15 | 13M | OK (< 25 MiB) |
| `pyg_raw/` (dir total) | 228,036,015 (`du -sb`) | 217.47 | 218M | Exceeds budget if committed unsharded |
| `sdfs/` (4,117 files; 1,890–18,786 B) | 38,468,788 (file sum) | 36.69 | 45M | Many small files; zip/tarball > 25 MiB |
| `xyzs/` (4,117 files; 1,056–10,190 B) | 20,849,944 (file sum) | 19.88 | 29M | Many small files |
| `units_records.jsonl` | 33,075,689 | 31.54 | 32M | > 25 MiB web limit; OK via CLI (redundant w/ parquet) |
| `units_records.parquet` | 11,774,327 | 11.23 | 12M | **OK (< 25 MiB)** — canonical compact table incl. 3D coords |
| `units_bench_manifest.json` | 9,599,667 | 9.15 | 9.2M | OK (< 25 MiB) — JSON list of 4,117 items |
| `units_records.csv` | 3,342,098 | 3.19 | 3.2M | OK (< 25 MiB) |
| `excluded_records.jsonl` | 145,770 | 0.14 | 144K | OK (1,044 excluded records) |
| `dataset_summary.json` | 6,975 | 0.01 | 8.0K | OK |
| `verify/units_verify_report.json` | 3,278 | <0.01 | 8.0K (dir) | OK |
| `verify.log` | 1,573 | <0.01 | 4.0K | OK |
| `al_qbc_candidates.jsonl` | 0 | 0.00 | 0 | Empty |

### 1.2 `units_dataset_pilot_minima_clean` (`sg-ubuntu`, 1,924 records)

`du -sh`: **153M** (`du -sb`: **151,809,412 bytes**)

| Path | Exact Bytes | Size (MiB) | `du -sh` | GitHub Limit Status |
| --- | ---: | ---: | ---: | --- |
| `pyg_raw/bh_all_0.npy` | 50,029,111 | 47.71 | 48M | OK (< 50 MiB, only 2.29 MiB headroom) |
| `pyg_raw/bh_train_0.npy` | 37,543,826 | 35.80 | 36M | OK via CLI (> 25 MiB web limit) |
| `pyg_raw/bh_val_0.npy` | 6,770,345 | 6.46 | 6.5M | OK |
| `pyg_raw/bh_test_0.npy` | 5,710,288 | 5.45 | 5.5M | OK |
| `pyg_raw/` (dir total) | 100,057,666 (`du -sb`) | 95.42 | 96M | Nearly 100 MiB if `all` + splits both committed |
| `sdfs/` (1,924 files; 1,890–16,462 B) | 16,788,195 (file sum) | 16.01 | 20M | Many small files |
| `xyzs/` (1,924 files; 1,056–8,892 B) | 9,092,986 (file sum) | 8.67 | 13M | Many small files |
| `units_records.jsonl` | 14,609,135 | 13.93 | 14M | OK |
| `units_records.parquet` | 5,354,628 | 5.11 | 5.2M | **OK (< 25 MiB)** |
| `units_bench_manifest.json` | 4,227,872 | 4.03 | 4.1M | OK |
| `units_records.csv` | 1,491,114 | 1.42 | 1.5M | OK |
| `excluded_records.jsonl` | 37,606 | 0.04 | 40K | OK (317 excluded records) |
| `dataset_summary.json` | 6,850 | 0.01 | 8.0K | OK |
| `al_qbc_candidates.jsonl` | 0 | 0.00 | 0 | Empty |

### 1.3 Local `dataset/bh_dm_inputs/` (untracked, 2D-only stage-1 inputs)

| Path | Exact Bytes | Size (MiB) | GitHub Limit Status |
| --- | ---: | ---: | --- |
| `dm_graphs.parquet` | 10,989,635 | 10.48 | OK (< 25 MiB) |
| `pilot_graphs.parquet` | 433,984 | 0.41 | OK |
| `export_dm_inputs.py` | 9,480 | 0.01 | OK |
| `sample_pilot.py` | 3,975 | <0.01 | OK |

### 1.4 Recommended Strategy for PRs (unblocks [#6](https://github.com/BloomDlwlrma/UniTS/issues/6))

- **Recommended (cleanest, zero-LFS):** Commit `units_records.parquet` (`full_clean`: 11.23 MiB; `minima_clean`: 5.11 MiB), `dataset_summary.json`, `excluded_records.jsonl`, `verify/units_verify_report.json`, and a deterministic rebuild script that reconstructs `pyg_raw/bh_{train,val,test}_0.npy` locally using `units/data.py:mol2graphinfo`. `units_records.parquet` already holds `symbols`, `coords_uma` (verified identical to `npy` `coords` in float32, max abs diff `0.0` on first 50 rows), `smiles` (with dative arrows!), `units_smiles`, `charge`, `multiplicity`, `reactive_atom_indexes`, and `split`.
- **If prebuilt `.npy` must be versioned in-repo:** Use **Git LFS** (`.gitattributes`: `dataset/**/*.npy filter=lfs diff=lfs merge=lfs -text`) and **omit `bh_all_0.npy`** (it is strictly the concatenation of `train`+`val`+`test`). Note `.gitignore` line 1 (`dataset/*.npy`) only matches top-level `dataset/*.npy`, not `dataset/<subdir>/*.npy`. Check org/account Git LFS bandwidth quotas before committing ~150+ MiB of binaries.
- **Avoid committing** `sdfs/`, `xyzs/` (8,234 / 3,848 individual files), `units_records.jsonl` (31.54 MiB duplicate), `units_records.csv` (duplicate), or `bh_all_0.npy` (108.74 MiB hard-blocked).

---

## 2. `units_records.parquet` Schema and Record Composition

Both datasets share the exact same **31-column PyArrow schema** (`schema: "bh_conformer.units_dataset.v1"`, route: `"pure_rdkit_zero_arrow_fragment_export (molop/libopenbabel bypassed cleanly)"`, `all_rdkit_sanitized: true`, `n_zero_arrow_violations: 0`):

```text
conformer_id: string
graph_id: int64
ligand_id: int64
ligand_class: string
split: string
template: string
ts_class: string
is_ts: bool
smiles: string                       # Preserves RDKit dative arrows (-> / <-) on all 3,975 Pd records
units_smiles: string                 # Zero dative arrows (0/4,117); disconnected dot-separated fragments
n_atoms: int64
n_fragments: int64
charge: int64
multiplicity: int64
reactive_atom_indexes: list<int64>
input_reactive_atom_indexes: list<int64>
reactive_atom_source: string         # Always "metadata_reaction_center"
symbols: list<string>
coords_uma: list<list<double>>       # WARNING: actually xTB MD coords, NOT UMA-optimized!
sdf_file: string
xyz_file: string
paired_graph_id: int64               # Non-null on 1,092/4,117 records
sp_pending: bool                     # True on 4,117/4,117
uma_opt_skipped: bool                # True on 4,117/4,117
uma_converged: bool                  # False on 4,117/4,117
geometry_level: string               # "xTB 6.7.1 GFN2/GFN-FF ALPB(THF) constrained MD (UMA opt deferred)"
opt_conv_tier: string                # "sampling_only_xtb_md" (1,924) / "sampling_only_xtb_steered_md" (2,193)
ts_status: string                    # e.g. "minimum_xtb_sampled"
dataset_gate: string                 # Always "sampling_only_for_units_training"
uma_energy_ha: null
orca_energy_ha: null
```

### 2.1 Counts by Class, Split, Charge, Fragments, and Reactive-Atom Length (`full_clean`)

`minima_clean` is the exact subset of the 5 minima classes (`L`, `LPd`, `OA`, `amine_adduct`, `amido`), totaling **1,924** records (`train=1,450`, `val=252`, `test=222`). `full_clean` adds the 5 TS classes, totaling **4,117** records (`train=3,092`, `val=553`, `test=472`), **4,117 unique `conformer_id`s**, and **2,004 unique `graph_id`s** (TS records share their parent minimum's `graph_id`).

| Class | Count | `n_atoms` (min / med / max) | `n_fragments` | `charge` | `len(reactive_atom_indexes)` | Splits (train / val / test) | `opt_conv_tier` |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `L` | 142 | 22 / 66 / 113 | {1: 142} | {0: 142} | {1: 142} (`[0]` placeholder!) | 114 / 17 / 11 | `sampling_only_xtb_md` |
| `LPd` | 99 | 23 / 66 / 114 | {2: 99} | {0: 99} | {2: 92, 3: 7} | 77 / 14 / 8 | `sampling_only_xtb_md` |
| `OA` | 591 | 38 / 91 / 171 | {4: 591} | {0: 591} | {4: 507, 5: 84} | 445 / 75 / 71 | `sampling_only_xtb_md` |
| `amine_adduct` | 526 | 56 / 117 / 194 | {5: 459, 4: 67} | {0: 459, +1: 67} | {7: 297, 6: 229} | 391 / 70 / 65 | `sampling_only_xtb_md` |
| `amido` | 566 | 54 / 116 / 196 | {4: 566} | {0: 566} | {4: 486, 5: 80} | 423 / 76 / 67 | `sampling_only_xtb_md` |
| `OA-TS` | 575 | 38 / 91 / 171 | {4: 575} | {0: 575} | {4: 491, 5: 84} | 432 / 75 / 68 | `sampling_only_xtb_steered_md` |
| `RE-TS` | 542 | 54 / 116 / 196 | {4: 542} | {0: 542} | {4: 460, 5: 82} | 407 / 74 / 61 | `sampling_only_xtb_steered_md` |
| `BHE-TS` | 277 | 58 / 117 / 196 | {4: 277} | {0: 277} | {6: 252, 7: 25} | 201 / 41 / 35 | `sampling_only_xtb_steered_md` |
| `DEP-TS-tBuO` | 429 | 70 / 127 / 208 | {6: 372, 5: 57} | {-1: 372, 0: 57} | {7: 429} | 320 / 59 / 50 | `sampling_only_xtb_steered_md` |
| `DEP-TS-MTBD` | 370 | 82 / 140 / 224 | {6: 309, 5: 61} | {0: 309, +1: 61} | {7: 370} | 282 / 52 / 36 | `sampling_only_xtb_steered_md` |
| **Total (`full_clean`)** | **4,117** | **22 / 110 / 224** | 1–6 | {-1: 372, 0: 3,617, +1: 128} | 1–7 | **3,092 / 553 / 472** | 1,924 MD / 2,193 steered MD |

All 4,117 records have `multiplicity = 1` and `reactive_atom_source = "metadata_reaction_center"`.

- **Ligand-grouped split integrity:** 146 unique `ligand_id`s (`train=116`, `val=19`, `test=11`), **0 cross-split ligand overlaps** (`ligand_split_overlap_count: 0` in both `dataset_summary.json` files).
- **Ligand-class distribution (`full_clean`):** `mono_P`: 3,185 graphs (109 ligands), `bis_P`: 570 (26), `NHC`: 250 (5), `mono_P_hetero`: 112 (6).
- **Element coverage vs `units/data.py:ATOM_LST` (line 39):** Observed elements are `['Br', 'C', 'Cl', 'F', 'H', 'I', 'N', 'O', 'P', 'Pd', 'S', 'Si']` (12 elements; indices 0–9, 16, 25 in `ATOM_LST`). **0 missing elements.**
- **Excluded records (`excluded_records.jsonl`):**
  - `full_clean`: **1,044 excluded** (`DEP-TS-MTBD`: 210, `DEP-TS-tBuO`: 159, `RE-TS`: 138, `amido`: 115, `OA-TS`: 114, `BHE-TS`: 106, `OA`: 99, `amine_adduct`: 71, `LPd`: 29, `L`: 3). Top reasons: `extra_pd` (333), `extra_other` (199), `base_bonds_delta+extra_other+missing_other` (87), `missing_pd` (84), `already_rejected+restraint_not_followed` (53), `minimum_audit_failed` (41).
  - `minima_clean`: **317 excluded** (`amido`: 115, `OA`: 99, `amine_adduct`: 71, `LPd`: 29, `L`: 3). Top reasons: `extra_pd` (188), `extra_other` (78), `minimum_audit_failed` (41).

### 2.2 Sample Record (`full_clean`, row 0)

```python
conformer_id='g00001_f0000', graph_id=1, ligand_id=1, ligand_class='NHC',
split='test', template='L', ts_class='L', is_ts=False, n_atoms=65, n_fragments=1,
charge=0, multiplicity=1, reactive_atom_indexes=[0], input_reactive_atom_indexes=[0],
reactive_atom_source='metadata_reaction_center',
smiles='CC(C)c1cccc(C(C)C)c1N1[C]N(c2c(C(C)C)cccc2C(C)C)C=C1',
sp_pending=True, uma_opt_skipped=True, uma_converged=False,
opt_conv_tier='sampling_only_xtb_md', ts_status='minimum_xtb_sampled',
dataset_gate='sampling_only_for_units_training', uma_energy_ha=None, orca_energy_ha=None
```

---

## 3. `pyg_raw/bh_{all,train,val,test}_0.npy` Schema and UniTS Mapping

Every `.npy` file is a 2D `dtype=object` array of shape `(N, 6)` matching the 6-tuple expected by `MultiDatasetV2.process()` with `data_enhance=False` ([`units/data.py:610-611`](../../units/data.py)):

| Tuple Index | Name | Python / Tensor Type & Shape | Observed (`full_clean` `bh_train_0.npy`, `N=3,092`) |
| ---: | --- | --- | --- |
| 0 | `mol_atoms` | `list[str]`, len `n_atoms` | Element symbols (all in `ATOM_LST`) |
| 1 | `mol_coords` | `np.ndarray`, `(n_atoms, 3)`, `float32` | 0 non-finite coords across all 4,117 records |
| 2 | `x_edge_index_attr` | 6-element `list[torch.Tensor]` | See table below |
| 3 | `rdmol` | `rdkit.Chem.Mol` | Explicit H, **0 `DATIVE` bonds**, `Pd` degree=0 on all 3,975 Pd atoms |
| 4 | `blk_idxs` | `tuple[tuple[int, ...], ...]` | Matches `n_fragments` (1–6) |
| 5 | `reactive_atoms` | `list[int]`, len 1–7 | Exact match to `units_records.parquet` (0/4,117 mismatches) |

`x_edge_index_attr` breakdown (row 0, `g00003_f0000`, `L`, 67 atoms, 69 bonds):
- `xe[0]` (`node_attr`): `torch.Size([67, 10])`, `int64` — produced by `mol2graphinfo()` ([`units/data.py:221-244`](../../units/data.py))
- `xe[1]` (`edge_index`): `torch.Size([2, 138])`, `int64` — undirected covalent edges
- `xe[2]` (`edge_attr`): `torch.Size([138, 5])`, `int64` — `[bond_type, bond_dir, bond_stereo, is_in_ring, is_conj]`
- `xe[3]` (`atom_mass`): `torch.Size([67])`, `float64`
- `xe[4]` (`new_edge_index`): `torch.Size([2, 0])`, `int64` — **empty on 3,092/3,092 train records**
- `xe[5]` (`new_edge_attr`): `torch.Size([0, 5])`, `int64` — **empty on 3,092/3,092 train records**

### 3.1 Node Features (`in_node_nf=11`) and `MultiDatasetV2` → `EnVariationalDiffusion` / `HiEGNN`

In `MultiDatasetV2.process()` ([`units/data.py:619-620`](../../units/data.py)), atomic number `mol_atnums` is concatenated as **column 10**, yielding `data.x` of shape `[n_atoms, 11]`:
- `units/en_diffusion.py:854,860` feeds `data.x[:, :-1]` (cols `0..9`, 10 features) to `GraphEncoder` (`self.mol_encoder` / `self.rct_cent_encoder`), which has 10 embedding tables ([`units/encoder/graph_encoder.py:143-168`](../../units/encoder/graph_encoder.py)). Note: `ATOM_FEAT_DIMS` in [`units/data.py:36-37`](../../units/data.py) only lists **9** dimensions (it omits `NUM_RADICAL_TYPES = 5`, line 30).
- `units/hiegnn/model.py:123-128` passes full `h` (all 11 features + time emb + context) as `feat` and `z=h[:, 10]` (atomic number) as `atomic_numbers` to `EquiformerV2` (`in_node_nf=11` in all `config/train_hiegnn_*.json`).

Observed value ranges in `full_clean/pyg_raw/bh_train_0.npy` (3,092 graphs, 341,308 nodes, 699,686 directed edges):

| Col | Feature (`mol2graphinfo`) | Configured Dim | Observed Values | Audit Note |
| ---: | --- | ---: | --- | --- |
| 0 | `ATOM_DICT[symbol]` | `NUM_ATOM_TYPE=65` | 12 vals: `[0..9, 16, 25]` | `25=Pd`, `16=I`, `6=Si`; no `unk` |
| 1 | `min(degree, 10)` | `NUM_DEGRESS_TYPE=11` | `[0, 1, 2, 3, 4]` | **All Pd atoms have degree `0`** (dative bonds stripped) |
| 2 | `chrg + 3` (**total complex charge!**) | `NUM_FORMCHRG_TYPE=7` | `[2, 3, 4]` (`q=-1,0,+1`) | **Not per-atom formal charge** (`Pd+2`, `c-`, `Br-` all get `3` in neutral `OA`) |
| 3 | `HYBRIDTYPE_DICT[hybrid]` | `NUM_HYBRIDTYPE=6` | `[0, 1, 2, 3, 5]` | `5=UNSPECIFIED` (e.g. `H`); `Pd` gets `2` or `3` |
| 4 | `CHIRAL_TAG_DICT[chiral]` | `NUM_CHIRAL_TYPE=3` | `[0, 1, 2]` | All 3 used |
| 5 | `int(GetIsAromatic())` | `NUM_AROMATIC_NUM=2` | `[0, 1]` | Binary |
| 6 | `VALENCE_DICT[total_valence]` | `NUM_VALENCE_TYPE=7` | `[0, 1, 2, 3, 4, 6]` | **All Pd atoms have valence `0`** |
| 7 | `NUM_Hs_DICT[total_num_Hs]` | `NUM_Hs_TYPE=5` | `[0]` only | Always 0 (all H explicit) |
| 8 | `RS_TAG_DICT[_CIPCode]` | `NUM_RS_TPYE=3` | `[0, 1, 2]` | All 3 used |
| 9 | `multi - 1` | `NUM_RADICAL_TYPES=5` | `[0]` only | Always 0 (`multiplicity=1` for all records) |
| 10 | `atomic_number` (added by `MultiDatasetV2`) | `max_num_elements=90` | 12 elements (max `53=I`) | Passed to `HiEGNN` as `z=h[:, 10]` |

Note also in `units/data.py:81`: `FORMAL_CHARGE_LST = [-1, -2, 1, 2, 0]` is defined but unused in `mol2graphinfo` (line 234 uses `chrg+3` directly).

### 3.2 Bond Features (`BOND_FEAT_DIME = [6, 6, 6, 2, 2]`) and Missing Pd Bonds

In `units/data.py:56-62`, `BOND_TYPE_LST` includes `DATIVE` at index `4` and `UNSPECIFIED` at index `5`. However, in `full_clean/pyg_raw/bh_train_0.npy`:
- `edge_attr[:, 0]` (`bond_type`): `{0 (SINGLE): 531,078, 1 (DOUBLE): 4,226, 2 (TRIPLE): 374, 3 (AROMATIC): 164,008}` — **`4 (DATIVE)` = 0, `5 (UNSPECIFIED)` = 0**.
- `edge_attr[:, 1]` (`bond_dir`): `{0: 699,606, 1: 58, 2: 22}`
- `edge_attr[:, 2]` (`bond_stereo`): `{0: 699,646, 1: 18, 2: 22}`
- `edge_attr[:, 3]` (`is_in_ring`): `{0: 459,514, 1: 240,172}`
- `edge_attr[:, 4]` (`is_conj`): `{0: 509,230, 1: 190,456}`
- In `bh_all_0.npy`, `rdmol` has **0 Pd bonds** across all 3,975 Pd atoms (`{0: 3975}` degree), even though `rdmol` keeps formal charges (`Pd+2`: 3,876, `Pd0`: 99, `C-`: 3,876, `Br-`: 1,431, `N-`: 1,385, `Cl-`: 703, `O-`: 449, `I-`: 166, `N+`: 14).
- Sample SDF verification (`g00002_f0000.sdf`, `LPd`): `n_atoms=66, n_bonds=67, pd_deg=[0], frags=2`; 6 sampled SDFs contained **0 `DATIVE` bonds**.
- **`minima_clean/pyg_raw/bh_train_0.npy`** (`N=1,450`) shows the exact same pattern: `bond_type` `{0: 230,566, 1: 1,612, 2: 166, 3: 74,170}`, `DATIVE=0`, `new_edge_index` empty on all 1,450 records.

### 3.3 `verify/units_verify_report.json` Summary (`full_clean`)

`all_passed: true` (2026-12-24, NVIDIA RTX 5880 Ada, `units_hiegnn`, `molop` stubbed, pure-torch `radius_graph`/`triplets` shims):
- `all`: 4,117 graphs, 456,158 nodes, 935,686 edges, `x_feat_dims=[[11]]`, `edge_attr_dims=[[5]]`, 0 non-finite
- `train`: 3,092 graphs, 341,308 nodes, 699,686 edges
- `val`: 553 graphs, 63,879 nodes, 131,774 edges
- `test`: 472 graphs, 50,971 nodes, 104,226 edges
- 2-step train smoke (`batch_size=2`): `total_loss=28.71 → 35.51`, `rc_loss=0.0`, `peak_vram_mb=7804.8`, `all_losses_finite=true`.

---

## 4. Comparison: Local 2D `bh_dm_inputs` vs Remote `units_records.parquet`

From [`dataset/bh_dm_inputs/export_dm_inputs.py`](../../dataset/bh_dm_inputs/export_dm_inputs.py) and [`sample_pilot.py`](../../dataset/bh_dm_inputs/sample_pilot.py) (local binary `.parquet` files were not decoded here because local sandbox lacks `python.exe`/`pyarrow`; schema verified directly from source):

| Aspect | `dataset/bh_dm_inputs/export_dm_inputs.py` (2D stage-1) | `units_records.parquet` / `pyg_raw/*.npy` (3D pilot) |
| --- | --- | --- |
| Scope | 5 minima templates (`L`, `LPd`, `OA`, `amine_adduct`, `amido`); `sample_pilot.py` defaults to `--recipes 780`, `--max-atoms 170` | `minima_clean`: 5 minima (1,924); `full_clean`: 5 minima + 5 TS (4,117); `n_atoms` up to 224 |
| 3D coordinates | None (2D SMILES + graph only) | xTB 6.7.1 MD coordinates (`coords_uma`, float32-identical to `npy`) |
| Pd bond encoding | Explicit `bond_class`: `L_dative` (neutral donor) vs `X_covalent` (anionic Ar/X/amido) separating RDKit `DATIVE` bonds | **All Pd bonds stripped** (`units_smiles`, `rdmol`, `edge_attr`, SDFs); only `smiles` string retains `->`/`<-` |
| Per-atom metadata | `atoms` struct with `formal_charge`, `radical_electrons`, `role` (`Pd`, `L_donor`, `aryl_C`, `leaving_X`, `amine_N`, `amido_N`, `H_on_N`) | Dropped in `pyg_raw`; `mol2graphinfo` stores **complex total charge** `chrg+3` in col 2 and omits per-atom charge & role |
| Reaction-center indices | Separate columns: `pd_idx`, `donor_idx`, `aryl_c_idx`, `x_idx`, `n_idx`, `n_h_idx`, `ts_seed` | Flattened `reactive_atom_indexes` (len 1–7); **broken `[0]` placeholder for all 142 `L` records** |
| Electron parity | `electron_parity_ok` boolean (NHC carbene treated as closed-shell singlet) | `multiplicity=1` for all records |
| Split | `split_of(lig[lid], '20261204')` (sha256 mod 100 → 80/10/10 ligand-grouped) | Precomputed ligand-grouped `split` (`0` overlap across 146 ligands; ~75.1/13.4/11.5%) |

---

## 5. Potential Incompatibilities with `train.py` and `EnVariationalDiffusion`

1. **`sampling_only_xtb_*` geometry provenance:** All 4,117 geometries are xTB 6.7.1 GFN2/GFN-FF ALPB(THF) constrained/steered MD snapshots (`n_sp_pending=4117`, `n_uma_converged=0`). The column name `coords_uma` is misleading — UMA optimization was skipped (`uma_opt_skipped=true`). Fine-tuning directly on these teaches an xTB MD distribution, not converged DFT/UMA minima or saddle points.
2. **`MultiDatasetV2` filename regex and sorting ([`units/data.py:558`](../../units/data.py)):**
   ```python
   self.raw_data_files = sorted(glob.glob(f"{root}/{self.name_regrex}"), key=lambda x: int(x.split('.')[-2].split('_')[-1]))
   ```
   - `bh_all_0.npy`, `bh_train_0.npy`, `bh_val_0.npy`, `bh_test_0.npy` all have integer sort key `0`. Broad globs like `bh_*_0.npy` or `*.npy` will silently mix/duplicate `all` and splits. Always pass an exact name (`"bh_train_0.npy"`).
   - Any extra `.` in the filename or missing `_<int>` suffix crashes with `ValueError`.
   - Note `train.py` only accepts a single `name_regrex` (for train+val) and single `test_name_regrex` (for test) — it has **no** separate `val_name_regrex`.
3. **`train.py` random split vs pre-defined ligand-grouped split ([`train.py:79-129`](../../train.py)):**
   - With `specific_test=false` (default in `train_hiegnn_unitslib_{1,2}GPU.json`), `train.py` shuffles and runs `get_idx_split()` randomly across graphs, **leaking the same ligand across train/val/test**.
   - With `specific_test=true` and `test_name_regrex="bh_test_0.npy"`, `train.py` still asserts `abs(train_ratio + valid_ratio - 1.0) < 1e-6` and randomly splits `name_regrex` into train and val. To honor all three ligand-grouped splits cleanly, either concatenate `train`+`val`? (still leaks ligand between train and val unless `data_enhance=True` is repurposed with `fn_id=ligand_id` for `get_fnidx_split`), or patch `train.py` to accept an explicit `val_name_regrex`.
4. **`link_rc=True` drops every covalent bond:** `new_edge_index` and `new_edge_attr` are empty `(2,0)` / `(0,5)` on **100%** of records (matching `ts_type="units"` in `gen_dataset_from_smiles`). Passing `link_rc=True` (as in `config/train_hiegnn_da.json` and `config/train_hiegnn_transtion1x.json`) replaces all molecular edges with empty tensors in `GraphEncoder`. Must use **`link_rc=False`** (as in `config/train_hiegnn_unitslib_*.json`).
5. **`reactive_atoms` length, padding, and angle truncation:**
   - Maximum observed `len(reactive_atoms)` is `7` ≤ `MAX_REACTIVE_ATOMS = 20` ([`units/data.py:31`](../../units/data.py)), padded with `-1`.
   - `gather_selected_nodes_and_compute_mean` ([`units/utils.py:346-371`](../../units/utils.py)) masks `-1` cleanly, so `use_rct_cent=True` will not crash — **except** for the 142 `L` records where placeholder `[0]` pools a random non-donor atom (methyl C / F / N / O) as the "reaction center".
   - `generate_rc_geometry_indices(sample_indices, max_bond_num=25, max_angle_num=25)` ([`units/data.py:374-395`](../../units/data.py)): for `k=7` (`1,121` records: 297 `amine_adduct`, 25 `BHE-TS`, 370 `DEP-TS-MTBD`, 429 `DEP-TS-tBuO`), `C(7, 2) = 21 ≤ 25` bonds fit, but **`C(7, 3) = 35 > 25` angles — 10 triplets are silently dropped** if `focus_reaction_center=True`.
6. **Loss of Pd coordination topology & per-atom charge:** Because `mol2graphinfo` discards per-atom formal charge and `units_dataset_pilot_*_clean` drops all Pd bonds, `GraphEncoder` (`use_context=True`, `use_rct_cent=True`) sees Pd as an **isolated atom** with `degree=0`, `valence=0`, and complex-averaged charge `chrg+3`. Only `HiEGNN`'s 3D `otf_graph` (`max_radius=5`, `max_neighbors=64` in [`train.py:182-184`](../../train.py)) sees Pd's spatial neighbors during denoising. Re-exporting from `smiles` (which keeps `->`/`<-`) with RDKit `DATIVE` bonds and/or custom `L_dative` vs `X_covalent` edge types would be required if 2D message passing over Pd coordination bonds is desired.
7. **Other minor codebase notes observed during audit:**
   - `units/data.py:36-37`: `ATOM_FEAT_DIMS` has 9 entries (omits `NUM_RADICAL_TYPES`), whereas `GraphEncoder` expects 10 node feature columns (`data.x[:, :-1]`).
   - `units/encoder/graph_encoder.py:191,193`: `F.dropout(..., training=True)` is hardcoded even at eval time (does not crash, adds stochasticity during validation/test when `enc_drop_ratio > 0`; default is `0.0`).
   - `units/data.py:29` note: `MultiDatasetV2` is not affected by `os.path.basename`, though `bh_all_0.npy` exceeds `notebook/process_dataset.ipynb`'s `maximum_oos` cutoff of 120 atoms (median `n_atoms` is 110 in `full_clean`, max is **224** — check GPU VRAM headroom beyond `batch_size=2`, which already used 7.8 GiB peak in the 2-step smoke test).
