# Fine-Tuning Mechanics for UniTS (`GraphEncoder` vs. `HiEGNN` Dynamics)

Research report for [BloomDlwlrma/UniTS#4](https://github.com/BloomDlwlrma/UniTS/issues/4). All claims are grounded directly in primary source files on `origin/main`. Note: the pretrained binary checkpoint `units_hiegnn/best_full_model.pth` is not checked into the workspace, so checkpoint schema claims are derived from the save/load code paths in `units/train.py`, `traj_sampling.py`, and `units/generate.py`.

## Executive Summary

- **No built-in resume/init support**: `train.py` always initializes fresh weights, optimizer, scheduler, and EMA copy (`deepcopy(model)`). Checkpoints saved by `units/train.py` store **EMA weights** (not raw weights) under `'model'`, alongside `'optim'`, `'scheduler'`, and `'epoch'`. Both `traj_sampling.py` and `units/generate.py` load `'model'` with `strict=False`.
- **Two `GraphEncoder` submodules** exist in `EnVariationalDiffusion` under `config/train_hiegnn_unitslib_1GPU.json`: `mol_encoder` (`use_context=True`, `context_node_nf=16`) and `rct_cent_encoder` (`use_rct_cent=True`, `rct_cent_node_nf=16`). Both use `LayerNorm` (no running stats), so freezing them via `requires_grad=False` avoids norm-buffer drift.
- **Confirmed bugs affecting freezing/eval and organometallic chemistry**:
  - `GraphEncoder.forward` hardcodes `F.dropout(..., training=True)` (latent no-op when `enc_drop_ratio=0.0`, active bug otherwise).
  - `units/data.py` omits `2` from `NUM_Hs_LST = [0, 1, 3, 4, 5]`, discards per-atom formal charge and radical counts (`FC_DICT` is dead code; `mol2graphinfo` broadcasts molecule-level `chrg+3` and `multi-1` to every atom), collides `L_dative` and `X_covalent` on `BondType.DATIVE` (index `4`), and collides GNN self-loops with `BondType.UNSPECIFIED` (index `5`, used for `link_rc` edges).
  - `Muon` crashes at `__init__` on UniTS due to a strict 2D-parameter check.
  - `units/train.py:test()` runs without `torch.no_grad()` and switches `EnVariationalDiffusion` from `l2` training loss (`t0_always=False`) to full VLB/NLL (`t0_always=True`), while `ReduceLROnPlateau` steps on **train** `avg_nll` instead of validation loss.

---

## (a) Checkpoint Structure & Loading Paths

### Saving (`units/train.py`)
`units/train.py:40-60` saves checkpoints only when `mode == 'validation'` on rank 0 (`train.py:357-363`):

- `best_full_model.pth` / `model_full_{epoch}.pth` — triggered when `np.mean(loss_epoch) < best_loss` (`units/train.py:40-50`), where `loss_epoch` is the unweighted diffusion MSE `loss_dict["error"].mean()` (`units/losses.py:21`, `units/train.py:29,32`).
- `best_rcfull_model.pth` / `model_rcfull_{epoch}.pth` — triggered when `np.mean(rc_loss_epoch) < best_rcloss` (`units/train.py:51-60`).
- Payload dictionary (`units/train.py:43,54`):
  ```python
  {'model': actual_model_ema.state_dict(), 'optim': optim.state_dict(), 'scheduler': scheduler.state_dict(), 'epoch': epoch}
  ```
- **EMA vs. raw weights**: Saved `'model'` weights are **always `actual_model_ema.state_dict()`** (with `ema_decay=0.999` in `config/train_hiegnn_unitslib_1GPU.json:41`). Raw `model` weights are never written to disk (`units/train.py:43,54`). When `args.ema_decay <= 0`, `model_ema` aliases `model` (`units/train.py:309-312`).
- **Missing state**: Checkpoints omit `best_loss`/`best_rcloss`, `gradnorm_queue`, RNG states, `ema_decay`, and optimizer-specific config. `args.npy` is saved separately once at startup (`train.py:337`).
- **Retention**: Keeps at most `args.n_keep_ckpt` (`5` in `unitslib` config) rolling `model_full_*.pth` and `model_rcfull_*.pth` files (`units/train.py:47-50,57-60`).

### Resume / Pretrained Init Support (`train.py`)
`train.py` has **no** checkpoint loading, resume, or fine-tuning flag:
- CLI accepts only `--config_file` (`train.py:46-49`).
- There is no `torch.load` or `load_state_dict` call anywhere in `train.py`.
- Model, optimizer (`get_optim`), scheduler, `gradnorm_queue`, and `model_ema = deepcopy(model)` are always created fresh (`train.py:180-312`).

### Inference Loading (`traj_sampling.py`, `units/generate.py`)
- `traj_sampling.py:185-186`:
  ```python
  model_params = torch.load(f"{eval_args.model_root}/{model_tag}/{eval_args.ckpt_file}")
  model.load_state_dict(model_params['model'], strict=False)
  ```
- `units/generate.py:121-122` uses the exact same pattern.
- Both load with **`strict=False`** (silently ignoring missing/unexpected keys) and omit `map_location` and `weights_only`.
- Both call `model.eval()` before inference (`traj_sampling.py:191`, `units/generate.py:123`).
- `traj_sampling.py:114-135` and `train.py:181-203` **hardcode** `HiEGNN_dynamics_DiffMM` arguments (`condition_time=True, time_embed_dim=4, add_fpfh=False, otf_graph=True, max_neighbors=64, max_radius=5, max_num_elements=90`), ignoring `args.condition_time`, `args.time_embed_dim`, and `args.add_fpfh`.

### Config Comparison (`1GPU` vs. `2GPU`)
`config/train_hiegnn_unitslib_1GPU.json` and `config/train_hiegnn_unitslib_2GPU.json` differ in only two fields: `batch_size` (`4` vs. `8`, line 9) and `tag` (`"units_lib_train"` vs. `"units_lib_train_2gpu"`, line 71). Both specify `use_context=true`, `context_node_nf=16`, `use_rct_cent=true`, `rct_cent_node_nf=16`, `mol_encoder_type="gcn"`, `rct_cent_encoder_type="gcn"`, `enc_num_layers=4`, `enc_JK="last"`, `enc_drop_ratio=0.0`, `enc_node_readout="sum"`, `rct_cent_readout="mean"`, `ema_decay=0.999`, `learning_rate=0.0005`, `optimizer_type="adamw"`, `scheduler_type="reduceonplateau"`, `lmax=8`, `mmax=2`. (`tot_steps` is hardcoded `8780000` in both but overwritten by `train.py:151`.)

---

## (b) `GraphEncoder` Submodules & Freezing Mechanics

### Submodules in `EnVariationalDiffusion` (`units/en_diffusion.py`)
`EnVariationalDiffusion.__init__` (`units/en_diffusion.py:338-346`) conditionally instantiates **two** separate `GraphEncoder` instances:
1. `self.mol_encoder` — created when `self.use_context` is `True` (`emb_dim=context_node_nf`, `gnn_type=mol_encoder_type`, `node_readout=enc_node_readout`).
2. `self.rct_cent_encoder` — created when `self.use_rct_cent` is `True` (`emb_dim=rct_cent_node_nf`, `gnn_type=rct_cent_encoder_type`, `node_readout=rct_cent_readout`, asserted `=='mean'` at `units/en_diffusion.py:299`).

In `forward()` (`units/en_diffusion.py:851-863`), `sample_traj_from_init()` (`990-1002`), `sample_traj()` (`1081-1092`), and `sample_traj_bk()` (`1151-1162`):
- Both receive `data.x[:, :-1]` (10 discrete atom feature columns; the 11th column, atomic number `Z`, is stripped), `data.edge_index`, and `data.edge_attr`.
- `rct_cent_encoder` requires `self.use_context` (`assert context is not None`, line 857); its node outputs are mean-pooled over `data.reactive_atoms` (`gather_selected_nodes_and_compute_mean`) and broadcast/concatenated onto `context` (`context` dim becomes `16 + 16 = 32` in the `unitslib` config).
- Both are passed into `HiEGNN_dynamics_DiffMM`, where `input_feat_dim = in_node_nf + context_node_nf + rct_cent_node_nf + time_embed_dim` (`units/hiegnn/model.py:54-56`), i.e., `11 + 16 + 16 + 4 = 47`, projected by `self.feat_bridge = nn.Linear(47, 32)` (`units/hiegnn/hiegnn.py:201`) and added to `x.embedding[:, 0, :]` (`units/hiegnn/hiegnn.py:411-413`).

### Interaction of Freezing (`requires_grad=False`) with Training Infrastructure

| Component | Source Location | Exact Behavior with Frozen `GraphEncoder` |
|---|---|---|
| `get_optim` (`AdamW`) | `units/utils.py:231-236` | Passes unfiltered `model.parameters()` with `amsgrad=True, weight_decay=1e-12`. PyTorch `AdamW` skips step and decoupled weight decay when `p.grad is None`, so frozen weights stay unchanged; still cleaner to filter `if p.requires_grad`. Note `HiEGNN.no_weight_decay()` (`units/hiegnn/hiegnn.py:474-495`) is **never called**. |
| `get_optim` (`Muon`) | `units/utils.py:237-239`, `units/optimizer.py:160-165,176-177` | **Crashes immediately in `Muon.__init__`** because it asserts `p.ndim == 2` for every parameter, whereas `LayerNorm`, biases, `gamma`, and 3D `SO3_LinearV2.weight` are 1D/3D. Even with param filtering, `Muon._init_group` skips `p.grad is None`. |
| `EMA.update_model_average` | `units/utils.py:38-41` | Zips `current_model.parameters()` and `ma_model.parameters()` unconditionally without checking `requires_grad`. If initialized identically (`deepcopy`), `old * beta + (1 - beta) * old` is mathematically constant but subject to **fp32 rounding drift** over thousands of steps (`beta=0.999`). Guarding on `requires_grad` or skipping frozen modules eliminates drift. |
| `gradient_clipping` | `units/utils.py:271-287`, `units/train.py:100-101` | Passes `actual_model.parameters()` to `clip_grad_norm_`, which ignores `p.grad is None`. Note `args.grad_clip_method` and `args.clip_grad_norm` in JSON configs are **ignored**; queue-based clipping is always used when `args.clip_grad` is `True`. |
| `model.train()` / `.eval()` | `units/train.py:13,70-71` | `train_epoch` calls `model_dp.train()` and `model.train()` at the top of every epoch, recursively resetting frozen `mol_encoder.eval()` / `rct_cent_encoder.eval()` back to `training=True`. Must re-apply `.eval()` inside `train_epoch` if encoder dropout is ever non-zero. |
| `LayerNorm` | `units/encoder/graph_encoder.py:180-183` | Despite the misleading comment `## List of batchnorms`, `GraphEncoder` uses **`torch.nn.LayerNorm`** exclusively (no running mean/var buffers). `HiEGNN` likewise uses only `LayerNorm` and `EquivariantRMSNormArraySphericalHarmonicsV2` (`units/hiegnn/hiegnn.py:112`, `units/hiegnn/dependencies/layer_norm.py:279-370`, `radial_function.py:24`, `transformer_block.py:167`). Freezing `requires_grad=False` cleanly freezes affine parameters with zero running-stat drift. |
| `DDP` | `train.py:290` | Instantiated with `find_unused_parameters=True`, so frozen submodules will not deadlock DDP reducers. |

---

## (c) Evaluation, Freezing & Hidden Side-Effect Bugs

### `GraphEncoder` (`units/encoder/graph_encoder.py`)
1. **Hardcoded `training=True` in `F.dropout`** (`units/encoder/graph_encoder.py:199,201`):
   ```python
   if layer == self.gnum_layer - 1:
       h = F.dropout(h, self.drop_ratio, training=True)
   else:
       h = F.dropout(F.relu(h), self.drop_ratio, training=True)
   ```
   Ignores `self.training` completely — dropout stays active during `model.eval()`, `test()`, `traj_sampling.py`, and frozen fine-tuning whenever `drop_ratio > 0`. In `config/train_hiegnn_unitslib_1GPU.json:84`, `enc_drop_ratio` is `0.0`, making it a **latent no-op** for that config, but any checkpoint/config with `enc_drop_ratio > 0` suffers stochastic evaluation and noisy frozen conditioning.
2. **Broken `JK='max'`** (`units/encoder/graph_encoder.py:207-209`): `torch.max(torch.cat(h_list, dim=0), dim=0)` returns a `(values, indices)` namedtuple rather than a tensor, crashing downstream code.
3. **Missing `else` branch for `node_readout`** (`units/encoder/graph_encoder.py:190-193`): any value other than `'sum'` or `'mean'` triggers `UnboundLocalError` on `x_emb`.
4. **Python lists for embedding references** (`units/encoder/graph_encoder.py:39,89,165-168`): `self.edge_embedding_lst` and `self.x_emedding_lst` (typo) are plain lists, though the underlying `nn.Embedding` modules are also bound directly as attributes (`self.x_embedding1..10`, `self.edge_embedding1..5`), so `state_dict()`, `.parameters()`, and `.to(device)` still track them properly.

### `HiEGNN_dynamics_DiffMM` & `HiEGNN` (`units/hiegnn/`)
5. **Unconfigurable non-zero dropout defaults** (`units/hiegnn/hiegnn.py:130-132`, `units/hiegnn/model.py:61-78`): `HiEGNN.__init__` defaults to `alpha_drop=0.1` and `drop_path_rate=0.05` (`proj_drop=0.0`), and `HiEGNN_dynamics_DiffMM.__init__` does not expose them. Both obey `self.training` properly (`transformer_block.py:176-178,295-296,535-538`, `drop.py:20,38,59`), so they are **always active during training** and off during `.eval()`.
6. **In-place dropout flag** (`units/hiegnn/dependencies/drop.py:73,114`): `EquivariantDropout` and `EquivariantDropoutArraySphericalHarmonics` pass `inplace=True` to `nn.Dropout(drop_prob, True)`. Inert while `proj_drop=0.0`, risky if enabled.
7. **Silent NaN zeroing** (`units/hiegnn/model.py:133-135`): if *any* element of `vel` is NaN, the entire batch output is replaced with zeros with only a `print()` warning.
8. **`_edges_dict` cache** (`units/hiegnn/model.py:52,88-92,144-162`): only used when `otf_graph=False`; `train.py:190` and `traj_sampling.py:121` hardcode `otf_graph=True`.
9. **Dynamic Wigner buffers** (`units/hiegnn/dependencies/so3.py:282-286`): `SO3_rotation[i].wigner` and `wigner_inv` are detached tensors overwritten on every forward pass (safe for single-GPU/DDP, unsafe for multi-threaded sharing).

### `EnVariationalDiffusion` & Training Loop (`units/en_diffusion.py`, `units/train.py`)
10. **Mutable `self.rc_bond_indices` / `self.rc_angle_indices` caching** (`units/en_diffusion.py:872-873`): stored as attributes on `self` inside `forward()` and read back in `compute_loss()` (`728,778,798`). Unsafe under `DataParallel` (`dp=True`); safe on single-GPU and DDP.
11. **Missing `self.epoch_ratio`** (`units/en_diffusion.py:673`): referenced when `time_sample_method == "dynamic_power"`, never defined or updated anywhere -> `AttributeError`.
12. **Train vs. eval `t0_always` and objective mismatch** (`units/en_diffusion.py:732-819,869-880`): during `train()` with `loss_type='l2'`, `forward()` uses `t0_always=False` (1 pass), `SNR_weight=1`, `neg_log_constants=0`, and `delta_log_px=0`. During `eval()`, it switches to `t0_always=True` (2 passes) with full VLB/NLL weighting. Meanwhile `units/train.py:27-35` **omits `with torch.no_grad():`** in `test()`, building full autograd graphs for both validation and test!
13. **`ReduceLROnPlateau` steps on train `avg_nll`** (`units/train.py:130-132`): instead of validation loss, it steps on the training epoch's mean `nll` (`loss_type='l2'` unweighted MSE + `kl_prior`).

---

## (d) Organometallic Pd Fine-Tuning Considerations

### Vocabulary & Embedding Coverage (`units/data.py`)

| Feature (`data.x` col) | Definition / Embedding Size | Pd Complex Case (`dataset/bh_dm_inputs/export_dm_inputs.py`) | Status / Collision |
|---|---|---|---|
| Symbol (col 0) | `ATOM_LST` (`NUM_ATOM_TYPE=65`, `units/data.py:21,39-44`) | H(0), C(1), N(2), O(3), F(5), P(7), Cl(8), Br(9), I(16), Pd(25) | **Covered** (all explicitly indexed). |
| Atomic number `Z` (col 10) | `nn.Embedding(90, ...)` (`train.py:193`, `hiegnn.py:203`, `input_block.py:61`, `transformer_block.py:114`) | H(1)..Pd(46)..I(53) | **Covered** (`max_num_elements=90`; note `HiEGNN` default `60` still fits I=53). |
| Degree (col 1) | `min(atom.GetDegree(), MAX_NEIGHBORS)` (`MAX_NEIGHBORS=10`, `NUM_DEGRESS_TYPE=11`, `units/data.py:22,45,233`) | Pd coord. 1–4, ligands ≤ 4 | **Covered**. |
| Formal charge (col 2) | `chrg + 3` (`NUM_FORMCHRG_TYPE=7`, `units/data.py:23,234`) | Anionic aryl C (`-1`), amido N (`-1`), halide (`-1`) | **Bug / information loss**: `FORMAL_CHARGE_LST` / `FC_DICT` (`units/data.py:81-82`) are **dead code**. `mol2graphinfo` writes **molecule-level total charge `chrg+3`** to every atom! Per-atom anionic vs. neutral donor charges are completely erased. |
| Hybridization (col 3) | `HYBRIDTYPE_LST` (`NUM_HYBRIDTYPE=6`, `units/data.py:24,49-50,235`) | SP/SP2/SP3/SP3D/SP3D2/UNSPECIFIED | **Covered** (Pd/unusual types fall back to `5=UNSPECIFIED`). |
| Chirality (col 4) | `CHIRAL_TAG_LST` (`NUM_CHIRAL_TYPE=3`, `units/data.py:25,46-48,236`) | CW/CCW/UNSPECIFIED | **Covered**. |
| Aromatic (col 5) | `0/1` (`NUM_AROMATIC_NUM=2`, `units/data.py:26,237`) | Aryl rings, NHC | **Covered**. |
| Total valence (col 6) | `VALENCE_LST=[0..6]` (`NUM_VALENCE_TYPE=7`, `units/data.py:27,52,238`) | C/N/P/halogens/Pd | **Partial**: values > 6 clip to index `6` (`VALENCE_DICT.get(..., 6)`). |
| Total Hs (col 7) | `NUM_Hs_LST=[0, 1, 3, 4, 5]` (`NUM_Hs_TYPE=5`, `units/data.py:28,54-55,239`) | `-CH2-`, primary amine `-NH2` (`total_num_hs=2`) | **Bug / collision**: **`2` is missing from `NUM_Hs_LST`**. Atoms with 2 Hs silently collide with fallback index `4` (`5` Hs)! |
| R/S CIP (col 8) | `RS_TAG_LST=["R","S","None"]` (`NUM_RS_TPYE=3`, `units/data.py:29,83-84,240`) | Stereocenters | **Covered**. |
| Radical / mult. (col 9) | `multi - 1` (`NUM_RADICAL_TYPES=5`, `units/data.py:30,241`) | NHC carbene C (`radical_electrons=2`, closed-shell singlet `multi=1`, `export_dm_inputs.py:181`) | **Bug / information loss**: `mol2graphinfo` stores **molecule-level spin multiplicity `multi-1`**, NOT `atom.GetNumRadicalElectrons()`. Closed-shell singlet NHC carbenes map to `0`, indistinguishable from ordinary carbons. |
| Bond type (edge col 0) | `BOND_TYPE_LST` (`NUM_BOND_TYPE=6`, `units/data.py:56-63,255`) | `L_dative` vs. `X_covalent` on Pd (`export_dm_inputs.py:5-7,171-174`); `link_rc` edges (`units/data.py:1192`) | **Two collisions**: (1) RDKit encodes both `L_dative` and `X_covalent` as `BondType.DATIVE` (index `4`). (2) `GCNConv`/`GINConv` self-loops set `self_loop_attr[:, 0] = NUM_BOND_TYPE - 1 = 5` (`units/encoder/graph_encoder.py:47,109`), colliding with `BondType.UNSPECIFIED` (index `5`). |

### Practical Fine-Tuning Guidance (Full FT vs. Frozen `GraphEncoder` vs. Scratch)
1. **Why compare Frozen `GraphEncoder` vs. Full FT vs. Scratch**:
   - In `unitslib` (`enc_drop_ratio=0.0`), freezing `mol_encoder` and `rct_cent_encoder` is clean (only `LayerNorm`s, no BatchNorm stats, `AdamW` skips `grad is None`, DDP uses `find_unused_parameters=True`). Still, explicitly enforce `.eval()` on frozen encoders after `model.train()` and skip frozen params inside `EMA.update_model_average` to prevent fp32 drift.
   - Because `units/data.py` drops per-atom formal charge, drops per-atom radical count, collides `L_dative`/`X_covalent` and `UNSPECIFIED`/self-loops, and maps `nH=2` -> index `4`, a **frozen** pretrained `GraphEncoder` cannot re-adapt embeddings for Pd coordination motifs that were rare or absent in `units_lib`. Comparing Frozen vs. Full FT directly tests whether pretrained 2D conditioning helps or bottlenecks Pd TS geometry learning.
2. **Pretrained weight loading**: Add explicit `--init_ckpt` loading with `map_location=device` and log `missing_keys`/`unexpected_keys` (prefer `strict=True` when matching `unitslib` architecture). Do **not** restore `ckpt['optim']` or `ckpt['scheduler']` when shifting domains from `units_lib` to organometallic Pd.
3. **EMA warm-start vs. reset**: Because `best_full_model.pth` stores **EMA weights**, initialize `model_ema = deepcopy(model)` **after** loading `ckpt['model']` (warm-start). Do not leave `model_ema` randomly initialized, or validation/saving will lag catastrophically at `ema_decay=0.999`. For fine-tuning on small Pd datasets, consider lower `ema_decay` (e.g., `0.99`–`0.995`) so EMA tracks adaptation faster.
4. **LR scaling & optimizer**:
   - Use **`AdamW`** (with `HiEGNN.no_weight_decay()` optional, or filtered trainable params); do **not** use `Muon` without rewriting param splitting for non-2D tensors.
   - Start fine-tuning below the scratch LR (`5e-4` in `config/train_hiegnn_unitslib_1GPU.json:39`), e.g. `5e-5`–`1e-4` for `dynamics` and either `0` (frozen) or `0.1×`–`1×` that for `mol_encoder` / `rct_cent_encoder` in Full FT.
   - Wrap `units/train.py:test()` in `with torch.no_grad():` and consider stepping `ReduceLROnPlateau` on **validation** loss (or using cosine/step decay) instead of train `avg_nll`.
   - Fix `units/encoder/graph_encoder.py:199,201` from `training=True` to `training=self.training` before ever running experiments with `enc_drop_ratio > 0`.
