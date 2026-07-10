# `compute_nat_li.py` — README

This documents **only** `compute_nat_li.py` — the one script actually
available. Its own docstring identifies it internally as `isc_laterality.py`.
No conversion/adapter script is included here; the sections below describe,
generically, what has to be prepared before running it and what has to be
done afterward — they are not documentation for any other script, because
no such script is present.

---

## What it does

For each subject, computes voxel-wise Inter-Subject Correlation (ISC)
separately for the left and right hemispheres of a region of interest
(ROI), determines which voxels show statistically significant ISC (FDR
correction), and derives a Laterality Index (LI) from the count and
strength of significant voxels on each side. Subjects whose LI looks
strongly right-lateralized are assumed to have their hemisphere labels
swapped and are corrected via an iterative flip procedure (up to 4 passes)
before final results are written out.

## Dependencies

```bash
pip install numpy nibabel pandas tqdm
```
Standard library only otherwise: `argparse`, `json`, `datetime`, `math.erf`, `pathlib`.

---

## Before running this script: what you need to prepare yourself

`compute_nat_li.py` does **not** touch raw fMRI data at all — it only reads
already-prepared `.npy` arrays and ROI mask NIfTIs. There is no included
script for this preparation step; you (or your own existing preprocessing
pipeline) need to produce the following:

### 1. Symmetric ROI masks
For each ROI you want to analyze (the script only accepts `Broca` or
`Wernicke` as the `--roi` value), you need two binary NIfTI mask files:
```
<roi_maps_base>/
    Broca/
        Broca_Symmetric_L.nii.gz
        Broca_Symmetric_R.nii.gz
    Wernicke/
        Wernicke_Symmetric_L.nii.gz
        Wernicke_Symmetric_R.nii.gz
```
- L and R masks **must contain exactly the same number of `True` voxels**
  — the script raises an error otherwise. In practice this means the masks
  need to be anatomically mirror-symmetric, voxel-for-voxel, since the
  script later compares left-hemisphere and right-hemisphere data at
  matching voxel *indices* (not matching anatomical coordinates).
- Both masks must be in the same volume space/resolution as whatever
  timeseries data you extract voxels from.

### 2. Per-subject data arrays
For every subject, produce one `.npy` file:
```
data_dir/
    sub-001.npy   # shape (2, V, T), dtype float32
    sub-002.npy
    ...
```
To build each file yourself:
1. Take that subject's preprocessed fMRI timeseries (motion-corrected,
   registered to the same space as the ROI masks, etc. — this script
   assumes preprocessing is already done).
2. Extract the voxel timeseries that fall inside the **left** ROI mask →
   array of shape `(V, T)`.
3. Extract the voxel timeseries that fall inside the **right** ROI mask →
   another array of shape `(V, T)`.
4. Stack them as `[left, right]` along a new first axis → shape `(2, V, T)`.
5. Save as `float32` with `np.save()`, naming the file after the subject ID
   (the filename stem becomes the subject's ID everywhere in the output).
6. `V` here must equal the `True`-voxel count of your ROI masks (both
   sides), and `T` should be the *full, untrimmed* number of timepoints —
   trimming/TR-selection happens inside `compute_nat_li.py`, not before.

### 3. (Optional) a TR-selection mask
If you don't want the default "drop the first/last N TRs" behavior, you can
instead prepare a boolean `.npy` array of shape `(T_full,)` where index `i`
is `True` if TR `i` should be kept, and pass it via `--tr_mask_file`.

---

## Running the script

```bash
python compute_nat_li.py \
    --data_dir      /path/to/npy_files \
    --roi           Broca \
    --roi_maps_base /path/to/roi_maps \
    --output_base   /path/to/results \
    [--run_label    my_session] \
    [--mode         li_count | li_strength] \
    [--tr_mask_file /path/to/tr_mask.npy] \
    [--trim         5] \
    [--min_active_voxels 10]
```

| Argument | Required | Default | Meaning |
|---|---|---|---|
| `--data_dir` | ✅ | — | Directory of the per-subject `.npy` files you prepared above |
| `--roi` | ✅ | — | `Broca` or `Wernicke` only (hardcoded choices) |
| `--roi_maps_base` | ✅ | — | Root dir for the ROI mask NIfTIs |
| `--output_base` | ✅ | — | Root dir for results |
| `--run_label` | ❌ | basename of `--data_dir` | Sub-folder name for this run's outputs |
| `--mode` | ❌ | `li_count` | Which LI (`li_count`/`li_strength`) drives the flip decision |
| `--tr_mask_file` | ❌ | `None` | Boolean `.npy`, shape `(T_full,)`. Overrides `--trim` if the file exists |
| `--trim` | ❌ | `5` | TRs dropped from each end when no `--tr_mask_file` is given |
| `--min_active_voxels` | ❌ | `None` | Subjects below this active-voxel total are excluded as group-reference contributors |

## Algorithm, step by step (verified from source)

**1. Load masks** — `load_masks()` loads L/R NIfTI masks, casts to boolean,
confirms equal voxel counts. The affine used for all output NIfTIs comes
from the **left** mask file.

**2. Load data and select TRs** — `load_data()` reads every `.npy` (subject
list = sorted `*.npy` file stems), then:
- TR selection: use `--tr_mask_file` if given and it exists (length must
  equal `T_full`); otherwise drop the first/last `--trim` TRs from each end
  (skipped with a warning if `T_full <= 2*trim`).
- Z-score each subject, each hemisphere, independently across time:
  `(x - mean) / (std + 1e-8)` — population std (`ddof=0`).

**3. Iterative flip-correction loop** (up to `MAX_ITER = 4` passes). Each pass:

  a. **Build each subject's leave-one-out reference group** (`build_group`):
     every other non-excluded subject `j` contributes `rh[j]` if currently
     flagged "flipped," else `lh[j]`. **The same group is used to test both
     the target's left and right hemisphere data** — "right-hemisphere ISC"
     for subject `i` correlates `i`'s right-hemisphere timeseries against a
     group built from *other* subjects' (normally) left-hemisphere
     timeseries at the same voxel index.

  b. **Compute ISC** (`compute_isc`) for `(lh[i], group)` and `(rh[i], group)`:
     1. Demean target and each group member over time.
     2. Voxel-wise Pearson `r` (each voxel compared only to itself across
        subjects, not spatially).
     3. Clip `r` to `[-0.99999, 0.99999]`.
     4. Fisher-z: `z = 0.5 * ln((1+r)/(1-r))`.
     5. One-sample t-test across the group per voxel:
        `t = mean(z) / (std(z, ddof=1)/sqrt(n))`, `df = n - 1`.
     6. Approximate t→normal conversion:
        `z_stat = t * (1 - 1/(4*df)) / sqrt(1 + t^2/(2*df))` — an
        approximation, not an exact t-CDF; most accurate for larger groups.
     7. One-tailed p-value (testing ISC > 0):
        `p = 0.5*(1 - erf(z_stat/sqrt(2)))` if `z_stat > 0`, else `p = 1.0`.

  c. **FDR correction** (`bh_fdr`): Benjamini-Hochberg step-up at `q = 0.05`.

  d. **"Active" voxels** = FDR-significant **and** `t > 0`, per side.

  e. **Per-subject LI**:
     ```
     LI_count    = (L_count - R_count) / (L_count + R_count)              # 0 if denom 0
     LI_strength = (L_strength - R_strength) / (L_strength + R_strength)  # 0 if denom 0
     ```
     where `*_strength` is the sum of t-values over active voxels.

  f. **Update exclusion mask**: if `--min_active_voxels` is set, subjects
     under it are excluded as reference contributors for the *next*
     iteration (their own LI is still computed).

  g. **Flip decision**: any subject with `results[--mode] < -0.2` not
     already flagged is added to the flipped set.

  h. **Converge or continue**: stop if no new subject needed flipping;
     otherwise repeat (flip changes group composition, so all subjects are
     recomputed).

> **Caveat:** if `MAX_ITER` (4) is reached without converging, the script
> still saves results from *before* applying that final iteration's flips —
> so `was_flipped`/`flipped_subjects` can list subjects whose flip was never
> reflected in the saved LI numbers. Always check
> `metadata.json["converged"]`.

**4. Save outputs.**

## Outputs

Directory: `<output_base>/li_results_<roi_lower>_<mode_lower>/<run_label>/`

| File | Content |
|---|---|
| `<subject>_active_L.nii.gz` / `_active_R.nii.gz` | uint8 binary mask of significant voxels, full volume space |
| `<subject>_t_L.nii.gz` / `_t_R.nii.gz` | float32 ISC t-statistic map |
| `laterality_results.csv` | one row per subject: `subject`, `LI_count`, `LI_strength`, `active_L`, `active_R`, `was_flipped`, `excluded` |
| `metadata.json` | `roi`, `run_label`, `n_subjects`, `n_excluded`, `fdr_q`, `flip_threshold`, `mode`, `min_active_voxels`, `iterations_run`, `converged`, `flipped_subjects`, `TR_retained`, `TR_mask_used`, `TR_trim_applied`, `timestamp`, `flipped_in_iteration` |

## Hardcoded constants (no CLI flag — edit source to change)
| Constant | Value | Meaning |
|---|---|---|
| `FDR_Q` | `0.05` | Benjamini-Hochberg q threshold |
| `FLIP_THRESH` | `-0.2` | LI below this triggers a flip |
| `MAX_ITER` | `4` | Maximum flip-correction passes |

---

## After running this script: what's left to get to a "final" LI

The CSV already contains a per-subject LI for every subject — but a few
manual steps remain before treating those numbers as final, analysis-ready
values. None of these are automated by the script:

1. **Check convergence.** Open `metadata.json` and confirm
   `"converged": true`. If it's `false`, the run hit the 4-iteration cap —
   per the caveat above, some flips may not be reflected in the saved LI
   values, so treat that run with caution (e.g., re-examine which subjects
   are in `flipped_in_iteration` with iteration `4`).

2. **Pick your primary LI metric.** The script always writes both
   `LI_count` and `LI_strength` — `--mode` only controls which one drives
   the *flip-correction* decision internally. You need to decide (ideally
   before looking at results) which column is your actual outcome measure.

3. **Decide how to treat excluded subjects.** Rows with `excluded = True`
   (only populated if you passed `--min_active_voxels`) were dropped as
   reference contributors but still got their own LI computed from a
   smaller reference group. Decide whether to drop them from downstream
   group statistics, keep them with a flag, or re-run without the
   threshold.

4. **Review flipped subjects individually.** For each `was_flipped = True`
   subject, it's worth sanity-checking (e.g., via the `_active_L`/`_active_R`
   NIfTI maps) that this reflects genuine atypical lateralization rather
   than a data-quality issue that happened to push LI below −0.2.

5. **Combine across ROIs/runs if needed.** Each ROI/mode/run_label
   combination produces its own output folder and its own
   `laterality_results.csv`. If you're analyzing multiple ROIs (e.g. Broca
   and Wernicke) or comparing modes, you'll need to merge the relevant CSVs
   yourself (e.g. on `subject`) to get one combined table.

6. **Run your actual statistics.** The script stops at per-subject LI
   values — any group-level analysis (mean LI vs. 0, group comparisons,
   correlations with behavioral measures, etc.) is a separate step you do
   afterward in your own analysis environment (R, Python, JASP, etc.),
   using the `LI_count`/`LI_strength` columns as input.

7. **Optional QC pass.** Load the `_active_L`/`_active_R`/`_t_L`/`_t_R`
   NIfTIs in a viewer to confirm the significant-voxel patterns look
   anatomically sensible before trusting the summary numbers.
