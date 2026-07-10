#!/usr/bin/env python3
"""
isc_laterality.py
-----------------
Computes voxel-wise Inter-Subject Correlation (ISC) separately for left and
right hemispheres within a given ROI, then derives a Laterality Index (LI)
per subject using an iterative flip-correction procedure.

Expected input format (see adapter.py for conversion helpers):
  <data_dir>/
      <subject_id>.npy   # shape (2, V, T), dtype float32
                         #   axis-0 index 0 → left  hemisphere (V voxels, T TRs)
                         #   axis-0 index 1 → right hemisphere (V voxels, T TRs)
  V must equal the number of True voxels in both the L and R ROI mask files
  (they are assumed symmetric, i.e. same count on each side).

Usage:
  python isc_laterality.py \\
      --data_dir      /path/to/npy_files \\
      --roi           Broca \\
      --roi_maps_base /path/to/roi_maps \\
      --output_base   /path/to/results \\
      [--run_label    my_session] \\
      [--mode         li_count | li_strength] \\
      [--tr_mask_file /path/to/tr_mask.npy] \\
      [--trim         5] \\
      [--min_active_voxels 10]
"""

import argparse
import json
from datetime import datetime
from math import erf
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm

# ── tuneable constants (not paths) ──────────────────────────────────────────
FDR_Q        = 0.05   # Benjamini-Hochberg FDR threshold
FLIP_THRESH  = -0.2   # LI below this → subject is flagged for hemisphere flip
MAX_ITER     = 4      # maximum flip-correction iterations
# ────────────────────────────────────────────────────────────────────────────


# ── data loading ─────────────────────────────────────────────────────────────

def load_masks(roi: str, roi_maps_base: str):
    """
    Load symmetric binary ROI masks for left and right hemispheres.

    Expected file layout under roi_maps_base:
      <roi_maps_base>/<roi>/<roi>_Symmetric_L.nii.gz
      <roi_maps_base>/<roi>/<roi>_Symmetric_R.nii.gz

    Returns
    -------
    l_mask : np.ndarray, bool, shape of the NIfTI volume
    r_mask : np.ndarray, bool
    affine : (4, 4) np.ndarray
    """
    base   = Path(roi_maps_base) / roi
    l_path = base / f"{roi}_Symmetric_L.nii.gz"
    r_path = base / f"{roi}_Symmetric_R.nii.gz"

    for p in (l_path, r_path):
        if not p.exists():
            raise FileNotFoundError(f"ROI mask not found: {p}")

    img    = nib.load(l_path)
    l_mask = img.get_fdata().astype(bool)
    r_mask = nib.load(r_path).get_fdata().astype(bool)
    affine = img.affine

    if l_mask.sum() != r_mask.sum():
        raise ValueError(
            f"L mask ({l_mask.sum()} voxels) and R mask ({r_mask.sum()} voxels) "
            "differ in size — they must be symmetric."
        )

    return l_mask, r_mask, affine


def load_data(data_dir: str, tr_mask_file: str | None = None, trim: int = 5):
    """
    Load per-subject .npy files and return z-scored hemisphere arrays.

    Each .npy file must have shape (2, V, T).

    Parameters
    ----------
    data_dir     : directory containing one .npy file per subject
    tr_mask_file : optional path to a boolean .npy array of shape (T_full,)
                   selecting which TRs to retain; if None, `trim` TRs are
                   removed from each end.
    trim         : number of TRs to drop from start and end (default 5)

    Returns
    -------
    lh      : (N, V, T) float32   left-hemisphere data, z-scored per subject
    rh      : (N, V, T) float32   right-hemisphere data, z-scored per subject
    subjects: list[str]           subject IDs (file stems, sorted)
    T       : int                 number of retained TRs
    """
    files    = sorted(Path(data_dir).glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in: {data_dir}")

    subjects = [f.stem for f in files]
    sample   = np.load(files[0])

    if sample.ndim != 3 or sample.shape[0] != 2:
        raise ValueError(
            f"Expected shape (2, V, T) in {files[0]}, got {sample.shape}"
        )

    V, T_full = sample.shape[1], sample.shape[2]

    # ── TR selection ──────────────────────────────────────────────────────
    if tr_mask_file and Path(tr_mask_file).exists():
        tr_mask = np.load(tr_mask_file).astype(bool)
        if tr_mask.shape[0] != T_full:
            raise ValueError(
                f"TR mask length ({tr_mask.shape[0]}) != data T ({T_full})"
            )
        tr_idx = np.where(tr_mask)[0]
        print(f"TR mask loaded: {len(tr_idx)}/{T_full} TRs retained.")
    else:
        if T_full > 2 * trim:
            tr_idx = np.arange(trim, T_full - trim)
            print(f"Default trim: removed first/last {trim} TRs → "
                  f"{len(tr_idx)}/{T_full} retained.")
        else:
            print(f"Warning: T={T_full} too short to trim {trim} from each end. "
                  "Using all TRs.")
            tr_idx = np.arange(T_full)

    T  = len(tr_idx)
    lh = np.zeros((len(subjects), V, T), dtype=np.float32)
    rh = np.zeros((len(subjects), V, T), dtype=np.float32)

    for i, f in enumerate(tqdm(files, desc="Loading subjects")):
        arr    = np.load(f)
        lh[i]  = arr[0][:, tr_idx]
        rh[i]  = arr[1][:, tr_idx]

    # z-score each subject independently across time
    lh = (lh - lh.mean(axis=2, keepdims=True)) / (lh.std(axis=2, keepdims=True) + 1e-8)
    rh = (rh - rh.mean(axis=2, keepdims=True)) / (rh.std(axis=2, keepdims=True) + 1e-8)

    return lh, rh, subjects, T


# ── ISC computation ──────────────────────────────────────────────────────────

def build_group(lh_all, rh_all, i: int, flipped: set, good_mask: np.ndarray):
    """
    Construct the leave-one-out group for subject i.
    Subjects in `flipped` contribute their right-hemisphere data as the
    "left" signal (hemisphere swap correction).
    Subjects where good_mask is False are excluded entirely.
    """
    N       = len(lh_all)
    all_idx = np.arange(N)
    exclude = (all_idx == i) | (~good_mask)
    use_idx = all_idx[~exclude]

    group = []
    for j in use_idx:
        group.append(rh_all[j] if j in flipped else lh_all[j])

    return (np.array(group, dtype=np.float32)
            if group
            else np.empty((0, lh_all.shape[1], lh_all.shape[2]), dtype=np.float32))


def compute_isc(target: np.ndarray, group: np.ndarray):
    """
    Compute voxel-wise ISC between `target` (V, T) and each member of
    `group` (N_group, V, T), then aggregate with a one-sample t-test on
    Fisher-z-transformed correlations.

    Returns
    -------
    t : (V,) t-statistics
    p : (V,) one-tailed p-values (p for t > 0)
    """
    if group.shape[0] == 0:
        V = target.shape[0]
        return np.zeros(V, dtype=np.float32), np.ones(V, dtype=np.float32)

    t_dm  = target - target.mean(axis=1, keepdims=True)           # (V, T)
    g_dm  = group  - group.mean(axis=2, keepdims=True)            # (N, V, T)

    num   = np.einsum('vt,nvt->nv', t_dm, g_dm)                   # (N, V)
    denom = (np.sqrt((t_dm**2).sum(axis=1)) *
             np.sqrt((g_dm**2).sum(axis=2)))                       # (N, V)
    denom = np.where(denom < 1e-8, 1e-8, denom)

    r  = np.clip(num / denom, -0.99999, 0.99999)
    z  = 0.5 * np.log((1 + r) / (1 - r))                          # Fisher-z

    n  = z.shape[0]
    mz = z.mean(axis=0)
    sz = z.std(axis=0, ddof=1) + 1e-8
    t  = mz / (sz / np.sqrt(n))

    df     = n - 1
    z_stat = t * (1 - 1 / (4 * df)) / np.sqrt(1 + t**2 / (2 * df))

    erf_vec = np.vectorize(erf)
    p = np.where(z_stat > 0,
                 0.5 * (1.0 - erf_vec(z_stat / np.sqrt(2.0))),
                 1.0)

    return t.astype(np.float32), p.astype(np.float32)


# ── multiple-testing correction ──────────────────────────────────────────────

def bh_fdr(p: np.ndarray, q: float = FDR_Q) -> np.ndarray:
    """Benjamini-Hochberg FDR correction. Returns boolean significance mask."""
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=bool)
    idx = np.argsort(p)
    thr = q * (np.arange(1, n + 1) / n)
    sig = p[idx] <= thr
    if not sig.any():
        return np.zeros(n, dtype=bool)
    cutoff      = np.where(sig)[0].max()
    mask        = np.zeros(n, dtype=bool)
    mask[idx[:cutoff + 1]] = True
    return mask


def get_active(t_l, p_l, t_r, p_r):
    active_l = bh_fdr(p_l) & (t_l > 0)
    active_r = bh_fdr(p_r) & (t_r > 0)
    return active_l, active_r


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="ISC-based hemispheric laterality analysis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # ── required ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--data_dir", required=True,
        help="Directory containing per-subject .npy files (shape 2×V×T)."
    )
    parser.add_argument(
        "--roi", required=True, choices=["Broca", "Wernicke"],
        help="ROI to analyse."
    )
    parser.add_argument(
        "--roi_maps_base", required=True,
        help=(
            "Root directory for ROI mask NIfTIs. "
            "Expected layout: <roi_maps_base>/<roi>/<roi>_Symmetric_{L,R}.nii.gz"
        )
    )
    parser.add_argument(
        "--output_base", required=True,
        help="Root directory where results are written."
    )

    # ── optional ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--run_label", default=None,
        help=(
            "Human-readable label for this analysis run "
            "(used in the output folder name). "
            "Defaults to the basename of --data_dir."
        )
    )
    parser.add_argument(
        "--mode", default="li_count",
        choices=["li_count", "li_strength"],
        help=(
            "Which LI metric drives the flip-correction decision. "
            "'li_count'    uses the active-voxel ratio; "
            "'li_strength' uses the summed t-statistic ratio."
        )
    )
    parser.add_argument(
        "--tr_mask_file", default=None,
        help=(
            "Path to a boolean .npy array of shape (T_full,) that selects "
            "which TRs to include. If omitted, --trim is used instead."
        )
    )
    parser.add_argument(
        "--trim", type=int, default=5,
        help=(
            "Number of TRs to drop from the start AND end of each run "
            "when no --tr_mask_file is supplied."
        )
    )
    parser.add_argument(
        "--min_active_voxels", type=int, default=None,
        help=(
            "Subjects whose total active voxels (L + R) fall below this "
            "threshold are excluded from the group ISC. "
            "If omitted, all subjects are included."
        )
    )

    args = parser.parse_args()

    # ── output directory ──────────────────────────────────────────────────
    run_label = args.run_label or Path(args.data_dir).name
    out_dir   = (
        Path(args.output_base)
        / f"li_results_{args.roi.lower()}_{args.mode.lower()}"
        / run_label
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results will be written to: {out_dir}")

    # ── load ──────────────────────────────────────────────────────────────
    l_mask, r_mask, affine = load_masks(args.roi, args.roi_maps_base)
    lh_all, rh_all, subjects, T = load_data(
        args.data_dir, args.tr_mask_file, args.trim
    )

    N         = len(subjects)
    flipped   = set()
    good_mask = np.ones(N, dtype=bool)
    min_active = args.min_active_voxels
    flip_map  = {}          # subject → iteration in which it was flipped

    # ── iterative flip-correction ─────────────────────────────────────────
    results  = []
    for iteration in range(1, MAX_ITER + 1):
        results = []

        for i in tqdm(range(N), desc=f"ISC — iteration {iteration}/{MAX_ITER}"):
            group = build_group(lh_all, rh_all, i, flipped, good_mask)

            t_l, p_l = compute_isc(lh_all[i], group)
            t_r, p_r = compute_isc(rh_all[i], group)

            active_l, active_r = get_active(t_l, p_l, t_r, p_r)

            Lc = int(active_l.sum())
            Rc = int(active_r.sum())
            Ls = float(t_l[active_l].sum()) if Lc > 0 else 0.0
            Rs = float(t_r[active_r].sum()) if Rc > 0 else 0.0

            li_count    = (Lc - Rc) / (Lc + Rc) if (Lc + Rc) > 0 else 0.0
            li_strength = (Ls - Rs) / (Ls + Rs) if (Ls + Rs) > 0 else 0.0

            results.append({
                "li_count":    float(li_count),
                "li_strength": float(li_strength),
                "L_count":     Lc,
                "R_count":     Rc,
                "t_l":         t_l,
                "t_r":         t_r,
                "active_l":    active_l,
                "active_r":    active_r,
            })

        # update good_mask based on active voxels
        if min_active is not None:
            active_total = np.array([r["L_count"] + r["R_count"] for r in results])
            good_mask    = active_total >= min_active
            n_excluded   = int((~good_mask).sum())
            if n_excluded:
                print(f"  Excluded {n_excluded} subjects with < {min_active} active voxels.")

        to_flip = [
            i for i, r in enumerate(results)
            if r[args.mode] < FLIP_THRESH and i not in flipped
        ]

        if not to_flip:
            print(f"Converged after {iteration} iteration(s).")
            break

        print(f"  Flipping {len(to_flip)} subject(s) in iteration {iteration}.")
        for i in to_flip:
            flipped.add(i)
            flip_map[subjects[i]] = iteration
    else:
        print(f"Warning: reached MAX_ITER ({MAX_ITER}) without full convergence.")

    # ── save per-subject NIfTIs ───────────────────────────────────────────
    rows = []
    for i, (sub, res) in enumerate(zip(subjects, results)):
        active_l, active_r = res["active_l"], res["active_r"]
        t_l,      t_r      = res["t_l"],      res["t_r"]

        vol_l_bin = np.zeros(l_mask.shape, dtype=np.uint8)
        vol_r_bin = np.zeros(r_mask.shape, dtype=np.uint8)
        vol_l_t   = np.zeros(l_mask.shape, dtype=np.float32)
        vol_r_t   = np.zeros(r_mask.shape, dtype=np.float32)

        vol_l_bin[l_mask] = active_l
        vol_r_bin[r_mask] = active_r
        vol_l_t[l_mask]   = t_l
        vol_r_t[r_mask]   = t_r

        nib.save(nib.Nifti1Image(vol_l_bin, affine), out_dir / f"{sub}_active_L.nii.gz")
        nib.save(nib.Nifti1Image(vol_r_bin, affine), out_dir / f"{sub}_active_R.nii.gz")
        nib.save(nib.Nifti1Image(vol_l_t,   affine), out_dir / f"{sub}_t_L.nii.gz")
        nib.save(nib.Nifti1Image(vol_r_t,   affine), out_dir / f"{sub}_t_R.nii.gz")

        rows.append({
            "subject":     sub,
            "LI_count":    res["li_count"],
            "LI_strength": res["li_strength"],
            "active_L":    res["L_count"],
            "active_R":    res["R_count"],
            "was_flipped": i in flipped,
            "excluded":    not good_mask[i],
        })

    pd.DataFrame(rows).to_csv(out_dir / "laterality_results.csv", index=False)

    # ── metadata ──────────────────────────────────────────────────────────
    meta = {
        "roi":                args.roi,
        "run_label":          run_label,
        "n_subjects":         N,
        "n_excluded":         int((~good_mask).sum()),
        "fdr_q":              FDR_Q,
        "flip_threshold":     FLIP_THRESH,
        "mode":               args.mode,
        "min_active_voxels":  min_active,
        "iterations_run":     iteration,
        "converged":          len(to_flip) == 0,
        "flipped_subjects":   len(flipped),
        "TR_retained":        int(T),
        "TR_mask_used":       bool(args.tr_mask_file),
        "TR_trim_applied":    args.trim if not args.tr_mask_file else "custom_mask",
        "timestamp":          datetime.now().isoformat(),
        "flipped_in_iteration": {
            sub: flip_map[sub] for sub in subjects if sub in flip_map
        },
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nDone. {N} subjects processed, {len(flipped)} flipped.")
    print(f"Results: {out_dir}")


if __name__ == "__main__":
    main()