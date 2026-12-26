import glob
import os
import re

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, label
from scipy.optimize import least_squares


ROI_PERCENTILE = 95
ROI_SMOOTH_SIGMA = 1.5
ROI_EDGE_EROSION_ITER = 1
ROI_CLIP_PERCENTILE = 99.5
ROI_KEEP_LARGEST_COMPONENT_ONLY = False
ROI_DILATION_ITER = 3

ROI_WEIGHT = 1.0
GLOBAL_WEIGHT = 0.1
EXPECTED_CHANNELS = 9
LAMBDA_LIST = np.array([0.1], dtype=np.float64)
CURRENT_BOUND_A = 3.5


def natural_key(text):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", text)]


def _find_unit_field_files(nifti_folder):
    """Find unit-field NIfTI files in either flat or channel-subfolder layouts."""
    field_files = []

    for channel_name in sorted(os.listdir(nifti_folder), key=natural_key):
        candidate = os.path.join(nifti_folder, channel_name)

        if os.path.isfile(candidate) and candidate.lower().endswith((".nii", ".nii.gz")):
            field_files.append(candidate)
        elif os.path.isdir(candidate):
            field_files.extend(
                glob.glob(os.path.join(candidate, f"{channel_name}_deltaFieldmap.nii*"))
            )
            field_files.extend(
                glob.glob(os.path.join(candidate, "*deltaFieldmap.nii*"))
            )

    return sorted(set(field_files), key=lambda path: natural_key(os.path.basename(path)))


def _load_binary_mask(mask_path, target_nii, label_name):
    """Load one BET mask and verify that it is already aligned to target B0."""
    if not mask_path or not os.path.isfile(mask_path):
        raise FileNotFoundError(f"{label_name} BET mask was not found: {mask_path}")

    mask_nii = nib.load(mask_path)

    if mask_nii.shape != target_nii.shape:
        raise ValueError(
            f"{label_name} BET mask shape mismatch: {mask_nii.shape}, "
            f"but target B0 shape is {target_nii.shape}."
        )

    if not np.allclose(mask_nii.affine, target_nii.affine, atol=1e-4):
        raise ValueError(
            f"{label_name} BET mask affine does not match target B0. "
            "Please use the registered mask in the same image space."
        )

    return mask_nii.get_fdata() > 0.5


def mask_aware_gaussian(data, valid_mask, sigma=1.5):
    """Gaussian smoothing without mixing zero-valued voxels outside valid_mask."""
    data = np.asarray(data, dtype=np.float64)
    valid_float = valid_mask.astype(np.float64)

    numerator = gaussian_filter(data * valid_float, sigma=sigma)
    denominator = gaussian_filter(valid_float, sigma=sigma)

    smoothed = np.zeros_like(data, dtype=np.float64)
    valid_denominator = denominator > 1e-8
    smoothed[valid_denominator] = (
        numerator[valid_denominator] / denominator[valid_denominator]
    )
    smoothed[~valid_mask] = 0.0

    return smoothed


def build_robust_roi_mask(
    b0_target,
    candidate_mask,
    percentile=ROI_PERCENTILE,
    smooth_sigma=ROI_SMOOTH_SIGMA,
    edge_erosion_iter=ROI_EDGE_EROSION_ITER,
    clip_percentile=ROI_CLIP_PERCENTILE,
    keep_largest_component=ROI_KEEP_LARGEST_COMPONENT_ONLY,
    dilation_iter=ROI_DILATION_ITER,
):
    """
    Extract a robust Top-(100-percentile)% ROI within candidate_mask only.

    candidate_mask must be the TMS BET ∩ reference BET brain intersection.
    """
    abs_b0 = np.abs(b0_target)

    if candidate_mask.shape != b0_target.shape:
        raise ValueError("candidate_mask shape does not match target B0 shape.")

    valid_mask = (
        candidate_mask.astype(bool)
        & np.isfinite(abs_b0)
        & (abs_b0 > 1e-6)
    )

    if not np.any(valid_mask):
        raise ValueError(
            "No valid target-field voxels inside TMS BET ∩ reference BET mask."
        )

    if edge_erosion_iter > 0:
        interior_mask = binary_erosion(
            valid_mask,
            iterations=edge_erosion_iter,
        )
        if not np.any(interior_mask):
            print("Warning: eroded brain mask is empty; using full brain mask.")
            interior_mask = valid_mask.copy()
    else:
        interior_mask = valid_mask.copy()

    clip_high = np.percentile(abs_b0[interior_mask], clip_percentile)

    roi_source = np.zeros_like(abs_b0, dtype=np.float64)
    roi_source[valid_mask] = np.clip(abs_b0[valid_mask], 0.0, clip_high)

    smooth_source = mask_aware_gaussian(
        roi_source,
        valid_mask=valid_mask,
        sigma=smooth_sigma,
    )

    threshold = np.percentile(smooth_source[interior_mask], percentile)
    roi_mask = (smooth_source >= threshold) & interior_mask

    if keep_largest_component:
        labels, n_labels = label(roi_mask.astype(np.uint8))
        if n_labels > 0:
            sizes = np.bincount(labels.ravel())[1:]
            roi_mask = labels == (np.argmax(sizes) + 1)

    if dilation_iter > 0:
        roi_mask = binary_dilation(roi_mask, iterations=dilation_iter)

    roi_mask &= valid_mask

    if not np.any(roi_mask):
        raise ValueError("ROI mask is empty after robust ROI extraction.")

    print("=" * 80)
    print("Robust ROI selection")
    print(f"Brain-intersection voxels     : {np.count_nonzero(candidate_mask)}")
    print(f"Valid target voxels           : {np.count_nonzero(valid_mask)}")
    print(f"Interior voxels               : {np.count_nonzero(interior_mask)}")
    print(f"Clip high                     : {clip_high:.3f} Hz")
    print(f"ROI percentile                : {percentile:.1f}")
    print(f"ROI threshold                 : {threshold:.3f} Hz")
    print(f"ROI voxels final              : {np.count_nonzero(roi_mask)}")
    print("=" * 80)

    return roi_mask.astype(np.uint8)


def build_common_roi_candidate_mask(b0_target, tms_mask, reference_mask):
    """Build the shared ROI candidate mask used by AS, SH, and Joint."""
    b0_target = np.asarray(b0_target)
    tms_mask = np.asarray(tms_mask, dtype=bool)
    reference_mask = np.asarray(reference_mask, dtype=bool)
    if tms_mask.shape != b0_target.shape or reference_mask.shape != b0_target.shape:
        raise ValueError("ROI candidate masks must match the target B0 shape.")
    return tms_mask & reference_mask & np.isfinite(b0_target)


def load_or_create_roi_mask(
    target_nii,
    b0_target,
    candidate_mask,
    roi_mask_path,
):
    roi_mask_path = os.fspath(roi_mask_path)
    roi_dir = os.path.dirname(os.path.abspath(roi_mask_path))
    os.makedirs(roi_dir, exist_ok=True)

    if os.path.isfile(roi_mask_path):
        roi_nii = nib.load(roi_mask_path)
        if roi_nii.shape != target_nii.shape:
            raise ValueError(
                f"ROI mask shape mismatch: {roi_nii.shape}, "
                f"but target B0 shape is {target_nii.shape}."
            )
        if not np.allclose(roi_nii.affine, target_nii.affine, atol=1e-4):
            raise ValueError("ROI mask affine does not match target B0.")
        roi_mask = roi_nii.get_fdata(dtype=np.float64) > 0.5
        if not np.any(roi_mask):
            raise ValueError("Existing ROI mask is empty.")
        if np.any(roi_mask & ~candidate_mask):
            raise ValueError(
                "Existing ROI mask is not contained in the current brain mask."
            )
        print(f"Reusing existing ROI mask: {roi_mask_path}")
        return roi_mask.astype(np.uint8), roi_mask_path

    roi_mask = build_robust_roi_mask(
        b0_target,
        candidate_mask=candidate_mask,
    )
    nib.save(
        nib.Nifti1Image(
            roi_mask.astype(np.uint8),
            target_nii.affine,
            target_nii.header,
        ),
        roi_mask_path,
    )
    print(f"Created ROI mask: {roi_mask_path}")
    return roi_mask.astype(np.uint8), roi_mask_path


def _improvement_percent(original, optimized):
    if abs(original) < 1e-12:
        return np.nan
    return 100.0 * (1.0 - optimized / original)


def run_active_shimming(
    target_b0_path,
    unit_fields_dir,
    tms_mask_path,
    reference_mask_path,
    progress_callback=None,
):
    """
    Active-shimming optimization within TMS BET ∩ reference BET.

    Corrected field:
        B_corrected = A @ currents + b

    Objective:
        sqrt((ROI_WEIGHT * ||ROI residual||)^2
             + (GLOBAL_WEIGHT * ||brain residual||)^2)
        + lambda * ||currents||

    ROI and global terms both use the brain-mask intersection. The ROI is the
    robust Top 5% target-field region within that intersection.
    """
    if progress_callback:
        progress_callback(2)

    from .TMS_coil_pattern import (
        validate_registered_difference,
        write_derived_field_metadata,
    )

    validate_registered_difference(
        target_b0_path,
        [tms_mask_path, reference_mask_path],
    )
    out_dir = os.path.dirname(os.path.abspath(target_b0_path)) or "."

    target_nii = nib.load(target_b0_path)
    b0_target = target_nii.get_fdata(dtype=np.float64)
    target_shape = b0_target.shape

    if b0_target.ndim != 3:
        raise ValueError(f"Target B0 must be 3D, but got shape {target_shape}.")

    if progress_callback:
        progress_callback(5)

    field_files = _find_unit_field_files(unit_fields_dir)
    if not field_files:
        raise ValueError(f"No unit-field NIfTI files found in: {unit_fields_dir}")
    if len(field_files) != EXPECTED_CHANNELS:
        raise ValueError(
            f"AS requires exactly {EXPECTED_CHANNELS} unit-field maps, "
            f"but found {len(field_files)} in {unit_fields_dir}."
        )

    print("=" * 80)
    print("Loaded unit-field files:")
    for field_file in field_files:
        print(f"  {field_file}")
    print("=" * 80)

    b0_list = []
    for index, field_path in enumerate(field_files):
        field_nii = nib.load(field_path)

        if field_nii.shape != target_shape:
            raise ValueError(
                f"Unit-field shape mismatch: {os.path.basename(field_path)} has "
                f"{field_nii.shape}, but target B0 has {target_shape}."
            )

        if not np.allclose(field_nii.affine, target_nii.affine, atol=1e-4):
            raise ValueError(
                f"Unit field is not aligned with target B0: "
                f"{os.path.basename(field_path)}"
            )

        unit_field = gaussian_filter(
            field_nii.get_fdata(dtype=np.float64),
            sigma=0.5,
        )
        b0_list.append(unit_field)

        if progress_callback:
            progress_callback(5 + int((index + 1) / len(field_files) * 10))

    b0_array = np.stack(b0_list, axis=-1)
    matrix_a = b0_array.reshape(-1, b0_array.shape[-1])
    vector_b = b0_target.ravel()
    n_channels = matrix_a.shape[1]

    # Use the registered intersection, not the full FOV.
    tms_bet_mask = _load_binary_mask(tms_mask_path, target_nii, "TMS")
    reference_bet_mask = _load_binary_mask(
        reference_mask_path,
        target_nii,
        "Reference",
    )

    brain_mask = (
        tms_bet_mask
        & reference_bet_mask
        & np.isfinite(b0_target)
        & np.all(np.isfinite(b0_array), axis=-1)
    )
    roi_candidate_mask = build_common_roi_candidate_mask(
        b0_target,
        tms_bet_mask,
        reference_bet_mask,
    )

    if not np.any(brain_mask):
        raise ValueError(
            "TMS BET ∩ reference BET is empty after finite-value filtering."
        )

    brain_mask_path = os.path.join(out_dir, "active_shim_brain_mask.nii.gz")
    nib.save(
        nib.Nifti1Image(
            brain_mask.astype(np.uint8),
            target_nii.affine,
            target_nii.header,
        ),
        brain_mask_path,
    )

    brain_flat = brain_mask.ravel()
    a_global = matrix_a[brain_flat, :]
    b_global = vector_b[brain_flat]

    if progress_callback:
        progress_callback(18)

    roi_mask_path = os.path.join(out_dir, "active_shim_roi_mask.nii.gz")
    roi_mask, roi_mask_path = load_or_create_roi_mask(
        target_nii=target_nii,
        b0_target=b0_target,
        candidate_mask=roi_candidate_mask,
        roi_mask_path=roi_mask_path,
    )

    roi_flat = roi_mask.ravel().astype(bool) & brain_flat
    a_roi = matrix_a[roi_flat, :]
    b_roi = vector_b[roi_flat]

    if progress_callback:
        progress_callback(25)

    bounds = (
        np.full(n_channels, -CURRENT_BOUND_A, dtype=np.float64),
        np.full(n_channels, CURRENT_BOUND_A, dtype=np.float64),
    )

    def field_loss(currents, lambda_reg):
        roi_residual = a_roi @ currents + b_roi
        roi_loss = ROI_WEIGHT * np.linalg.norm(roi_residual)

        # Evaluate the whole-brain term only within the registered brain intersection.
        global_residual = a_global @ currents + b_global
        global_loss = GLOBAL_WEIGHT * np.linalg.norm(global_residual)

        regularization = lambda_reg * np.linalg.norm(currents)
        return np.sqrt(roi_loss ** 2 + global_loss ** 2) + regularization

    def field_loss_residual(currents, lambda_reg):
        # least_squares minimizes the square of this one-element residual. The
        # square is monotonic for this non-negative objective, so its minimizer
        # minimizes the AS objective under current bounds.
        return np.array([field_loss(currents, lambda_reg)], dtype=np.float64)

    def field_loss_jac(currents, lambda_reg):
        roi_residual = a_roi @ currents + b_roi
        global_residual = a_global @ currents + b_global
        roi_norm = np.linalg.norm(roi_residual)
        global_norm = np.linalg.norm(global_residual)
        combined_norm = np.sqrt(
            (ROI_WEIGHT * roi_norm) ** 2
            + (GLOBAL_WEIGHT * global_norm) ** 2
        )
        numerator = (
            (ROI_WEIGHT ** 2) * (a_roi.T @ roi_residual)
            + (GLOBAL_WEIGHT ** 2) * (a_global.T @ global_residual)
        )
        gradient = numerator / max(combined_norm, np.finfo(float).eps)
        current_norm = np.linalg.norm(currents)
        if current_norm > np.finfo(float).eps:
            gradient = gradient + lambda_reg * currents / current_norm
        return gradient.reshape(1, -1)

    optimization_kwargs = {
        "method": "trf",
        "ftol": 1e-6,
        "xtol": 1e-6,
        "gtol": 1e-6,
        "max_nfev": 20000,
        "verbose": 0,
    }

    candidates = []
    for index, lambda_reg in enumerate(LAMBDA_LIST):
        result = least_squares(
            lambda currents: field_loss_residual(currents, lambda_reg),
            x0=np.zeros(n_channels, dtype=np.float64),
            bounds=bounds,
            jac=lambda currents: field_loss_jac(currents, lambda_reg),
            **optimization_kwargs,
        )

        print(f"AS function evaluations: {result.nfev}, status: {result.status}, {result.message}")
        if not result.success:
            print(
                f"Warning: AS optimization did not fully converge for "
                f"lambda={lambda_reg:g}: {result.message}. "
                "The last available solution will be used."
            )

        currents = result.x
        roi_rms = np.sqrt(np.mean((a_roi @ currents + b_roi) ** 2))
        global_rms = np.sqrt(np.mean((a_global @ currents + b_global) ** 2))

        candidates.append(
            {
                "lambda": lambda_reg,
                "currents": currents,
                "roi_rms": roi_rms,
                "global_rms": global_rms,
            }
        )

        if progress_callback:
            progress_callback(30 + int((index + 1) / len(LAMBDA_LIST) * 60))

    best = min(candidates, key=lambda item: item["roi_rms"])
    shim_currents = best["currents"]
    best_lambda = best["lambda"]

    corrected_flat = matrix_a @ shim_currents + vector_b
    corrected_field = corrected_flat.reshape(target_shape)

    roi_original = b_roi
    roi_optimized = corrected_flat[roi_flat]
    global_original = b_global
    global_optimized = corrected_flat[brain_flat]

    roi_original_rms = np.sqrt(np.mean(roi_original ** 2))
    roi_optimized_rms = np.sqrt(np.mean(roi_optimized ** 2))
    global_original_rms = np.sqrt(np.mean(global_original ** 2))
    global_optimized_rms = np.sqrt(np.mean(global_optimized ** 2))

    roi_original_std = np.std(roi_original)
    roi_optimized_std = np.std(roi_optimized)
    global_original_std = np.std(global_original)
    global_optimized_std = np.std(global_optimized)

    print("\n" + "=" * 80)
    print("Active shimming optimization statistics")
    print("Global region: TMS BET mask intersection Reference BET mask")
    print("=" * 80)
    print(f"{'Metric':<30} | {'Original':>12} | {'Optimized':>12} | {'Improvement (%)':>15}")
    print("-" * 80)
    print(
        f"{'ROI RMS (Hz)':<30} | {roi_original_rms:>12.2f} | "
        f"{roi_optimized_rms:>12.2f} | "
        f"{_improvement_percent(roi_original_rms, roi_optimized_rms):>15.1f}"
    )
    print(
        f"{'Brain RMS (Hz)':<30} | {global_original_rms:>12.2f} | "
        f"{global_optimized_rms:>12.2f} | "
        f"{_improvement_percent(global_original_rms, global_optimized_rms):>15.1f}"
    )
    print(
        f"{'ROI STD (Hz)':<30} | {roi_original_std:>12.2f} | "
        f"{roi_optimized_std:>12.2f} | "
        f"{_improvement_percent(roi_original_std, roi_optimized_std):>15.1f}"
    )
    print(
        f"{'Brain STD (Hz)':<30} | {global_original_std:>12.2f} | "
        f"{global_optimized_std:>12.2f} | "
        f"{_improvement_percent(global_original_std, global_optimized_std):>15.1f}"
    )
    print("=" * 80)

    print(f"\nOptimized shim currents (A), lambda = {best_lambda:.4e}:")
    for index, current in enumerate(shim_currents, start=1):
        print(f"ch{index}: {current:.3f} A")

    optimized_txt_path = os.path.join(out_dir, "shim_currents_optimized.txt")
    with open(optimized_txt_path, "w", encoding="utf-8") as output_file:
        output_file.write(",".join(f"{current:.6f}" for current in shim_currents))
        output_file.write("\n")

    optimized_field_path = os.path.join(
        out_dir,
        "TMS_coil_pattern_optimized.nii.gz",
    )
    nib.save(
        nib.Nifti1Image(
            corrected_field,
            target_nii.affine,
            target_nii.header,
        ),
        optimized_field_path,
    )
    write_derived_field_metadata(
        target_b0_path,
        optimized_field_path,
        "active_shimming_residual",
        [brain_mask_path, roi_mask_path],
    )

    print(f"Brain mask saved to: {brain_mask_path}")
    print(f"ROI mask saved to: {roi_mask_path}")
    print(f"Optimized currents saved to: {optimized_txt_path}")
    print(f"Optimized field saved to: {optimized_field_path}")

    if progress_callback:
        progress_callback(100)

    return shim_currents.tolist(), roi_mask_path, optimized_field_path
