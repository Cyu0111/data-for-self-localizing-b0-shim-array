import nibabel as nib
import numpy as np
import os
import json
from scipy.ndimage import gaussian_filter


APPLY_GAUSSIAN = False


GAUSSIAN_SIGMA = 0.5


def _require_same_grid(reference_img, other_img, label, atol=1e-4):
    """Require identical voxel grids, not merely identical array dimensions."""
    if reference_img.shape[:3] != other_img.shape[:3]:
        raise ValueError(
            f"{label} shape mismatch: {other_img.shape[:3]} vs "
            f"{reference_img.shape[:3]}"
        )
    if not np.allclose(reference_img.affine, other_img.affine, atol=atol, rtol=1e-6):
        raise ValueError(
            f"{label} affine mismatch. Resample both inputs onto the same "
            "registration-reference grid before subtraction."
        )


def _metadata_path(nifti_path):
    path = str(nifti_path)
    if path.endswith(".nii.gz"):
        return path[:-7] + "_processing.json"
    if path.endswith(".nii"):
        return path[:-4] + "_processing.json"
    return path + "_processing.json"


def validate_registered_difference(nifti_path, required_mask_paths=None):
    if not nifti_path or not os.path.isfile(nifti_path):
        raise ValueError(f"Registered field is missing: {nifti_path}")
    image = nib.load(nifti_path)
    metadata_path = _metadata_path(nifti_path)
    if os.path.isfile(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)
        recorded_shape = metadata.get("shape")
        recorded_affine = metadata.get("affine")
        if recorded_shape and tuple(recorded_shape) != tuple(image.shape[:3]):
            raise ValueError(f"Field shape does not match its processing metadata: {nifti_path}")
        if recorded_affine is not None and not np.allclose(
            np.asarray(recorded_affine, dtype=np.float64),
            image.affine,
            atol=1e-4,
            rtol=1e-6,
        ):
            raise ValueError(f"Field affine does not match its processing metadata: {nifti_path}")
    else:
        metadata = {
            "space": "registration_reference",
            "shape": list(image.shape[:3]),
            "affine": np.asarray(image.affine).tolist(),
            "orientation": list(nib.aff2axcodes(image.affine)),
            "registered_common_masks": [],
            "metadata_status": "legacy_nifti_without_processing_sidecar",
        }
    for mask_path in required_mask_paths or []:
        if not mask_path or not os.path.isfile(mask_path):
            raise ValueError(f"Selected analysis mask is missing: {mask_path}")
        mask_image = nib.load(mask_path)
        _require_same_grid(image, mask_image, f"Selected analysis mask {mask_path}")
    return metadata


def write_derived_field_metadata(
    source_path,
    output_path,
    operation,
    additional_mask_paths=None,
):
    """Propagate reference-space provenance through SH/AS/Joint outputs."""
    metadata = dict(validate_registered_difference(source_path))
    output_image = nib.load(output_path)
    masks = list(metadata.get("registered_common_masks", []))
    for path in additional_mask_paths or []:
        absolute = os.path.abspath(path)
        if absolute not in masks:
            masks.append(absolute)
    metadata.update(
        {
            "derived_from": os.path.abspath(source_path),
            "operation": operation,
            "shape": list(output_image.shape[:3]),
            "affine": np.asarray(output_image.affine).tolist(),
            "orientation": list(nib.aff2axcodes(output_image.affine)),
            "registered_common_masks": masks,
            "gaussian_applied_to_saved_data": False,
        }
    )
    output_metadata = _metadata_path(output_path)
    with open(output_metadata, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)
    return output_metadata


def mask_aware_gaussian_smooth(data, mask, sigma=0.8):
    mask = mask.astype(np.float64)
    data = data.astype(np.float64)

    numerator = gaussian_filter(data * mask, sigma=sigma)
    denominator = gaussian_filter(mask, sigma=sigma)

    out = np.zeros_like(data, dtype=np.float64)

    valid = denominator > 1e-8
    out[valid] = numerator[valid] / denominator[valid]

    out[mask <= 0.5] = 0.0

    return out


def execute_subtraction(
    file1_p,
    file2_p,
    masks_list,
    output_p,
    z_range=(10, 75),
    require_masks=True,
):

    try:

        img1 = nib.load(file1_p)
        img2 = nib.load(file2_p)

        data1 = img1.get_fdata().astype(np.float64)
        data2 = img2.get_fdata().astype(np.float64)

        _require_same_grid(img1, img2, "File B")

        final_mask = np.ones(data1.shape, dtype=bool)
        used_masks = []

        print("=" * 80)
        print(">> execute_subtraction: REGISTERED COMMON-SPACE MODE")
        print(f">> File A: {file1_p}")
        print(f">> File B: {file2_p}")

        for m_path in masks_list:
            if not m_path:
                if require_masks:
                    raise FileNotFoundError("A required registered/common mask path is empty.")
                continue
            if not os.path.exists(m_path):
                raise FileNotFoundError(f"Required mask not found: {m_path}")

            mask_img = nib.load(m_path)
            _require_same_grid(img1, mask_img, f"Mask {os.path.basename(m_path)}")
            mask_data = mask_img.get_fdata()
            current_mask = np.isfinite(mask_data) & (mask_data > 0.5)
            if not np.any(current_mask):
                raise ValueError(f"Mask is empty: {m_path}")
            final_mask &= current_mask
            used_masks.append(os.path.abspath(m_path))
            print(f">> Registered/common mask used: {m_path}")
            print(f"   mask voxels: {np.count_nonzero(current_mask)}")

        if require_masks and not used_masks:
            raise ValueError("Subtraction requires registered masks in reference space.")
        roi = final_mask & np.isfinite(data1) & np.isfinite(data2)
        if not np.any(roi):
            raise ValueError("Reliable mask intersection is empty.")

        diff_data = np.zeros_like(data1, dtype=np.float64)
        diff_data[roi] = (data1[roi] - data2[roi]) * 42.58 * 5.0

        print(f">> data1 min/max: {np.nanmin(data1):.6f}, {np.nanmax(data1):.6f}")
        print(f">> data2 min/max: {np.nanmin(data2):.6f}, {np.nanmax(data2):.6f}")
        print(
            f">> reliable intersection voxels: {np.count_nonzero(roi)}"
        )
        print(
            f">> before gaussian output min/max/mean/std: "
            f"{np.nanmin(diff_data):.6f}, "
            f"{np.nanmax(diff_data):.6f}, "
            f"{np.nanmean(diff_data):.6f}, "
            f"{np.nanstd(diff_data):.6f}"
        )

        if APPLY_GAUSSIAN and GAUSSIAN_SIGMA > 0:
            diff_data = mask_aware_gaussian_smooth(
                diff_data,
                roi,
                sigma=GAUSSIAN_SIGMA
            )

            print(f">> Gaussian smoothing applied: sigma = {GAUSSIAN_SIGMA}")
            print(
                f">> after gaussian output min/max/mean/std: "
                f"{np.nanmin(diff_data):.6f}, "
                f"{np.nanmax(diff_data):.6f}, "
                f"{np.nanmean(diff_data):.6f}, "
                f"{np.nanstd(diff_data):.6f}"
            )
        else:
            print(">> Gaussian smoothing skipped for quantitative output")

        header = img1.header.copy()
        header.set_data_dtype(np.float32)
        diff_img = nib.Nifti1Image(
            diff_data.astype(np.float32),
            affine=img1.affine,
            header=header,
        )

        diff_img.header["descrip"] = (
            "A-B deltaB0 Hz; registered common mask; no quantitative smoothing"
        )
        nib.save(diff_img, output_p)

        metadata = {
            "file_a": os.path.abspath(file1_p),
            "file_b": os.path.abspath(file2_p),
            "operation": "(A - B) * 42.58 * 5.0",
            "space": "registration_reference",
            "shape": list(img1.shape[:3]),
            "affine": np.asarray(img1.affine).tolist(),
            "orientation": list(nib.aff2axcodes(img1.affine)),
            "registered_common_masks": used_masks,
            "reliable_voxels": int(np.count_nonzero(roi)),
            "gaussian_applied_to_saved_data": bool(
                APPLY_GAUSSIAN and GAUSSIAN_SIGMA > 0
            ),
            "legacy_z_range_argument_ignored": list(z_range),
        }
        with open(_metadata_path(output_p), "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, ensure_ascii=False)

        print(f">> Saved to: {output_p}")
        print("=" * 80)

        return True

    except Exception as e:
        print(f">> Processing failed: {e}")
        return False
