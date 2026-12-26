import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.optimize import lsq_linear
from scipy.optimize import least_squares


GAMMA = 42.577
HZ_PER_PPM = GAMMA * 5.0
SH1 = ["A10", "A11", "B11"]
SH2 = ["A20", "A21", "B21", "A22", "B22"]
SH12 = SH1 + SH2
MACHINE_SH_ORDER = ["A10", "B11", "A11", "A20", "A21", "B21", "A22", "B22"]
ORDER = {name: 1 for name in SH1}
ORDER.update({name: 2 for name in SH2})
UNIT = {1: "uT/m", 2: "uT/m^2"}

BOUNDS = {name: (-2000.0, 2000.0) for name in SH12}
DEFAULT_LIMIT_ENERGY = 1e5
SH_HARDWARE_LIMIT = 2000.0

# Signs of the scanner SH terms in native coefficient units.
SH_SIGN = {
    "A10": -1.0,
    "A11": -1.0,
    "B11": +1.0,
    "A20": +1.0,
    "A21": +1.0,
    "B21": -1.0,
    "A22": +1.0,
    "B22": -1.0,
}


def coords_m(img):
    shape = img.shape[:3]
    ii, jj, kk = np.meshgrid(
        np.arange(shape[0]),
        np.arange(shape[1]),
        np.arange(shape[2]),
        indexing="ij",
    )
    ijk1 = np.stack([ii, jj, kk, np.ones_like(ii)], axis=-1)
    world_mm = np.einsum("ij,...j->...i", img.affine, ijk1)[..., :3]
    return world_mm[..., 0] / 1000.0, world_mm[..., 1] / 1000.0, world_mm[..., 2] / 1000.0


def _fsl_scaled_mm_affine(img):
    """Return the voxel-to-FSL-scaled-mm affine used by FLIRT."""
    zooms = np.asarray(img.header.get_zooms()[:3], dtype=np.float64)
    if zooms.shape != (3,) or not np.all(np.isfinite(zooms)) or np.any(zooms <= 0):
        raise ValueError("Invalid voxel sizes in image header")
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = np.diag(zooms)
    # This is the same handedness convention used by FSL for NIfTI images.
    if np.linalg.det(np.asarray(img.affine, dtype=np.float64)[:3, :3]) > 0:
        result[0, 0] = -zooms[0]
        result[0, 3] = (img.shape[0] - 1) * zooms[0]
    return result


def resolve_sh_coordinate_inputs(
    target_field_path,
    source_path=None,
    transform_path=None,
    search_dirs=None,
):
    """Find the native TMS image and its TMS-to-reference FLIRT matrix.

    The target field is a registered/common-grid field.  The SH basis must be
    evaluated using the native TMS grid together with the same transform that
    was used to register the TMS field to the No-TMS reference.
    """
    target_path = Path(target_field_path).expanduser()
    target_resolved = target_path.resolve()

    if source_path is not None or transform_path is not None:
        if source_path is None or transform_path is None:
            raise ValueError(
                "Both sh_source_path and sh_transform_path must be supplied together"
            )
        source = Path(source_path).expanduser()
        transform = Path(transform_path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"Native TMS SH coordinate image not found: {source}")
        if not transform.is_file():
            raise FileNotFoundError(f"TMS-to-reference registration matrix not found: {transform}")
        return source, transform

    directories = []

    def add_directory(path):
        if not path:
            return
        directory = Path(path).expanduser()
        if directory.is_file():
            directory = directory.parent
        if directory.is_dir() and directory not in directories:
            directories.append(directory)

    add_directory(target_path.parent)
    for path in search_dirs or []:
        add_directory(path)
    # Support the layouts produced by B0_cal.py, where the registered
    # subtraction is above Nifti/TMS_nii.
    for parent in target_path.parents:
        add_directory(parent / "TMS_nii")
        add_directory(parent / "Nifti" / "TMS_nii")

    source_names = (
        "TMS_deltaB0_hertz.nii.gz",
        "TMS_deltaB0_hertz.nii",
        "TMS_deltaB0_ppm.nii.gz",
        "TMS_deltaB0_ppm.nii",
    )
    transform_names = (
        "TMS_nii_regis.mat",
        "TMS_regis.mat",
    )

    source = None
    transform = None
    for directory in directories:
        if source is None:
            for name in source_names:
                candidate = directory / name
                # A common-grid subtraction must not be reused as the native
                # source merely because it has the same filename.
                if candidate.is_file() and (
                    candidate.resolve() != target_resolved
                    or directory.name.lower() == "tms_nii"
                ):
                    source = candidate
                    break
        if transform is None:
            for name in transform_names:
                candidate = directory / name
                if candidate.is_file():
                    transform = candidate
                    break
        if source is not None and transform is not None:
            break

    if source is None or transform is None:
        missing = []
        if source is None:
            missing.append("native TMS coordinate image")
        if transform is None:
            missing.append("TMS-to-reference registration matrix")
        raise FileNotFoundError(
            "Could not find "
            + " and ".join(missing)
            + ". Supply sh_source_path and sh_transform_path explicitly."
        )
    return source, transform


def load_sh_coordinate_mapping(target_img, source_path, transform_path):
    """Load the native TMS image and map target voxels to native TMS voxels."""
    source_img = nib.load(str(source_path))
    matrix = np.loadtxt(str(transform_path), dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"Malformed FLIRT transform: {transform_path}")

    source_scaled = _fsl_scaled_mm_affine(source_img)
    target_scaled = _fsl_scaled_mm_affine(target_img)
    target_from_source = np.linalg.inv(target_scaled) @ matrix @ source_scaled
    source_from_target = np.linalg.inv(target_from_source)
    if not np.all(np.isfinite(source_from_target)):
        raise ValueError(f"Invalid native-to-reference mapping: {transform_path}")
    return source_img, source_from_target


def _world_mm_for_target_indices(
    indices,
    target_img,
    coordinate_img=None,
    source_from_target=None,
):
    """Map target-grid voxel indices to the scanner coordinates for SH."""
    indices = np.asarray(indices, dtype=np.float64)
    if coordinate_img is None:
        affine = np.asarray(target_img.affine, dtype=np.float64)
        return indices @ affine[:3, :3].T + affine[:3, 3]
    if source_from_target is None:
        raise ValueError("source_from_target is required with coordinate_img")
    source_ijk = indices @ source_from_target[:3, :3].T + source_from_target[:3, 3]
    affine = np.asarray(coordinate_img.affine, dtype=np.float64)
    return source_ijk @ affine[:3, :3].T + affine[:3, 3]


def coords_m_from_source(target_img, coordinate_img, source_from_target):
    """Return native-TMS scanner coordinates on the target/reference grid."""
    shape = target_img.shape[:3]
    indices = np.indices(shape, dtype=np.float64).reshape(3, -1).T
    world_mm = _world_mm_for_target_indices(
        indices,
        target_img,
        coordinate_img=coordinate_img,
        source_from_target=source_from_target,
    )
    return tuple(world_mm[:, axis].reshape(shape) / 1000.0 for axis in range(3))


def basis_maps(x, y, z):
    polys = {
        "A10": z,
        "A11": x,
        "B11": y,
        "A20": 2 * z**2 - x**2 - y**2,
        "A21": x * z,
        "B21": y * z,
        "A22": x**2 - y**2,
        "B22": 2 * x * y,
    }
    return {name: SH_SIGN[name] * GAMMA * polys[name] for name in SH12}


def design_matrix(basis, names, mask):
    return np.stack([basis[name][mask] for name in names], axis=-1)


def _basis_polynomial(name, x, y, z):
    if name == "A10":
        return z
    if name == "A11":
        return x
    if name == "B11":
        return y
    if name == "A20":
        return 2 * z**2 - x**2 - y**2
    if name == "A21":
        return x * z
    if name == "B21":
        return y * z
    if name == "A22":
        return x**2 - y**2
    if name == "B22":
        return 2 * x * y
    raise KeyError(f"Unknown SH basis name: {name}")


def design_matrix_from_image_mask(
    img,
    names,
    mask,
    coordinate_img=None,
    source_from_target=None,
):
    """Build a SH matrix only for masked voxels, avoiding full-volume bases."""
    indices = np.argwhere(mask)
    world_m = _world_mm_for_target_indices(
        indices,
        img,
        coordinate_img=coordinate_img,
        source_from_target=source_from_target,
    )
    world_m = world_m.astype(np.float64, copy=False) * 1e-3
    x, y, z = world_m.T
    matrix = np.empty((len(indices), len(names)), dtype=np.float64)
    for column, name in enumerate(names):
        matrix[:, column] = SH_SIGN[name] * GAMMA * _basis_polynomial(name, x, y, z)
    return matrix


def ordered_sh_parameters(original_sh_parameters, names=SH12):
    """Return baseline scanner SH settings in the requested channel order."""
    if original_sh_parameters is None:
        return None
    if isinstance(original_sh_parameters, dict):
        missing = [name for name in names if name not in original_sh_parameters]
        if missing:
            raise ValueError("Missing original SH parameters: " + ", ".join(missing))
        values = np.asarray([original_sh_parameters[name] for name in names], dtype=np.float64)
    else:
        values = np.asarray(original_sh_parameters, dtype=np.float64).reshape(-1)
        if values.size != len(names):
            raise ValueError(f"Expected {len(names)} original SH parameters, got {values.size}")
    if not np.all(np.isfinite(values)):
        raise ValueError("Original SH parameters must be finite numbers")
    return values


def bounds_for_names(
    names,
    limit_sh_delta=False,
    limit_energy=DEFAULT_LIMIT_ENERGY,
    original_sh_parameters=None,
    hardware_limit=SH_HARDWARE_LIMIT,
):
    """Return increment bounds, optionally enforcing absolute SH settings."""
    lower = np.array([BOUNDS[name][0] for name in names], dtype=np.float64)
    upper = np.array([BOUNDS[name][1] for name in names], dtype=np.float64)
    baseline = ordered_sh_parameters(original_sh_parameters, names)
    if baseline is not None:
        if np.any(np.abs(baseline) > hardware_limit):
            bad = [
                f"{name}={value:.6g}"
                for name, value in zip(names, baseline)
                if abs(value) > hardware_limit
            ]
            raise ValueError(
                f"Original SH settings exceed +/-{hardware_limit:g}: " + ", ".join(bad)
            )
        lower = -hardware_limit - baseline
        upper = hardware_limit - baseline
    return lower, upper


def solve_sh_only(
    target_field,
    basis,
    mask,
    names=SH12,
    reg=1e-3,
    limit_sh_delta=False,
    limit_energy=DEFAULT_LIMIT_ENERGY,
    original_sh_parameters=None,
    hardware_limit=SH_HARDWARE_LIMIT,
    image=None,
    coordinate_img=None,
    source_from_target=None,
):
    a = (
        design_matrix_from_image_mask(
            image,
            names,
            mask,
            coordinate_img=coordinate_img,
            source_from_target=source_from_target,
        )
        if image is not None
        else design_matrix(basis, names, mask)
    )
    b = target_field[mask]
    if reg > 0:
        ridge = np.sqrt(reg / 1e6) * np.eye(len(names))
        a = np.vstack([a, ridge])
        b = np.concatenate([b, np.zeros(len(names))])
    lower, upper = bounds_for_names(
        names,
        limit_sh_delta,
        limit_energy,
        original_sh_parameters=original_sh_parameters,
        hardware_limit=hardware_limit,
    )
    result = lsq_linear(a, -b, bounds=(lower, upper), method="trf", lsmr_tol="auto")
    if not result.success:
        raise RuntimeError(f"Bounded SH optimization failed: {result.message}")
    return result.x


def solve_sh_roi(
    target_field,
    basis,
    brain_mask,
    roi_mask,
    names=SH12,
    reg=1e-3,
    roi_weight=1.0,
    global_weight=0.1,
    limit_sh_delta=False,
    limit_energy=DEFAULT_LIMIT_ENERGY,
    original_sh_parameters=None,
    hardware_limit=SH_HARDWARE_LIMIT,
    image=None,
    coordinate_img=None,
    source_from_target=None,
):
    global_mask = np.asarray(brain_mask, dtype=bool) & np.isfinite(target_field)
    # NIfTI masks may be uint8. Integer indexing would repeat rows 0 and 1.
    roi = global_mask & np.asarray(roi_mask, dtype=bool)
    if not np.any(roi):
        raise ValueError("ROI mask has no valid voxels inside the brain mask")
    # Retain only one design matrix. The ROI is a row selector within the
    # global matrix, which avoids holding separate ROI and whole-brain copies.
    a_global = (
        design_matrix_from_image_mask(
            image,
            names,
            global_mask,
            coordinate_img=coordinate_img,
            source_from_target=source_from_target,
        )
        if image is not None
        else design_matrix(basis, names, global_mask)
    )
    b_global = target_field[global_mask]
    roi_selector = roi[global_mask]
    a_roi = a_global[roi_selector]
    b_roi = b_global[roi_selector]

    # The residual is linear in the eight SH parameters.  Supplying its
    # constant Jacobian avoids the finite-difference residual evaluations that
    # otherwise dominate this small optimization when the masks are large.
    ridge_weight = np.sqrt(reg / 1e6)
    weighted_matrix = np.vstack([
        roi_weight * a_roi,
        global_weight * a_global,
        ridge_weight * np.eye(len(names)),
    ])
    weighted_target = np.concatenate([
        roi_weight * b_roi,
        global_weight * b_global,
        np.zeros(len(names)),
    ])

    def residual(parameters):
        return weighted_matrix @ parameters + weighted_target

    def jacobian(_parameters):
        return weighted_matrix

    lower, upper = bounds_for_names(
        names,
        limit_sh_delta,
        limit_energy,
        original_sh_parameters=original_sh_parameters,
        hardware_limit=hardware_limit,
    )
    result = least_squares(
        residual,
        np.zeros(len(names)),
        jac=jacobian,
        bounds=(lower, upper),
        max_nfev=100,
    )
    if not result.success:
        print(
            "Warning: ROI SH optimization did not fully converge: "
            f"{result.message}. The last available solution will be used."
        )
    if not np.all(np.isfinite(result.x)):
        raise RuntimeError("ROI SH optimization returned non-finite parameters")
    return result.x, roi, global_mask


def apply_delta(target_field, basis, names, delta):
    correction = np.zeros_like(target_field, dtype=np.float64)
    for i, name in enumerate(names):
        correction += delta[i] * basis[name]
    return target_field + correction, correction


def apply_delta_from_image(
    target_field,
    img,
    names,
    delta,
    chunk_size=200000,
    coordinate_img=None,
    source_from_target=None,
):
    """Apply SH correction in chunks without materializing full basis volumes."""
    correction = np.empty(target_field.size, dtype=np.float64)
    shape = target_field.shape
    for start in range(0, target_field.size, int(chunk_size)):
        stop = min(start + int(chunk_size), target_field.size)
        flat_indices = np.arange(start, stop, dtype=np.int64)
        ijk = np.column_stack(np.unravel_index(flat_indices, shape))
        world_m = _world_mm_for_target_indices(
            ijk,
            img,
            coordinate_img=coordinate_img,
            source_from_target=source_from_target,
        )
        world_m = world_m.astype(np.float64, copy=False) * 1e-3
        x, y, z = world_m.T
        correction_chunk = np.zeros(stop - start, dtype=np.float64)
        for coefficient, name in zip(delta, names):
            correction_chunk += float(coefficient) * SH_SIGN[name] * GAMMA * _basis_polynomial(
                name, x, y, z
            )
        correction[start:stop] = correction_chunk
    correction = correction.reshape(shape)
    return target_field + correction, correction


def stats(field, mask):
    values = field[mask]
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "rms": float(np.sqrt(np.mean(values**2))),
        "mae": float(np.mean(np.abs(values))),
        "maxabs": float(np.max(np.abs(values))),
        "p95_width": float(np.percentile(values, 97.5) - np.percentile(values, 2.5)),
    }


def save_like(ref_img, data, path):
    header = ref_img.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(data.astype(np.float32), ref_img.affine, header), str(path))


def load_optional_reference_ppm(reference_ppm_path, target_img):
    if not reference_ppm_path:
        return None
    ref_path = Path(reference_ppm_path)
    if not ref_path.is_file():
        return None
    ref_img = nib.load(str(ref_path))
    if ref_img.shape != target_img.shape:
        raise ValueError(f"Reference ppm shape mismatch: {ref_img.shape} vs {target_img.shape}")
    if not np.allclose(ref_img.affine, target_img.affine, atol=1e-4):
        raise ValueError("Reference ppm affine does not match target field")
    return ref_img.get_fdata(dtype=np.float64)


def write_delta_csv(path, names, delta):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["channel", "delta", "unit", "order"])
        writer.writeheader()
        for i, name in enumerate(names):
            writer.writerow(
                {
                    "channel": name,
                    "delta": float(delta[i]),
                    "unit": UNIT[ORDER[name]],
                    "order": ORDER[name],
                }
            )


def write_sh_parameters(
    path,
    names,
    delta,
    original=None,
    hardware_limit=SH_HARDWARE_LIMIT,
):
    """Save baseline, optimized increments, and absolute applied settings."""
    baseline = ordered_sh_parameters(original, names)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["type", "channel", "value", "unit", "within_hardware_limit"])
        for index, (name, value) in enumerate(zip(names, delta)):
            unit = UNIT[ORDER[name]]
            base = "" if baseline is None else float(baseline[index])
            final = "" if baseline is None else float(baseline[index] + value)
            writer.writerow(["SH_BASELINE", name, base, unit, ""])
            writer.writerow(["SH_DELTA", name, float(value), unit, ""])
            writer.writerow([
                "SH_APPLIED",
                name,
                final,
                unit,
                "" if baseline is None else bool(abs(final) <= hardware_limit + 1e-9),
            ])


def write_stats_csv(path, before, after):
    rows = []
    for label, data in [("target_field", before), ("sh_only_residual", after)]:
        row = {"field": label}
        row.update(data)
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_sh_only(
    target_field_path,
    brain_mask_path,
    output_dir=None,
    roi_candidate_tms_mask_path=None,
    roi_candidate_reference_mask_path=None,
    reg=1e-3,
    reference_ppm_path=None,
    limit_sh_delta=False,
    limit_energy=DEFAULT_LIMIT_ENERGY,
    roi_mask_path=None,
    roi_mode=True,
    roi_weight=1.0,
    global_weight=0.1,
    sh_source_path=None,
    sh_transform_path=None,
    sh_search_dirs=None,
    original_sh_parameters=None,
    hardware_limit=SH_HARDWARE_LIMIT,
):
    from .TMS_coil_pattern import (
        validate_registered_difference,
        write_derived_field_metadata,
    )
    from .ActiveShim import (
        _load_binary_mask,
        build_common_roi_candidate_mask,
        load_or_create_roi_mask,
    )

    validate_registered_difference(target_field_path)
    target_path = Path(target_field_path)
    mask_path = Path(brain_mask_path)
    out_dir = Path(output_dir) if output_dir else target_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    img = nib.load(str(target_path))
    target = img.get_fdata().astype(np.float64)
    sh_source_path, sh_transform_path = resolve_sh_coordinate_inputs(
        target_path,
        source_path=sh_source_path,
        transform_path=sh_transform_path,
        search_dirs=sh_search_dirs,
    )
    sh_coordinate_img, source_from_target = load_sh_coordinate_mapping(
        img,
        sh_source_path,
        sh_transform_path,
    )
    mask_img = nib.load(str(mask_path))
    brain_mask = mask_img.get_fdata() > 0.5
    reference_ppm = load_optional_reference_ppm(reference_ppm_path, img)

    if target.shape != brain_mask.shape:
        raise ValueError(f"Shape mismatch: target {target.shape} vs mask {brain_mask.shape}")
    if not np.allclose(img.affine, mask_img.affine, atol=1e-4):
        raise ValueError("Brain mask affine does not match target field")

    mask = brain_mask & np.isfinite(target)
    if not np.any(mask):
        raise ValueError("SH-only mask is empty after finite-mask filtering")

    ordered_baseline = ordered_sh_parameters(original_sh_parameters, SH12)

    roi_candidate_mask = mask
    if roi_candidate_tms_mask_path and roi_candidate_reference_mask_path:
        tms_roi_mask = _load_binary_mask(
            roi_candidate_tms_mask_path, img, "TMS ROI-candidate"
        )
        reference_roi_mask = _load_binary_mask(
            roi_candidate_reference_mask_path, img, "Reference ROI-candidate"
        )
        roi_candidate_mask = build_common_roi_candidate_mask(
            target,
            tms_roi_mask,
            reference_roi_mask,
        )
        if not np.any(roi_candidate_mask):
            raise ValueError(
                "Shared AS/SH ROI candidate mask is empty after finite-value filtering"
            )
    else:
        print(
            "Warning: TMS/reference masks were not supplied to SH; "
            "the SH analysis mask will be used for ROI generation."
        )

    # SH matrices are generated only on the fitting masks. Full-volume SH
    # basis arrays are avoided because they can exhaust memory on 3-D maps.
    basis = None
    roi_mask = None
    if roi_mode:
        if not roi_mask_path:
            roi_mask_path = target_path.parent / "active_shim_roi_mask.nii.gz"
        supplied_roi, roi_mask_path = load_or_create_roi_mask(
            target_nii=img,
            b0_target=target,
            candidate_mask=roi_candidate_mask,
            roi_mask_path=roi_mask_path,
        )
        delta, roi_mask, fit_mask = solve_sh_roi(
            target,
            basis,
            roi_candidate_mask,
            supplied_roi,
            SH12,
            reg,
            roi_weight,
            global_weight,
            limit_sh_delta,
            limit_energy,
            original_sh_parameters=ordered_baseline,
            hardware_limit=hardware_limit,
            image=img,
            coordinate_img=sh_coordinate_img,
            source_from_target=source_from_target,
        )
    else:
        delta = solve_sh_only(
            target,
            basis,
            mask,
            SH12,
            reg,
            limit_sh_delta=limit_sh_delta,
            limit_energy=limit_energy,
            original_sh_parameters=ordered_baseline,
            hardware_limit=hardware_limit,
            image=img,
            coordinate_img=sh_coordinate_img,
            source_from_target=source_from_target,
        )
        fit_mask = mask
    residual, correction = apply_delta_from_image(
        target,
        img,
        SH12,
        delta,
        coordinate_img=sh_coordinate_img,
        source_from_target=source_from_target,
    )
    residual = np.where(brain_mask & np.isfinite(residual), residual, 0.0)
    correction = np.where(brain_mask & np.isfinite(correction), correction, 0.0)
    if reference_ppm is not None:
        measured = reference_ppm * HZ_PER_PPM + residual
        measured = np.where(brain_mask & np.isfinite(measured), measured, 0.0)
    else:
        measured = residual

    residual_path = out_dir / "TMS_SH.nii.gz"
    measured_path = out_dir / "SH.nii.gz"
    correction_path = out_dir / "SH_correction_hz.nii.gz"
    delta_path = out_dir / "SH_delta.csv"
    parameters_path = out_dir / "SH_parameters.csv"
    stats_path = out_dir / "SH_stats.csv"

    save_like(img, residual, residual_path)
    save_like(img, measured, measured_path)
    save_like(img, correction, correction_path)
    roi_path_out = Path(roi_mask_path) if roi_mask is not None else None
    for path, operation in (
        (residual_path, "spherical_harmonic_residual"),
        (measured_path, "spherical_harmonic_measured_field"),
        (correction_path, "spherical_harmonic_correction"),
    ):
        write_derived_field_metadata(
            target_field_path,
            path,
            operation,
            [brain_mask_path],
        )
    write_delta_csv(delta_path, SH12, delta)
    write_sh_parameters(
        parameters_path,
        SH12,
        delta,
        original=ordered_baseline,
        hardware_limit=hardware_limit,
    )
    before = stats(target, fit_mask)
    after = stats(residual, fit_mask)
    write_stats_csv(stats_path, before, after)

    final_sh = (
        ordered_baseline + np.asarray(delta, dtype=np.float64)
        if ordered_baseline is not None
        else None
    )
    return {
        "delta": {name: float(value) for name, value in zip(SH12, delta)},
        "machine_order": MACHINE_SH_ORDER,
        "residual_path": str(residual_path),
        "measured_path": str(measured_path),
        "correction_path": str(correction_path),
        "delta_path": str(delta_path),
        "parameters_path": str(parameters_path),
        "stats_path": str(stats_path),
        "before": before,
        "after": after,
        "mask_voxels": int(fit_mask.sum()),
        "units": {name: UNIT[ORDER[name]] for name in SH12},
        "limit_sh_delta": bool(limit_sh_delta),
        "limit_energy": float(limit_energy),
        "limit_abs": None,
        "hardware_limit": float(hardware_limit),
        "original_sh": (
            {name: float(value) for name, value in zip(SH12, ordered_baseline)}
            if ordered_baseline is not None
            else None
        ),
        "final_sh": (
            {name: float(value) for name, value in zip(SH12, final_sh)}
            if final_sh is not None
            else None
        ),
        "max_abs_applied_sh": (
            float(np.max(np.abs(final_sh))) if final_sh is not None else None
        ),
        "applied_sh_within_limit": (
            bool(np.all(np.abs(final_sh) <= hardware_limit + 1e-9))
            if final_sh is not None
            else None
        ),
        "mode": "roi" if roi_mode else "direct",
        "roi_mask_path": str(roi_path_out) if roi_path_out else None,
        "roi_before": stats(target, roi_mask) if roi_mask is not None else None,
        "roi_after": stats(residual, roi_mask) if roi_mask is not None else None,
        "sh_coordinate_source_path": str(sh_source_path),
        "sh_coordinate_transform_path": str(sh_transform_path),
    }
