import csv
import re
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

try:
    from .SH_Only import (
        DEFAULT_LIMIT_ENERGY,
        MACHINE_SH_ORDER,
        ORDER,
        SH12,
        SH_HARDWARE_LIMIT,
        UNIT,
        basis_maps,
        bounds_for_names,
        coords_m_from_source,
        design_matrix,
        load_sh_coordinate_mapping,
        ordered_sh_parameters,
        resolve_sh_coordinate_inputs,
    )
    from .ActiveShim import (
        build_common_roi_candidate_mask,
        load_or_create_roi_mask,
    )
except ImportError:
    from Codes.SH_Only import (
        DEFAULT_LIMIT_ENERGY,
        MACHINE_SH_ORDER,
        ORDER,
        SH12,
        SH_HARDWARE_LIMIT,
        UNIT,
        basis_maps,
        bounds_for_names,
        coords_m_from_source,
        design_matrix,
        load_sh_coordinate_mapping,
        ordered_sh_parameters,
        resolve_sh_coordinate_inputs,
    )
    from Codes.ActiveShim import (
        build_common_roi_candidate_mask,
        load_or_create_roi_mask,
    )


HZ_PER_PPM = 42.577 * 5.0
CURRENT_LIMIT_A = 3.5
LAMBDA_REG = 0.1
UNIT_FIELD_SMOOTH_SIGMA = 0.5
ROI_TOLERANCE = 0.03
OTHER_TOLERANCE = 0.10
AS_OTHER_TOLERANCE = 0.50
UNSHIMMABLE_LEAKAGE_WEIGHT = 0.10
JOINT_CURRENT_ENERGY_TOLERANCE = 0.10
JOINT_UNSHIMMABLE_TOLERANCE = 0.10
PROJECTION_RIDGE = 1e-8
EXPECTED_CHANNELS = 9

SLSQP_MAXITER = 500
SLSQP_FTOL = 1e-10


def natural_key(path):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", str(path))]


def find_unit_field_files(unit_fields_dir):
    folder = Path(unit_fields_dir)
    direct = list(folder.glob("*.nii")) + list(folder.glob("*.nii.gz"))
    nested = list(folder.glob("**/*deltaFieldmap.nii")) + list(folder.glob("**/*deltaFieldmap.nii.gz"))
    files = sorted(set(direct + nested), key=natural_key)
    if not files:
        raise FileNotFoundError(f"No unit-field NIfTI files found in {folder}")
    return files


def validate_same_grid(reference_img, other_img, label):
    if reference_img.shape != other_img.shape:
        raise ValueError(f"{label} shape mismatch: {other_img.shape} vs {reference_img.shape}")
    if not np.allclose(reference_img.affine, other_img.affine, atol=1e-4):
        raise ValueError(f"{label} affine does not match target field")


def load_unit_fields(unit_fields_dir, target_img):
    files = find_unit_field_files(unit_fields_dir)
    if len(files) != EXPECTED_CHANNELS:
        raise ValueError(
            f"JS requires exactly {EXPECTED_CHANNELS} unit-field maps, "
            f"but found {len(files)} in {unit_fields_dir}."
        )
    fields = []
    for path in files:
        image = nib.load(str(path))
        validate_same_grid(target_img, image, f"unit field {path.name}")
        field = image.get_fdata(dtype=np.float64)
        if not np.all(np.isfinite(field)):
            raise ValueError(f"Unit field contains NaN/Inf: {path}")
        fields.append(gaussian_filter(field, sigma=UNIT_FIELD_SMOOTH_SIGMA))
    return files, np.stack(fields, axis=-1)


def rms(values):
    return float(np.sqrt(np.mean(np.asarray(values, dtype=np.float64) ** 2)))


def mse(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.mean(values**2))


def save_like(reference_img, data, path):
    header = reference_img.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), reference_img.affine, header), str(path))


def quadratic_mse(field, matrix, parameters):
    residual = field + matrix @ parameters
    return float(np.mean(residual**2))


def quadratic_mse_jac(field, matrix, parameters):
    residual = field + matrix @ parameters
    return 2.0 * (matrix.T @ residual) / residual.size


def quadratic_terms(field, matrix):
    """Precompute a quadratic mean-square objective.

    For a residual ``field + matrix @ parameters``, the returned terms are
    ``(constant, linear, gram)`` such that the mean square and its gradient
    can be evaluated without multiplying by the full voxel matrix on every
    optimizer iteration.
    """
    field = np.asarray(field, dtype=np.float64).reshape(-1)
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[0] != field.size:
        raise ValueError("Field and matrix row counts do not match")
    count = max(field.size, 1)
    gram = (matrix.T @ matrix) / count
    linear = (matrix.T @ field) / count
    constant = float(np.dot(field, field) / count)
    return constant, linear, gram


def zero_field_quadratic_terms(matrix):
    """Precompute ``mean((matrix @ parameters)**2)`` without a zero vector."""
    matrix = np.asarray(matrix, dtype=np.float64)
    count = max(matrix.shape[0], 1)
    return 0.0, np.zeros(matrix.shape[1], dtype=np.float64), (matrix.T @ matrix) / count


def quadratic_terms_value(terms, parameters):
    constant, linear, gram = terms
    parameters = np.asarray(parameters, dtype=np.float64)
    return float(constant + 2.0 * np.dot(linear, parameters) + np.dot(parameters, gram @ parameters))


def quadratic_terms_gradient(terms, parameters):
    _constant, linear, gram = terms
    parameters = np.asarray(parameters, dtype=np.float64)
    return 2.0 * (linear + gram @ parameters)


def sh_projection_residual(local_other, sh_other):
    gram = sh_other.T @ sh_other
    ridge_scale = float(np.trace(gram)) / gram.shape[0]
    ridge = PROJECTION_RIDGE * max(ridge_scale, np.finfo(float).eps)
    coefficients = np.linalg.solve(gram + ridge * np.eye(gram.shape[0]), sh_other.T @ local_other)
    return local_other - sh_other @ coefficients


def solve_stage1_as(b_roi, l_roi, b_other, l_other, l_other_perp):
    roi_terms = quadratic_terms(b_roi, l_roi)
    other_terms = quadratic_terms(b_other, l_other)
    leakage_terms = zero_field_quadratic_terms(l_other_perp)
    roi_baseline_mse = roi_terms[0]
    other_baseline_mse = other_terms[0]
    roi_scale = max(roi_baseline_mse, np.finfo(float).eps)
    other_scale = max(other_baseline_mse, np.finfo(float).eps)
    n_channels = l_roi.shape[1]

    def objective(currents):
        roi_term = quadratic_terms_value(roi_terms, currents) / roi_scale
        unshimmable = quadratic_terms_value(leakage_terms, currents) / other_scale
        current_cost = np.mean((currents / CURRENT_LIMIT_A) ** 2)
        return roi_term + UNSHIMMABLE_LEAKAGE_WEIGHT * unshimmable + LAMBDA_REG * current_cost

    def jac(currents):
        roi_jac = quadratic_terms_gradient(roi_terms, currents) / roi_scale
        leak_jac = quadratic_terms_gradient(leakage_terms, currents) / other_scale
        current_jac = 2.0 * currents / (n_channels * CURRENT_LIMIT_A**2)
        return roi_jac + UNSHIMMABLE_LEAKAGE_WEIGHT * leak_jac + LAMBDA_REG * current_jac

    as_other_limit = (1.0 + AS_OTHER_TOLERANCE) ** 2 * other_baseline_mse

    def other_constraint(currents):
        return as_other_limit - quadratic_terms_value(other_terms, currents)

    def other_constraint_jac(currents):
        return -quadratic_terms_gradient(other_terms, currents)

    result = minimize(
        objective,
        np.zeros(n_channels),
        method="SLSQP",
        jac=jac,
        bounds=[(-CURRENT_LIMIT_A, CURRENT_LIMIT_A)] * n_channels,
        constraints=[{"type": "ineq", "fun": other_constraint, "jac": other_constraint_jac}],
        options={"maxiter": SLSQP_MAXITER, "ftol": SLSQP_FTOL, "disp": False},
    )
    if not result.success:
        raise RuntimeError(f"Stage 1 AS optimization failed: {result.message}")
    return result.x


def solve_stage2_sh(
    b_roi,
    g_roi,
    l_roi,
    b_other,
    g_other,
    l_other,
    currents,
    limit_sh_delta=False,
    limit_energy=DEFAULT_LIMIT_ENERGY,
    original_sh_parameters=None,
    hardware_limit=SH_HARDWARE_LIMIT,
):
    fixed_roi = b_roi + l_roi @ currents
    fixed_other = b_other + l_other @ currents
    roi_terms = quadratic_terms(fixed_roi, g_roi)
    other_terms = quadratic_terms(fixed_other, g_other)
    stage1_roi_mse = mse(fixed_roi)
    roi_limit = (1.0 + ROI_TOLERANCE) ** 2 * stage1_roi_mse
    other_limit = (1.0 + OTHER_TOLERANCE) ** 2 * mse(b_other)
    other_scale = max(mse(b_other), np.finfo(float).eps)

    def objective(theta):
        return quadratic_terms_value(other_terms, theta) / other_scale

    def jac(theta):
        return quadratic_terms_gradient(other_terms, theta) / other_scale

    def roi_constraint(theta):
        return roi_limit - quadratic_terms_value(roi_terms, theta)

    def roi_constraint_jac(theta):
        return -quadratic_terms_gradient(roi_terms, theta)

    def other_constraint(theta):
        return other_limit - quadratic_terms_value(other_terms, theta)

    def other_constraint_jac(theta):
        return -quadratic_terms_gradient(other_terms, theta)

    result = minimize(
        objective,
        np.zeros(len(SH12)),
        method="SLSQP",
        jac=jac,
        bounds=list(zip(*bounds_for_names(
            SH12,
            limit_sh_delta,
            limit_energy,
            original_sh_parameters=original_sh_parameters,
            hardware_limit=hardware_limit,
        ))),
        constraints=[
            {"type": "ineq", "fun": roi_constraint, "jac": roi_constraint_jac},
            {"type": "ineq", "fun": other_constraint, "jac": other_constraint_jac},
        ],
        options={"maxiter": SLSQP_MAXITER, "ftol": SLSQP_FTOL, "disp": False},
    )
    if not result.success:
        raise RuntimeError(f"Stage 2 SH optimization failed: {result.message}")
    return result.x, roi_limit, other_limit


def solve_stage3_joint(
    b_roi,
    g_roi,
    l_roi,
    b_other,
    g_other,
    l_other,
    l_other_perp,
    theta0,
    currents0,
    roi_limit,
    other_limit,
    limit_sh_delta=False,
    limit_energy=DEFAULT_LIMIT_ENERGY,
    original_sh_parameters=None,
    hardware_limit=SH_HARDWARE_LIMIT,
):
    a_roi = np.hstack([g_roi, l_roi])
    a_other = np.hstack([g_other, l_other])
    b_brain = np.concatenate([b_roi, b_other])
    a_brain = np.vstack([a_roi, a_other])
    brain_terms = quadratic_terms(b_brain, a_brain)
    roi_terms = quadratic_terms(b_roi, a_roi)
    other_terms = quadratic_terms(b_other, a_other)
    unshimmable_terms = zero_field_quadratic_terms(l_other_perp)
    brain_scale = max(brain_terms[0], np.finfo(float).eps)
    n_sh = len(SH12)
    n_as = l_roi.shape[1]
    current_energy_limit = (1.0 + JOINT_CURRENT_ENERGY_TOLERANCE) ** 2 * np.mean(currents0**2)
    unshimmable_limit = (1.0 + JOINT_UNSHIMMABLE_TOLERANCE) ** 2 * quadratic_terms_value(
        unshimmable_terms, currents0
    )

    def objective(parameters):
        return quadratic_terms_value(brain_terms, parameters) / brain_scale

    def jac(parameters):
        return quadratic_terms_gradient(brain_terms, parameters) / brain_scale

    def roi_constraint(parameters):
        return roi_limit - quadratic_terms_value(roi_terms, parameters)

    def roi_constraint_jac(parameters):
        return -quadratic_terms_gradient(roi_terms, parameters)

    def other_constraint(parameters):
        return other_limit - quadratic_terms_value(other_terms, parameters)

    def other_constraint_jac(parameters):
        return -quadratic_terms_gradient(other_terms, parameters)

    def current_energy_constraint(parameters):
        return current_energy_limit - np.mean(parameters[n_sh:] ** 2)

    def current_energy_constraint_jac(parameters):
        result = np.zeros_like(parameters)
        result[n_sh:] = -2.0 * parameters[n_sh:] / n_as
        return result

    def unshimmable_constraint(parameters):
        return unshimmable_limit - quadratic_terms_value(
            unshimmable_terms, parameters[n_sh:]
        )

    def unshimmable_constraint_jac(parameters):
        currents = parameters[n_sh:]
        result = np.zeros_like(parameters)
        result[n_sh:] = -quadratic_terms_gradient(unshimmable_terms, currents)
        return result

    initial = np.concatenate([theta0, currents0])
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        jac=jac,
        bounds=list(zip(*bounds_for_names(
            SH12,
            limit_sh_delta,
            limit_energy,
            original_sh_parameters=original_sh_parameters,
            hardware_limit=hardware_limit,
        )))
        + [(-CURRENT_LIMIT_A, CURRENT_LIMIT_A)] * n_as,
        constraints=[
            {"type": "ineq", "fun": roi_constraint, "jac": roi_constraint_jac},
            {"type": "ineq", "fun": other_constraint, "jac": other_constraint_jac},
            {"type": "ineq", "fun": current_energy_constraint, "jac": current_energy_constraint_jac},
            {"type": "ineq", "fun": unshimmable_constraint, "jac": unshimmable_constraint_jac},
        ],
        options={"maxiter": SLSQP_MAXITER, "ftol": SLSQP_FTOL, "disp": False},
    )
    if not result.success:
        raise RuntimeError(f"Stage 3 joint optimization failed: {result.message}")
    return result.x[:n_sh], result.x[n_sh:], True, result.message


def region_stats(field, roi, other, brain):
    return {"roi_rms": rms(field[roi]), "other_rms": rms(field[other]), "brain_rms": rms(field[brain])}


def improvement_percent(before, after):
    if not np.isfinite(before) or not np.isfinite(after) or abs(before) < 1e-12:
        return np.nan
    return 100.0 * (before - after) / before


def stage_improvements(stages):
    baseline = stages["original"]
    return {
        stage: {
            f"{metric}_optimization_percent": improvement_percent(
                baseline[metric], values[metric]
            )
            for metric in ("roi_rms", "other_rms", "brain_rms")
        }
        for stage, values in stages.items()
    }


def write_parameters(path, theta, currents, original_sh_parameters=None):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["type", "channel", "value", "unit"])
        baseline = ordered_sh_parameters(original_sh_parameters, SH12)
        for name, value in zip(SH12, theta):
            if baseline is not None:
                index = SH12.index(name)
                writer.writerow(["SH_BASELINE", name, float(baseline[index]), UNIT[ORDER[name]]])
            writer.writerow(["SH", name, float(value), UNIT[ORDER[name]]])
            if baseline is not None:
                index = SH12.index(name)
                writer.writerow([
                    "SH_APPLIED",
                    name,
                    float(baseline[index] + value),
                    UNIT[ORDER[name]],
                ])
        for index, value in enumerate(currents, start=1):
            writer.writerow(["AS", f"CH{index}", float(value), "A"])


def write_stats(path, stages, improvements=None):
    improvements = improvements or stage_improvements(stages)
    metrics = ("roi_rms", "other_rms", "brain_rms")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "stage",
                *metrics,
                *[f"{metric}_optimization_percent" for metric in metrics],
            ],
        )
        writer.writeheader()
        for stage, values in stages.items():
            writer.writerow({"stage": stage, **values, **improvements[stage]})


def run_joint_shimming(
    target_b0_path,
    unit_fields_dir,
    roi_mask_path,
    reference_mask_path,
    tms_mask_path,
    reference_ppm_path,
    output_dir=None,
    save_diagnostics=True,
    limit_sh_delta=False,
    limit_energy=DEFAULT_LIMIT_ENERGY,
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

    validate_registered_difference(
        target_b0_path,
        [tms_mask_path, reference_mask_path],
    )
    target_path = Path(target_b0_path)
    out_dir = Path(output_dir) if output_dir else target_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    target_img = nib.load(str(target_b0_path))
    target = target_img.get_fdata(dtype=np.float64)
    ordered_baseline = ordered_sh_parameters(original_sh_parameters, SH12)
    sh_source_path, sh_transform_path = resolve_sh_coordinate_inputs(
        target_b0_path,
        source_path=sh_source_path,
        transform_path=sh_transform_path,
        search_dirs=sh_search_dirs,
    )
    sh_coordinate_img, source_from_target = load_sh_coordinate_mapping(
        target_img,
        sh_source_path,
        sh_transform_path,
    )
    reference_mask_img = nib.load(str(reference_mask_path))
    tms_mask_img = nib.load(str(tms_mask_path))
    reference_ppm_img = nib.load(str(reference_ppm_path))
    for image, label in [
        (reference_mask_img, "reference mask"),
        (tms_mask_img, "TMS mask"),
        (reference_ppm_img, "reference ppm"),
    ]:
        validate_same_grid(target_img, image, label)

    reference_ppm = reference_ppm_img.get_fdata(dtype=np.float64)
    finite = np.isfinite(target) & np.isfinite(reference_ppm)
    reference_mask = reference_mask_img.get_fdata(dtype=np.float64) > 0.5
    tms_mask = tms_mask_img.get_fdata(dtype=np.float64) > 0.5
    brain = reference_mask & tms_mask & finite

    field_files, local_fields = load_unit_fields(unit_fields_dir, target_img)
    roi_candidate_mask = build_common_roi_candidate_mask(
        target,
        tms_mask,
        reference_mask,
    )

    # canonical shared path used by AS and SH.
    shared_roi_path = (
        Path(roi_mask_path)
        if roi_mask_path
        else target_path.parent / "active_shim_roi_mask.nii.gz"
    )
    roi, shared_roi_path = load_or_create_roi_mask(
        target_nii=target_img,
        b0_target=target,
        candidate_mask=roi_candidate_mask,
        roi_mask_path=shared_roi_path,
    )
    roi = roi.astype(bool) & brain
    other = brain & ~roi
    if not np.any(roi) or not np.any(other):
        raise ValueError("ROI or other mask is empty")

    x, y, z = coords_m_from_source(
        target_img,
        sh_coordinate_img,
        source_from_target,
    )
    sh_basis = basis_maps(x, y, z)
    g_roi = design_matrix(sh_basis, SH12, roi)
    g_other = design_matrix(sh_basis, SH12, other)
    l_roi = local_fields[roi]
    l_other = local_fields[other]
    b_roi = target[roi]
    b_other = target[other]
    l_other_perp = sh_projection_residual(l_other, g_other)

    currents1 = solve_stage1_as(b_roi, l_roi, b_other, l_other, l_other_perp)
    theta2, roi_limit, other_limit = solve_stage2_sh(
        b_roi,
        g_roi,
        l_roi,
        b_other,
        g_other,
        l_other,
        currents1,
        limit_sh_delta=limit_sh_delta,
        limit_energy=limit_energy,
        original_sh_parameters=ordered_baseline,
        hardware_limit=hardware_limit,
    )
    theta, currents, joint_success, _joint_message = solve_stage3_joint(
        b_roi,
        g_roi,
        l_roi,
        b_other,
        g_other,
        l_other,
        l_other_perp,
        theta2,
        currents1,
        roi_limit,
        other_limit,
        limit_sh_delta=limit_sh_delta,
        limit_energy=limit_energy,
        original_sh_parameters=ordered_baseline,
        hardware_limit=hardware_limit,
    )

    as_correction = np.tensordot(local_fields, currents, axes=([-1], [0]))
    sh_correction = sum(theta[index] * sh_basis[name] for index, name in enumerate(SH12))
    residual = target + as_correction + sh_correction
    measured = reference_ppm * HZ_PER_PPM + residual
    stage1_field = target + np.tensordot(local_fields, currents1, axes=([-1], [0]))
    stage2_field = stage1_field + sum(theta2[index] * sh_basis[name] for index, name in enumerate(SH12))
    residual = np.where(brain & np.isfinite(residual), residual, 0.0)
    measured = np.where(brain & np.isfinite(measured), measured, 0.0)
    as_correction = np.where(brain & np.isfinite(as_correction), as_correction, 0.0)
    sh_correction = np.where(brain & np.isfinite(sh_correction), sh_correction, 0.0)
    stages = {
        "original": region_stats(target, roi, other, brain),
        "stage1_as": region_stats(stage1_field, roi, other, brain),
        "stage2_sh": region_stats(stage2_field, roi, other, brain),
        "stage3_joint": region_stats(residual, roi, other, brain),
    }
    improvements = stage_improvements(stages)

    residual_path = out_dir / "TMS_joint.nii.gz"
    measured_path = out_dir / "joint.nii.gz"
    save_like(target_img, residual, residual_path)
    save_like(target_img, measured, measured_path)
    for path, operation in (
        (residual_path, "joint_shimming_residual"),
        (measured_path, "joint_shimming_measured_field"),
    ):
        write_derived_field_metadata(
            target_b0_path,
            path,
            operation,
            [reference_mask_path, tms_mask_path, str(shared_roi_path)],
        )
    if save_diagnostics:
        save_like(target_img, as_correction, out_dir / "Joint_AS_correction.nii.gz")
        save_like(target_img, sh_correction, out_dir / "Joint_SH_correction.nii.gz")
        write_parameters(
            out_dir / "Joint_parameters.csv",
            theta,
            currents,
            original_sh_parameters=ordered_baseline,
        )
        write_stats(out_dir / "Joint_stats.csv", stages, improvements)

    sh_like_leakage = l_other - l_other_perp
    leakage = {
        "total_rms": rms(l_other @ currents),
        "sh_correctable_rms": rms(sh_like_leakage @ currents),
        "unshimmable_rms": rms(l_other_perp @ currents),
    }

    final_sh = (
        ordered_baseline + np.asarray(theta, dtype=np.float64)
        if ordered_baseline is not None
        else None
    )
    return {
        "theta": {name: float(value) for name, value in zip(SH12, theta)},
        "machine_order": MACHINE_SH_ORDER,
        "currents": [float(value) for value in currents],
        "stages": stages,
        "improvements": improvements,
        "leakage": leakage,
        "joint_success": bool(joint_success),
        "residual_path": str(residual_path),
        "measured_path": str(measured_path),
        "parameters_path": str(out_dir / "Joint_parameters.csv"),
        "stats_path": str(out_dir / "Joint_stats.csv"),
        "units": {name: UNIT[ORDER[name]] for name in SH12},
        "unit_field_count": len(field_files),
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
        "roi_mask_path": str(shared_roi_path),
        "sh_coordinate_source_path": str(sh_source_path),
        "sh_coordinate_transform_path": str(sh_transform_path),
    }
