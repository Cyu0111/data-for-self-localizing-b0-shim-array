"""Two-marker inverse solver. Units: metres, radians, Hz."""
from __future__ import annotations

import numpy as np
from scipy.optimize import differential_evolution, least_squares
from scipy.spatial.transform import Rotation

MAX_EVAL_POINTS = 10000
OPTIMIZATION_FIELD_POINTS = 3000
OPTIMIZATION_COIL_TRACE_STEP = 1
# Vectorise the Biot--Savart sum in bounded segment blocks. This removes the
# Python loop over every wire segment without allocating a full
# (segments x voxels) array for the largest 10,000-point evaluation set.
FIELD_SEGMENT_BLOCK = 8
DE_RESTARTS = 4
REFINE_TRANSLATION_HALF_WIDTH_M = 0.015
REFINE_ROTATION_HALF_WIDTH_DEG = 15.0
DE_POPSIZE = 6  # Global DE: 36 individuals for six free pose parameters.
DE_TOL = 1e-5
DE_MAXITER = 1000
DE_STRATEGY = "randtobest1bin"
DE_MUTATION = (0.5, 1.0)

GAMMA_HZ_PER_T = 42.577e6
MU0 = 4e-7 * np.pi
PREF_BASE = MU0 / (4.0 * np.pi) * GAMMA_HZ_PER_T

def rotation_matrix(thx: float, thy: float, thz: float) -> np.ndarray:
    cx, sx = np.cos(thx), np.sin(thx)
    cy, sy = np.cos(thy), np.sin(thy)
    cz, sz = np.cos(thz), np.sin(thz)
    rx = np.array(((1.0, 0.0, 0.0), (0.0, cx, -sx), (0.0, sx, cx)))
    ry = np.array(((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy)))
    rz = np.array(((cz, -sz, 0.0), (sz, cz, 0.0), (0.0, 0.0, 1.0)))
    return rz @ ry @ rx


def coil_segments(coil: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return coil[1:] - coil[:-1], 0.5 * (coil[1:] + coil[:-1])


def field_from_pose(
    local_dl: np.ndarray,
    local_mid: np.ndarray,
    eval_points: np.ndarray,
    pose: np.ndarray,
) -> np.ndarray:
    """Calculate Bz without rebuilding transformed coil endpoints each call."""
    rotation = rotation_matrix(pose[3], pose[4], pose[5])
    translation = pose[:3]
    world_dl = local_dl @ rotation.T
    world_mid = (local_mid + translation) @ rotation.T

    px, py, pz = eval_points.T
    bz = np.zeros(eval_points.shape[0], dtype=np.float64)
    for first in range(0, len(world_dl), FIELD_SEGMENT_BLOCK):
        last = min(first + FIELD_SEGMENT_BLOCK, len(world_dl))
        midpoint = world_mid[first:last]
        segment = world_dl[first:last]
        rx = px[None, :] - midpoint[:, 0, None]
        ry = py[None, :] - midpoint[:, 1, None]
        rz = pz[None, :] - midpoint[:, 2, None]
        radius_cubed = np.maximum((rx * rx + ry * ry + rz * rz) ** 1.5, 1e-18)
        bz += PREF_BASE * np.sum((segment[:, 0, None] * ry - segment[:, 1, None] * rx) / radius_cubed, axis=0)
    return bz


def _ui_subset(measured: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Match the UI's equal sampling from four |field| bins per channel."""
    if len(measured) <= count:
        return np.arange(len(measured), dtype=np.int64)
    rng = np.random.default_rng(seed)
    bins = np.array_split(np.argsort(np.abs(measured), kind="stable"), 4)
    quota, remainder = divmod(count, 4)
    selected = np.concatenate([
        rng.choice(current, size=quota + int(i < remainder), replace=False)
        for i, current in enumerate(bins)
    ]).astype(np.int64)
    rng.shuffle(selected)
    return selected


def _ui_stats(values: np.ndarray, threshold: float) -> tuple[np.ndarray, float, float, float]:
    local = np.abs(values) >= threshold
    if np.count_nonzero(local) < 2:
        raise ValueError("Too few local field points for the UI objective")
    measured_local = values[local]
    sst = max(float(np.sum((measured_local - measured_local.mean()) ** 2)), 1e-30)
    return local, sst, float(np.std(measured_local) + 1e-12), float(np.std(values) + 1e-12)


def _ui_objective(search_pose: np.ndarray, data_a: tuple, data_b: tuple) -> float:
    """The UI loss with independent spatial point sets for the two markers."""
    rotation = rotation_matrix(*search_pose[3:])
    pose = np.r_[rotation.T @ search_pose[:3], search_pose[3:]]
    total = 0.0
    for segments, midpoints, points, measured, stats in (data_a, data_b):
        predicted = field_from_pose(segments, midpoints, points, pose)
        local, sst, local_sd, global_sd = stats
        residual = measured - predicted
        local_residual = residual[local]
        local_sse = float(np.dot(local_residual, local_residual))
        total += (local_sse / sst
                  + np.sqrt(local_sse / len(local_residual)) / local_sd
                  + 0.1 * np.sqrt(np.dot(residual, residual) / len(residual)) / global_sd)
    return float(total)


def _ui_scanner_to_pose(search_pose: np.ndarray) -> np.ndarray:
    rotation = rotation_matrix(*search_pose[3:])
    return np.r_[rotation.T @ search_pose[:3], search_pose[3:]]


def half_turn_companion(search_pose: np.ndarray) -> np.ndarray:
    """Keep the scanner-space origin and normal; reverse both in-plane axes."""
    rotation = rotation_matrix(*search_pose[3:])
    companion_rotation = rotation @ np.diag((-1.0, -1.0, 1.0))
    return np.r_[search_pose[:3], Rotation.from_matrix(companion_rotation).as_euler("xyz")]


def automatic_refit(original, fits, bounds):
    """Propose from measured fitting data only, rank on both full fitting subsets."""
    best = original.copy()
    score = _ui_objective(best, *fits)
    selected = 'baseline'
    attempts = []
    if score <= 1e-10:
        return best, score, selected, attempts

    peaks = []
    small = []
    for dl, mid, points, values, _ in fits:
        ids = np.argsort(np.abs(values))
        peaks.append(points[ids[-90:]].mean(axis=0))
        idx = np.unique(np.r_[ids[::35], ids[-100::4]])
        small.append((dl, mid, points[idx], values[idx], max(values.std(), 1e-12)))

    def residual(x):
        pose = _ui_scanner_to_pose(x)
        return np.concatenate([
            (field_from_pose(dl, mid, pts, pose) - values) / sd
            for dl, mid, pts, values, sd in small
        ])

    starts = [('local_lm', original), ('half_turn_lm', half_turn_companion(original))]
    hotspot = np.mean(peaks, axis=0)
    normal = hotspot - np.mean([fit[2].mean(axis=0) for fit in fits], axis=0)
    if np.linalg.norm(normal) > 1e-10:
        normal /= np.linalg.norm(normal)
        reference = [0., 0., 1.] if abs(normal[2]) < .999 else [1., 0., 0.]
        tangent = np.cross(reference, normal)
        tangent /= np.linalg.norm(tangent)
        frame = np.column_stack((tangent, np.cross(normal, tangent), normal))
        for deg in range(0, 360, 30):
            matrix = frame @ rotation_matrix(0, 0, np.radians(deg))
            angles = Rotation.from_matrix(matrix).as_euler('xyz')
            starts.append((f'field_lm_{deg}', np.r_[hotspot + .025 * normal, angles]))

    low, high = np.asarray(bounds).T
    for label, start in starts:
        result = least_squares(residual, start, method='lm', max_nfev=60,
                               ftol=1e-11, xtol=1e-11)
        x = result.x.copy()
        if not np.all(np.isfinite(x)):
            attempts.append({'start': label, 'status': 'nonfinite'})
            continue
        x[3:] = Rotation.from_euler('xyz', x[3:]).as_euler('xyz')
        if np.any(x < low) or np.any(x > high):
            attempts.append({'start': label, 'status': 'out_of_bounds'})
            continue
        loss = _ui_objective(x, *fits)
        if not np.isfinite(loss):
            attempts.append({'start': label, 'status': 'nonfinite_loss'})
            continue
        attempts.append({'start': label, 'objective': float(loss), 'nfev': int(result.nfev)})
        if loss < score:
            best, score, selected = x, loss, label
        if score <= 1e-10:
            break
    return best, score, selected, attempts


def global_search(seed, global_bounds, fits):
    return differential_evolution(
        _ui_objective, global_bounds, args=fits, strategy=DE_STRATEGY,
        mutation=DE_MUTATION, popsize=DE_POPSIZE, tol=DE_TOL, maxiter=DE_MAXITER,
        polish=True, updating="deferred", workers=1, seed=int(seed), disp=False,
    )


def refine_candidates(global_results, global_bounds, fits, local_seed):
    """Refine the lowest-loss DE candidate and check its in-plane half-turn."""
    fit_a, fit_b = fits
    global_best = min(global_results, key=lambda result: result.fun)
    widths = np.r_[
        np.full(3, REFINE_TRANSLATION_HALF_WIDTH_M),
        np.full(3, np.deg2rad(REFINE_ROTATION_HALF_WIDTH_DEG)),
    ]
    local_bounds = [
        (max(float(value - width), low), min(float(value + width), high))
        for value, width, (low, high) in zip(global_best.x, widths, global_bounds)
    ]
    local_result = differential_evolution(
        _ui_objective, local_bounds, args=(fit_a, fit_b),
        strategy=DE_STRATEGY, mutation=DE_MUTATION,
        popsize=15, maxiter=300, tol=DE_TOL,
        init="sobol", x0=global_best.x, polish=True,
        updating="deferred", workers=1,
        seed=int(local_seed % (2**31 - 1)), disp=False,
    )
    best = local_result if np.isfinite(local_result.fun) and local_result.fun < global_best.fun else global_best
    companion_x = half_turn_companion(best.x)
    companion_score = _ui_objective(companion_x, fit_a, fit_b)
    half_turn_result = None
    if np.isfinite(companion_score) and companion_score < best.fun:
        # The yaw interval is deliberately centred on the companion. Clipping
        # it to [-pi, pi] would recreate the periodic seam being tested.
        companion_bounds = [
            (max(float(value - width), low), min(float(value + width), high))
            for value, width, (low, high) in zip(companion_x[:5], widths[:5], global_bounds[:5])
        ] + [(float(companion_x[5] - widths[5]), float(companion_x[5] + widths[5]))]
        half_turn_result = differential_evolution(
            _ui_objective, companion_bounds, args=(fit_a, fit_b),
            strategy=DE_STRATEGY, mutation=DE_MUTATION,
            popsize=15, maxiter=300, tol=DE_TOL,
            init="sobol", x0=companion_x, polish=True,
            updating="deferred", workers=1,
            seed=int((int(local_seed) ^ 0x5A17C0DE) % (2**31 - 1)), disp=False,
        )
        if np.isfinite(half_turn_result.fun) and half_turn_result.fun < best.fun:
            best = half_turn_result
    return best, local_result, companion_score, half_turn_result
