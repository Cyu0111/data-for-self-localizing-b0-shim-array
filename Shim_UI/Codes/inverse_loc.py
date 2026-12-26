import numpy as np
import pandas as pd
import nibabel as nib
from . import pose_solver as solver
from sklearn.metrics import r2_score, mean_squared_error
import warnings
import time
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore", category=UserWarning, module="scipy.optimize")


FIXED_I = 1.0
MAX_OPT_POINTS = solver.MAX_EVAL_POINTS
NUM_SEARCHES = solver.DE_RESTARTS
OPTIMIZATION_POINTS_PER_CHANNEL = solver.OPTIMIZATION_FIELD_POINTS
OPTIMIZATION_COIL_TRACE_STEP = solver.OPTIMIZATION_COIL_TRACE_STEP
W_R2, W_LOCAL, W_GLOBAL = 1.0, 1.0, 0.1

GAMMA_HZ_PER_T = 42.577e6
MU0 = 4e-7 * np.pi
PREF_BASE = (MU0 * 1.0 / (4 * np.pi)) * GAMMA_HZ_PER_T


APPLY_SIGMA_CLIP = True
SIGMA_CLIP = 5.0


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [1, 0, 0, 0],
        [0, c, -s, 0],
        [0, s, c, 0],
        [0, 0, 0, 1]
    ])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [c, 0, s, 0],
        [0, 1, 0, 0],
        [-s, 0, c, 0],
        [0, 0, 0, 1]
    ])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [c, -s, 0, 0],
        [s, c, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])


def make_T(tx, ty, tz, thx, thy, thz):
    return (
        rot_z(thz)
        @ rot_y(thy)
        @ rot_x(thx)
        @ np.array([
            [1, 0, 0, tx],
            [0, 1, 0, ty],
            [0, 0, 1, tz],
            [0, 0, 0, 1]
        ])
    )


def apply_T_points(pts, T):
    return (T @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]


def biot_savart_Bz_Hz(coil, I, eval_pts):
    dl = coil[1:] - coil[:-1]
    mid = 0.5 * (coil[1:] + coil[:-1])
    pref = PREF_BASE * I

    Bz = np.zeros(len(eval_pts))

    for s in range(len(mid)):
        rx = eval_pts[:, 0] - mid[s, 0]
        ry = eval_pts[:, 1] - mid[s, 1]
        rz = eval_pts[:, 2] - mid[s, 2]

        rnorm3 = np.maximum((rx**2 + ry**2 + rz**2) ** 1.5, 1e-18)
        cross_z = dl[s, 0] * ry - dl[s, 1] * rx
        Bz += pref * cross_z / rnorm3

    return Bz


def _draw_distinct_seeds(count):
    """Draw non-fixed, distinct seeds for one optimization run."""
    rng = np.random.default_rng()
    upper = np.iinfo(np.int32).max
    seeds = set()
    while len(seeds) < int(count):
        seeds.add(int(rng.integers(0, upper)))
    return list(seeds)


def _stratified_optimization_subset(points, values, maximum_points, seed):
    """Retain a low/medium/high-field subset for one DE run."""
    points = np.asarray(points)
    values = np.asarray(values)
    maximum_points = int(maximum_points)
    if len(points) != len(values):
        raise ValueError("Inverse-localization points and values do not match.")
    if maximum_points < 8:
        raise ValueError("At least 8 optimization points are required.")
    if len(points) <= maximum_points:
        return points.copy(), values.copy()

    selected = solver._ui_subset(values, maximum_points, seed)
    return points[selected], values[selected]


def _downsample_coil_trace_for_optimization(coil, step):
    """Reduce smooth coil polylines for DE while preserving both endpoints."""
    coil = np.asarray(coil, dtype=np.float64)
    step = int(step)
    if coil.ndim != 2 or coil.shape[1] != 3:
        raise ValueError("Coil trace must have shape (N, 3).")
    if len(coil) < 2:
        raise ValueError("Coil trace must contain at least two points.")
    if step <= 1 or len(coil) <= 2:
        return coil.copy()

    indices = np.arange(0, len(coil), step, dtype=int)
    if indices[-1] != len(coil) - 1:
        indices = np.r_[indices, len(coil) - 1]
    return coil[indices]


def joint_loss_fn_global(x, cA, pA, mA, maskA, cB, pB, mB, maskB):
    T = make_T(*x)

    cA_p = apply_T_points(cA, T)
    cB_p = apply_T_points(cB, T)

    pA_u = biot_savart_Bz_Hz(cA_p, 1.0, pA)
    pB_u = biot_savart_Bz_Hz(cB_p, 1.0, pB)

    def calc_normalized_metrics(meas, pred_unit, mask):
        p_m = pred_unit[mask]
        m_m = meas[mask]

        pred_scaled = FIXED_I * pred_unit

        l_r2 = 1.0 - r2_score(m_m, pred_scaled[mask])

        std_val = np.std(m_m) + 1e-12
        rmse_loc = np.sqrt(mean_squared_error(m_m, pred_scaled[mask])) / std_val
        rmse_glo = np.sqrt(mean_squared_error(meas, pred_scaled)) / (np.std(meas) + 1e-12)

        return l_r2, rmse_loc, rmse_glo

    lA = calc_normalized_metrics(mA, pA_u, maskA)
    lB = calc_normalized_metrics(mB, pB_u, maskB)

    return (
        (W_R2 * lA[0] + W_LOCAL * lA[1] + W_GLOBAL * lA[2])
        + (W_R2 * lB[0] + W_LOCAL * lB[1] + W_GLOBAL * lB[2])
    )


def scanner_center_to_pose(search_x):
    """Convert scanner-space coil origin to the established p'=R(p+t) pose."""
    center = np.asarray(search_x[:3], dtype=float)
    angles = np.asarray(search_x[3:], dtype=float)
    rotation = make_T(0.0, 0.0, 0.0, *angles)[:3, :3]
    return np.r_[rotation.T @ center, angles]


def joint_loss_scanner_center(search_x, *field_args):
    """Optimize a physical center while preserving the original forward loss."""
    return joint_loss_fn_global(scanner_center_to_pose(search_x), *field_args)


def draw_four_panels(fig, cA_f, pA, mA, pA_p, cB_f, pB, mB, pB_p, custom_limits=None):
    """Draw four synchronized 3-D panels without title/label overlap."""
    fig.clf()

    all_points = np.vstack([pA, pB, cA_f, cB_f])
    if custom_limits is None:
        limits = [
            (all_points[:, i].min() - 0.01, all_points[:, i].max() + 0.01)
            for i in range(3)
        ]
    else:
        limits = custom_limits

    dx, dy, dz = [max(lim[1] - lim[0], 1e-9) for lim in limits]

    # A dedicated third column is reserved for the colorbar. This is more
    # stable than manually placing it over a 2 x 2 GridSpec.
    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        width_ratios=[1.0, 1.0, 0.055],
        wspace=0.16,
        hspace=0.42,
    )
    fig.subplots_adjust(left=0.045, right=0.965, top=0.945, bottom=0.105)

    titles = [
        "Coil A - Measured",
        "Coil A - Predicted",
        "Coil B - Measured",
        "Coil B - Predicted",
    ]
    config = [
        (pA, mA, cA_f),
        (pA, pA_p, cA_f),
        (pB, mB, cB_f),
        (pB, pB_p, cB_f),
    ]

    axes = []
    sc = None
    for i, (pts, vals, coil) in enumerate(config):
        row, col = divmod(i, 2)
        ax = fig.add_subplot(gs[row, col], projection="3d")
        axes.append(ax)

        ax.plot(
            coil[:, 0],
            coil[:, 1],
            coil[:, 2],
            color="#111827",
            linewidth=2.0,
            zorder=20,
        )

        step = max(1, len(pts) // 3000)
        sc = ax.scatter(
            pts[::step, 0],
            pts[::step, 1],
            pts[::step, 2],
            c=vals[::step],
            cmap="coolwarm",
            vmin=-50,
            vmax=50,
            s=8,
            alpha=0.82,
            edgecolors="none",
            rasterized=True,
        )

        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
        ax.set_zlim(limits[2])
        ax.set_box_aspect((dx, dy, dz))
        ax.view_init(elev=20, azim=-60)

        # Positive padding keeps the titles away from the neighboring row.
        ax.set_title(titles[i], fontsize=14, pad=8, fontweight="bold", color="#334155")

        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.zaxis.set_major_locator(MaxNLocator(nbins=4))

        ax.set_xlabel("X (m)", fontsize=12, labelpad=5, color="#475569")
        ax.set_ylabel("Y (m)", fontsize=12, labelpad=5, color="#475569")
        ax.set_zlabel("Z (m)", fontsize=12, labelpad=5, color="#475569")
        ax.tick_params(axis="both", which="major", labelsize=11, pad=1, colors="#64748B")

        ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.25)

    if sc is not None:
        cbar_ax = fig.add_subplot(gs[:, 2])
        cbar = fig.colorbar(sc, cax=cbar_ax)
        cbar.set_label(
            "Magnetic Field (Hz)",
            fontsize=12,
            fontweight="bold",
            color="#475569",
            labelpad=10,
        )
        cbar.ax.tick_params(labelsize=11, colors="#64748B")
        cbar.outline.set_edgecolor("#CBD5E1")
        cbar.outline.set_linewidth(0.8)

    # Avoid accumulating a new motion callback after each optimization run.
    old_cid = getattr(fig, "_inverse_loc_motion_cid", None)
    if old_cid is not None:
        try:
            fig.canvas.mpl_disconnect(old_cid)
        except Exception:
            pass

    def on_move(event):
        if event.inaxes in axes:
            source = event.inaxes
            for ax in axes:
                if ax is not source:
                    ax.view_init(elev=source.elev, azim=source.azim)
            fig.canvas.draw_idle()

    fig._inverse_loc_motion_cid = fig.canvas.mpl_connect("motion_notify_event", on_move)


def preprocess_for_inverse_loc(data, mpth=None, reference_img=None):
    data_clean = data.astype(np.float32).copy()

    if mpth:
        mask_img = nib.load(mpth)
        mask_data = mask_img.get_fdata()
        if mask_data.shape != data_clean.shape:
            raise ValueError(
                f"Inverse-localization mask shape mismatch: {mask_data.shape} "
                f"vs {data_clean.shape}"
            )
        if reference_img is not None and not np.allclose(
            mask_img.affine,
            reference_img.affine,
            atol=1e-4,
            rtol=1e-6,
        ):
            raise ValueError(
                "Inverse-localization mask affine mismatch. Use the registered "
                "common mask in the target-field reference space."
            )
        roi = np.isfinite(mask_data) & (mask_data > 0.5)
    else:
        roi = np.abs(data_clean) > 1e-6

    roi &= np.isfinite(data_clean)

    data_clean[~roi] = 0.0

    if APPLY_SIGMA_CLIP:
        roi_vals = data_clean[roi]
        roi_vals = roi_vals[np.isfinite(roi_vals)]

        if roi_vals.size > 0:
            lo = np.mean(roi_vals) - SIGMA_CLIP * np.std(roi_vals)
            hi = np.mean(roi_vals) + SIGMA_CLIP * np.std(roi_vals)
            data_clean[roi] = np.clip(data_clean[roi], lo, hi)

    final_valid = roi & np.isfinite(data_clean) & (np.abs(data_clean) > 1e-6)

    return data_clean, final_valid


def load_data(npth, mpth, rng=None):
    """Load the B0 difference map, apply its mask, and sample valid voxels."""

    img = nib.load(npth)
    data = img.get_fdata().astype(np.float32)
    aff = img.affine

    print("=" * 80)
    print(f">> inverse_loc.load_data: {npth}")
    print(f">> raw min/max/mean/std: "
          f"{np.nanmin(data):.6f}, {np.nanmax(data):.6f}, "
          f"{np.nanmean(data):.6f}, {np.nanstd(data):.6f}")
    print(f">> mask: {mpth}")

    data_clean, vld = preprocess_for_inverse_loc(data, mpth, reference_img=img)

    print(f">> clean min/max/mean/std: "
          f"{np.nanmin(data_clean):.6f}, {np.nanmax(data_clean):.6f}, "
          f"{np.nanmean(data_clean):.6f}, {np.nanstd(data_clean):.6f}")
    print(f">> valid voxels before sampling: {np.count_nonzero(vld)}")
    print("=" * 80)

    idx = np.array(np.nonzero(vld)).T

    if idx.size == 0:
        raise ValueError(f"No valid voxels found in {npth}. Check B0 map and mask.")

    vls = data_clean[idx[:, 0], idx[:, 1], idx[:, 2]]

    if len(idx) > MAX_OPT_POINTS:
        if rng is None:
            rng = np.random.default_rng()
        p = rng.choice(len(idx), MAX_OPT_POINTS, replace=False)
        idx = idx[p]
        vls = vls[p]

    pts = (aff @ np.c_[idx, np.ones(len(idx))].T).T[:, :3] * 1e-3

    threshold = np.percentile(np.abs(vls), 50)

    print(f">> valid voxels after sampling: {len(vls)}")
    print(f">> |B0| median threshold: {threshold:.6f}")

    return pts, vls, threshold


def execute_optimization(coil_A_ex, nii_A, mask_A, coil_B_ex, nii_B, mask_B, *, diagnostics=None):
    start_time = time.perf_counter()

    from .TMS_coil_pattern import validate_registered_difference

    validate_registered_difference(nii_A, [mask_A])
    validate_registered_difference(nii_B, [mask_B])

    image_a = nib.load(nii_A)
    image_b = nib.load(nii_B)
    if image_a.shape[:3] != image_b.shape[:3] or not np.allclose(
        image_a.affine,
        image_b.affine,
        atol=1e-4,
        rtol=1e-6,
    ):
        raise ValueError(
            "Inverse-localization target fields are not on one reference grid. "
            "Regenerate both differences from registered common-space ppm maps."
        )

    run_seeds = _draw_distinct_seeds(9)
    sample_seed_a, sample_seed_b = run_seeds[:2]
    subset_seed_a, subset_seed_b = run_seeds[2:4]
    auto_seeds = run_seeds[4:8]
    local_seed = run_seeds[8]

    pA_full, mA_full, tA = load_data(
        nii_A, mask_A, rng=np.random.default_rng(sample_seed_a)
    )
    cA = pd.read_excel(coil_A_ex, header=None).iloc[:, :3].values * 1e-3

    pB_full, mB_full, tB = load_data(
        nii_B, mask_B, rng=np.random.default_rng(sample_seed_b)
    )
    cB = pd.read_excel(coil_B_ex, header=None).iloc[:, :3].values * 1e-3

    # The DE searches use a stratified optimization-point subset and the
    # configured coil traces. Final fields and reported metrics below are
    # recomputed on the full sampled data and full-resolution traces.
    pA_opt, mA_opt = _stratified_optimization_subset(
        pA_full,
        mA_full,
        OPTIMIZATION_POINTS_PER_CHANNEL,
        subset_seed_a,
    )
    pB_opt, mB_opt = _stratified_optimization_subset(
        pB_full,
        mB_full,
        OPTIMIZATION_POINTS_PER_CHANNEL,
        subset_seed_b,
    )
    cA_opt = _downsample_coil_trace_for_optimization(
        cA, OPTIMIZATION_COIL_TRACE_STEP
    )
    cB_opt = _downsample_coil_trace_for_optimization(
        cB, OPTIMIZATION_COIL_TRACE_STEP
    )

    p_high = pA_full[np.abs(mA_full) > np.percentile(np.abs(mA_full), 75)]
    center_ref = np.mean(p_high, axis=0) if len(p_high) > 0 else pA_full.mean(axis=0)

    pi_h = np.pi / 2
    bounds = [
        (center_ref[0] - 0.15, center_ref[0] + 0.15),
        (center_ref[1] - 0.15, center_ref[1] + 0.15),
        (center_ref[2] - 0.15, center_ref[2] + 0.15),
        (-pi_h, pi_h),
        (-pi_h, pi_h),
        (-np.pi, np.pi)
    ]

    fits = (
        (*solver.coil_segments(cA_opt), pA_opt, mA_opt, solver._ui_stats(mA_opt, tA)),
        (*solver.coil_segments(cB_opt), pB_opt, mB_opt, solver._ui_stats(mB_opt, tB)),
    )

    print(
        ">> DE optimization points: "
        f"A={len(pA_opt)}, B={len(pB_opt)}; "
        f"coil trace step={OPTIMIZATION_COIL_TRACE_STEP}"
    )

    search_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=NUM_SEARCHES) as executor:
        futures = [
            executor.submit(solver.global_search, s, bounds, fits)
            for s in auto_seeds
        ]
        results = [f.result() for f in futures]

    local_start = time.perf_counter()
    best, local, _, companion = solver.refine_candidates(results, bounds, fits, local_seed)
    lm_start = time.perf_counter()
    search_x, score, method, attempts = solver.automatic_refit(best.x, fits, bounds)
    lm_end = time.perf_counter()
    print(f">> Half-turn selected={best is companion}, LM starts={len(attempts)}, "
          f"selected={method}, loss={score:.6g}")
    x_opt = scanner_center_to_pose(search_x)

    T_final = make_T(*x_opt)

    cA_f = apply_T_points(cA, T_final)
    cB_f = apply_T_points(cB, T_final)

    pA_u = biot_savart_Bz_Hz(cA_f, 1.0, pA_full)
    pB_u = biot_savart_Bz_Hz(cB_f, 1.0, pB_full)

    kA = FIXED_I
    kB = FIXED_I

    pA_p = kA * pA_u
    pB_p = kB * pB_u

    def get_final_metrics(meas, pred):
        rmse = np.sqrt(mean_squared_error(meas, pred))
        data_range = np.max(meas) - np.min(meas)
        nrmse = (rmse / data_range * 100) if data_range > 1e-9 else 0
        r2 = r2_score(meas, pred)
        corr = np.corrcoef(meas, pred)[0, 1]
        bias = np.mean(pred - meas)
        return r2, corr, rmse, nrmse, bias

    m_A = get_final_metrics(mA_full, pA_p)
    m_B = get_final_metrics(mB_full, pB_p)

    plot_data = (
        cA_f, pA_full, mA_full, pA_p,
        cB_f, pB_full, mB_full, pB_p
    )

    elapsed = time.perf_counter() - start_time
    if diagnostics is not None:
        de_method = "half_turn_de" if best is companion else "local_de" if best is local else "global_de"
        diagnostics.update(
            version="1218", global_popsize=solver.DE_POPSIZE, global_searches=NUM_SEARCHES,
            global_de_s=local_start - search_start, local_and_half_turn_s=lm_start - local_start,
            lm_s=lm_end - lm_start, total_s=elapsed, half_turn_refined=companion is not None,
            de_solution=de_method, selected_solution=de_method if method=="baseline" else method,
            lm_starts=len(attempts), out_of_bounds=sum(a.get("status")=="out_of_bounds" for a in attempts),
            de_loss=float(best.fun), final_loss=float(score), seeds=run_seeds,
            pose_m_rad=[float(x) for x in x_opt],
        )
    print(f">> Inverse localization finished in {elapsed:.2f} s")

    return plot_data, tuple(x_opt), (m_A, m_B)
