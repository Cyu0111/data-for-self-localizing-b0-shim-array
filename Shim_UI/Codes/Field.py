import os
import glob
import re
import numpy as np
import pandas as pd
import nibabel as nib

try:
    from . import inverse_loc
except ImportError:
    from Codes import inverse_loc

EXPECTED_CHANNELS = 9


def parse_pose_txt(txt_path):
    with open(txt_path, "r", encoding="utf-8") as f:
        content = f.read()

    lines = content.split("\n")
    trans_line = next((l for l in lines if "Trans(mm)" in l), None)
    rot_line = next((l for l in lines if "Rot(deg)" in l), None)

    if not trans_line or not rot_line:
        raise ValueError("Invalid TXT format! Cannot find Trans(mm) or Rot(deg).")

    num_pattern = r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?"

    trans_vals = [float(v) for v in re.findall(num_pattern, trans_line.split(":")[1])]
    rot_vals = [float(v) for v in re.findall(num_pattern, rot_line.split(":")[1])]

    if len(trans_vals) < 3 or len(rot_vals) < 3:
        raise ValueError("Invalid TXT format! Cannot parse 3 translation and 3 rotation values.")

    x, y, z = trans_vals[:3]
    rx, ry, rz = rot_vals[:3]

    return (
        x / 1000.0,
        y / 1000.0,
        z / 1000.0,
        np.radians(rx),
        np.radians(ry),
        np.radians(rz),
    )


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"([0-9]+)", s)]


def generate_fields(txt_path, coil_dir, n_dir, ref_mask_path):
    pose = parse_pose_txt(txt_path)
    T_final = inverse_loc.make_T(*pose)

    parent_dir = os.path.dirname(coil_dir)
    out_dir = os.path.join(parent_dir, "TMS_ash_profile_nii")
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(ref_mask_path):
        raise FileNotFoundError("Reference Mask not found! Cannot define bounding box.")

    mag_path = None
    search_dir = os.path.join(n_dir, "reference_nii")

    for pattern in ["*reg_mag.nii*", "*e2.nii*"]:
        matches = glob.glob(os.path.join(search_dir, pattern))
        if matches:
            mag_path = matches[0]
            break

    ref_img = nib.load(ref_mask_path)
    ref_data = ref_img.get_fdata()

    aff = ref_img.affine
    I, J, K = ref_data.shape

    mask_bool = ref_data > 0
    i_idx, j_idx, k_idx = np.nonzero(mask_bool)

    if len(i_idx) == 0:
        raise ValueError("Reference mask is empty! Cannot generate field maps.")

    # voxel index -> physical coordinates

    ijk_h = np.c_[i_idx, j_idx, k_idx, np.ones(len(i_idx))]
    real_xyz = (aff @ ijk_h.T).T[:, :3] * 1e-3

    excels = glob.glob(os.path.join(coil_dir, "ch[1-9].xlsx"))
    if not excels:
        excels = glob.glob(os.path.join(coil_dir, "Coil_*.xlsx"))
    excels.sort(key=natural_sort_key)

    if len(excels) == 0:
        raise FileNotFoundError(f"No ch1.xlsx through ch9.xlsx or Coil_*.xlsx files found in: {coil_dir}")
    if len(excels) != EXPECTED_CHANNELS:
        raise ValueError(
            f"AS/JS models require exactly {EXPECTED_CHANNELS} coils, "
            f"but found {len(excels)} in {coil_dir}."
        )

    generated_paths = []

    for idx, ex_path in enumerate(excels):
        ch_num = idx + 1
        out_nii_path = os.path.join(out_dir, f"ch{ch_num}_nii_deltaFieldmap.nii")

        print(f">> Generating channel {ch_num}: {os.path.basename(ex_path)}")

        coil_raw = pd.read_excel(ex_path, header=None).iloc[:, :3].values.astype(np.float64) * 1e-3

        if coil_raw.shape[0] < 2:
            raise ValueError(f"Invalid coil file: {ex_path}. Need at least 2 points.")

        coil_trans = inverse_loc.apply_T_points(coil_raw, T_final)

        bz_vals = inverse_loc.biot_savart_Bz_Hz(coil_trans, 1.0, real_xyz)
        bz_vals = np.asarray(bz_vals, dtype=np.float64)

        out_vol = np.zeros((I, J, K), dtype=np.float64)
        out_vol[i_idx, j_idx, k_idx] = bz_vals

        out_img = nib.Nifti2Image(out_vol, aff)
        out_img.set_data_dtype(np.float64)

        out_img.header["descrip"] = f"Unit Bz field, ch{ch_num}, 1A, Hz, float64"

        nib.save(out_img, out_nii_path)

        print(
            f"   Saved: {out_nii_path} | "
            f"dtype=float64 | "
            f"min={np.nanmin(out_vol):.6g}, max={np.nanmax(out_vol):.6g}, "
            f"std={np.nanstd(out_vol):.6g}"
        )

        generated_paths.append(out_nii_path)

    print(f">> Finished. Generated {len(generated_paths)} unit field maps.")
    print(f">> Output directory: {out_dir}")

    return generated_paths, mag_path
