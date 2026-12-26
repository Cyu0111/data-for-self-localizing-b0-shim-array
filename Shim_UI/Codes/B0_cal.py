"""Convert dual-echo DICOMs to registered B0 maps and reliable common masks."""

import os
import glob
import gzip
import shutil
import subprocess
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import nibabel as nib
from scipy.ndimage import binary_erosion
from nipype.interfaces.dcm2nii import Dcm2niix
from fsl.wrappers import bet, flirt, fslmaths

try:
    from .phase_processing import complex_smooth_wrapped_phase
except ImportError:  # Support direct execution from the Codes directory.
    from phase_processing import complex_smooth_wrapped_phase


REGISTRATION_DOF = 6
REGISTRATION_COST = "corratio"
REGISTRATION_MASK_EROSION_ITERATIONS = 1
PHASE_COMPLEX_SMOOTH_SIGMA = 0.5


def _default_workers(max_workers=None):
    if max_workers is not None:
        return max(1, int(max_workers))

    env_v = os.environ.get("B0_MAX_WORKERS", "").strip()
    if env_v:
        try:
            return max(1, int(env_v))
        except ValueError:
            pass

    return max(1, os.cpu_count() or 1)


def _sorted_dirs(root):
    if not os.path.isdir(root):
        return []
    return [
        name for name in sorted(os.listdir(root))
        if os.path.isdir(os.path.join(root, name))
    ]


def _first_glob(patterns, exclude_keywords=None):
    if isinstance(patterns, str):
        patterns = [patterns]

    exclude_keywords = [x.lower() for x in (exclude_keywords or [])]
    results = []

    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            name = os.path.basename(path).lower()
            if any(keyword in name for keyword in exclude_keywords):
                continue
            if path not in results:
                results.append(path)

    return results


def _require_same_grid(reference_img, other_img, label, atol=1e-4):
    """Reject voxelwise operations on arrays that only happen to share a shape."""
    if reference_img.shape[:3] != other_img.shape[:3]:
        raise ValueError(
            f"{label} shape mismatch: {other_img.shape[:3]} vs "
            f"{reference_img.shape[:3]}"
        )
    if not np.allclose(reference_img.affine, other_img.affine, atol=atol, rtol=1e-6):
        raise ValueError(
            f"{label} affine mismatch. The image must be resampled onto the "
            "registration-reference grid before voxelwise use."
        )


def _save_binary_mask(mask, reference_img, output_path, description):
    header = reference_img.header.copy()
    header.set_data_dtype(np.uint8)
    header["descrip"] = description[:79]
    nib.save(
        nib.Nifti1Image(np.asarray(mask, dtype=np.uint8), reference_img.affine, header),
        output_path,
    )
    return output_path


def _registration_qc(
    *,
    directory,
    reference_file,
    registered_magnitude,
    registered_mask,
    reference_mask,
    common_mask,
    transform_path,
    output_path,
):
    """Write lightweight, reproducible registration checks for later review."""
    ref_img = nib.load(reference_file)
    reg_mag_img = nib.load(registered_magnitude)
    reg_mask_img = nib.load(registered_mask)
    ref_mask_img = nib.load(reference_mask)
    common_img = nib.load(common_mask)
    for image, label in (
        (reg_mag_img, "registered magnitude"),
        (reg_mask_img, "registered mask"),
        (ref_mask_img, "reference mask"),
        (common_img, "common mask"),
    ):
        _require_same_grid(ref_img, image, label)

    ref_data = ref_img.get_fdata(dtype=np.float32)
    reg_data = reg_mag_img.get_fdata(dtype=np.float32)
    ref_mask_data = ref_mask_img.get_fdata() > 0.5
    reg_mask_data = reg_mask_img.get_fdata() > 0.5
    common = common_img.get_fdata() > 0.5
    valid = common & np.isfinite(ref_data) & np.isfinite(reg_data)
    correlation = None
    if np.count_nonzero(valid) >= 10:
        x = ref_data[valid].astype(np.float64)
        y = reg_data[valid].astype(np.float64)
        if np.std(x) > 1e-12 and np.std(y) > 1e-12:
            correlation = float(np.corrcoef(x, y)[0, 1])

    denom = int(np.count_nonzero(ref_mask_data) + np.count_nonzero(reg_mask_data))
    dice = (
        float(2.0 * np.count_nonzero(ref_mask_data & reg_mask_data) / denom)
        if denom
        else 0.0
    )
    payload = {
        "sequence": directory,
        "reference_file": os.path.abspath(reference_file),
        "registered_magnitude": os.path.abspath(registered_magnitude),
        "registered_mask": os.path.abspath(registered_mask),
        "reference_mask": os.path.abspath(reference_mask),
        "common_mask": os.path.abspath(common_mask),
        "transform_matrix": os.path.abspath(transform_path),
        "registration_dof": REGISTRATION_DOF,
        "registration_cost": REGISTRATION_COST,
        "registered_to_reference_mask_dice": dice,
        "magnitude_correlation_in_common_mask": correlation,
        "registered_mask_voxels": int(np.count_nonzero(reg_mask_data)),
        "reference_mask_voxels": int(np.count_nonzero(ref_mask_data)),
        "common_mask_voxels": int(np.count_nonzero(common)),
        "warning": (
            "Low registered/reference brain-mask overlap; inspect registration."
            if dice < 0.80
            else ""
        ),
    }
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
    return payload


def _echo_time_to_seconds(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(value) or value <= 0:
        return None

    if value > 1.0:
        value /= 1000.0

    return value


def _positive_delta_te(te1, te2):
    te1 = _echo_time_to_seconds(te1)
    te2 = _echo_time_to_seconds(te2)
    if te1 is None or te2 is None:
        return None

    delta = abs(te2 - te1)
    if not np.isfinite(delta) or delta <= 1e-8:
        return None
    return float(delta)


def _read_json_file(json_path):
    try:
        with open(json_path, 'r', encoding='utf-8') as file:
            obj = json.load(file)
        return obj if isinstance(obj, dict) else {}
    except Exception as exc:
        print(f">> Delta TE JSON skipped: {json_path}: {exc}")
        return {}


def _json_sidecar_for_nifti(nifti_path):
    if nifti_path.endswith('.nii.gz'):
        return nifti_path[:-7] + '.json'
    if nifti_path.endswith('.nii'):
        return nifti_path[:-4] + '.json'
    return os.path.splitext(nifti_path)[0] + '.json'


def _detect_delta_te_from_json(nifti_folder, phase_file=None):
    json_paths = sorted(glob.glob(os.path.join(nifti_folder, '*.json')))

    if phase_file:
        phase_json = _json_sidecar_for_nifti(phase_file)
        if os.path.exists(phase_json):
            json_paths = [phase_json] + [p for p in json_paths if p != phase_json]

    if not json_paths:
        return None, ''

    records = []

    for json_path in json_paths:
        meta = _read_json_file(json_path)
        if not meta:
            continue

        for key1, key2 in [
            ('EchoTime1', 'EchoTime2'),
            ('EchoTimeFirst', 'EchoTimeSecond'),
        ]:
            if key1 in meta and key2 in meta:
                delta = _positive_delta_te(meta[key1], meta[key2])
                if delta is not None:
                    return delta, f'JSON {os.path.basename(json_path)}: {key1}/{key2}'

        echo_times = meta.get('EchoTimes')
        if isinstance(echo_times, (list, tuple)) and len(echo_times) >= 2:
            values = sorted({
                value for value in (_echo_time_to_seconds(x) for x in echo_times)
                if value is not None
            })
            if len(values) == 2:
                delta = _positive_delta_te(values[0], values[1])
                if delta is not None:
                    return delta, f'JSON {os.path.basename(json_path)}: EchoTimes'

        echo_time = _echo_time_to_seconds(meta.get('EchoTime'))
        if echo_time is None:
            continue

        echo_number = meta.get('EchoNumber', meta.get('EchoNumbers'))
        try:
            echo_number = int(echo_number) if echo_number is not None else None
        except (TypeError, ValueError):
            echo_number = None

        records.append({
            'path': json_path,
            'name': os.path.basename(json_path).lower(),
            'echo_time': echo_time,
            'echo_number': echo_number,
        })

    echo_by_number = {}
    for record in records:
        number = record['echo_number']
        if number is not None and number not in echo_by_number:
            echo_by_number[number] = record

    if 1 in echo_by_number and 2 in echo_by_number:
        delta = _positive_delta_te(
            echo_by_number[1]['echo_time'],
            echo_by_number[2]['echo_time'],
        )
        if delta is not None:
            return delta, (
                'JSON EchoNumber 1/2: '
                f"{os.path.basename(echo_by_number[1]['path'])}, "
                f"{os.path.basename(echo_by_number[2]['path'])}"
            )

    e1_record = None
    e2_record = None
    for record in records:
        name = record['name']
        if e1_record is None and any(token in name for token in ['_e1.', '_e1_', 'echo1', 'echo-1']):
            e1_record = record
        if e2_record is None and any(token in name for token in ['_e2.', '_e2_', 'echo2', 'echo-2']):
            e2_record = record

    if e1_record and e2_record:
        delta = _positive_delta_te(e1_record['echo_time'], e2_record['echo_time'])
        if delta is not None:
            return delta, (
                'JSON filename e1/e2: '
                f"{os.path.basename(e1_record['path'])}, "
                f"{os.path.basename(e2_record['path'])}"
            )

    unique_times = sorted({round(record['echo_time'], 9) for record in records})
    if len(unique_times) == 2:
        delta = _positive_delta_te(unique_times[0], unique_times[1])
        if delta is not None:
            return delta, 'JSON: two unique EchoTime values'

    if unique_times:
        print(
            f">> Delta TE JSON candidates in {nifti_folder}: "
            + ', '.join(f'{value:.9f}s' for value in unique_times)
        )

    return None, ''


def _detect_delta_te_from_dicom(dicom_folder, max_files=500):
    try:
        import pydicom
    except ImportError:
        print('>> pydicom is unavailable; raw DICOM Delta TE fallback skipped.')
        return None, ''

    echo_by_number = {}
    all_times = []
    checked = 0

    for root, _, files in os.walk(dicom_folder):
        for filename in sorted(files):
            if checked >= max_files:
                break

            dicom_path = os.path.join(root, filename)
            try:
                dataset = pydicom.dcmread(
                    dicom_path,
                    stop_before_pixels=True,
                    force=True,
                    specific_tags=['EchoTime', 'EchoNumbers', 'EchoNumber'],
                )
            except Exception:
                continue

            checked += 1
            echo_time = _echo_time_to_seconds(getattr(dataset, 'EchoTime', None))
            if echo_time is None:
                continue

            all_times.append(echo_time)

            echo_number = getattr(dataset, 'EchoNumbers', None)
            if echo_number is None:
                echo_number = getattr(dataset, 'EchoNumber', None)
            try:
                echo_number = int(echo_number) if echo_number is not None else None
            except (TypeError, ValueError):
                echo_number = None

            if echo_number is not None and echo_number not in echo_by_number:
                echo_by_number[echo_number] = echo_time

        if checked >= max_files:
            break

    if 1 in echo_by_number and 2 in echo_by_number:
        delta = _positive_delta_te(echo_by_number[1], echo_by_number[2])
        if delta is not None:
            return delta, 'DICOM EchoNumbers 1/2'

    unique_times = sorted({round(value, 9) for value in all_times})
    if len(unique_times) == 2:
        delta = _positive_delta_te(unique_times[0], unique_times[1])
        if delta is not None:
            return delta, 'DICOM: two unique EchoTime values'

    if unique_times:
        print(
            f">> Delta TE DICOM candidates in {dicom_folder}: "
            + ', '.join(f'{value:.9f}s' for value in unique_times)
        )

    return None, ''


def detect_delta_te(nifti_folder, dicom_folder=None, phase_file=None, fallback=None):
    delta_te, source = _detect_delta_te_from_json(nifti_folder, phase_file)
    if delta_te is not None:
        return delta_te, source

    if dicom_folder and os.path.isdir(dicom_folder):
        delta_te, source = _detect_delta_te_from_dicom(dicom_folder)
        if delta_te is not None:
            return delta_te, source

    fallback_seconds = _echo_time_to_seconds(fallback)
    if fallback_seconds is not None:
        return fallback_seconds, 'manual fallback'

    raise RuntimeError(
        'Delta TE could not be detected automatically. '
        'Please check dcm2niix JSON sidecars for EchoTime1/EchoTime2 or two EchoTime values.'
    )


# 1. DICOM -> NIfTI


def dcm2nii(dicom_directory, nifti_folder, max_workers=None):
    os.makedirs(nifti_folder, exist_ok=True)
    directories = _sorted_dirs(dicom_directory)
    workers = _default_workers(max_workers)

    def _convert_one(directory):
        dicom_file_path = os.path.join(dicom_directory, directory)
        nifti_file_path = os.path.join(nifti_folder, f"{directory}_nii")
        os.makedirs(nifti_file_path, exist_ok=True)

        converter = Dcm2niix()
        converter.inputs.source_dir = dicom_file_path
        converter.inputs.output_dir = nifti_file_path
        converter.run()
        return directory

    print(f">> DICOM conversion workers = {workers}")

    if workers <= 1:
        for directory in directories:
            try:
                _convert_one(directory)
                print(f"Successfully converted {directory} to NIfTI format.")
            except Exception as exc:
                print(f"Error converting {directory} to NIfTI: {exc}")
        return

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_convert_one, directory): directory
            for directory in directories
        }
        for future in as_completed(futures):
            directory = futures[future]
            try:
                future.result()
                print(f"Successfully converted {directory} to NIfTI format.")
            except Exception as exc:
                print(f"Error converting {directory} to NIfTI: {exc}")


def _process_one_sequence(
    directory,
    dicom_directory,
    nifti_folder,
    delta_TE,
    Frequency,
):

    dicom_file_path = os.path.join(dicom_directory, directory)
    nifti_file_path = os.path.join(nifti_folder, f"{directory}_nii")
    os.makedirs(nifti_file_path, exist_ok=True)

    # DICOM -> NIfTI

    converter = Dcm2niix()
    converter.inputs.source_dir = dicom_file_path
    converter.inputs.output_dir = nifti_file_path
    converter.run()

    phase_files = _first_glob(
        os.path.join(nifti_file_path, "*ph.nii.gz*")
    )
    magnitude_files = _first_glob(
        os.path.join(nifti_file_path, "*e2.nii.gz*")
    )

    if not phase_files or not magnitude_files:
        return (
            directory,
            False,
            f"Phase or magnitude images not found for {directory}",
        )

    phase_file = phase_files[0]
    magnitude_file = magnitude_files[0]

    # Prefer metadata-derived echo spacing and use delta_TE only as a fallback.
    used_delta_te, delta_te_source = detect_delta_te(
        nifti_folder=nifti_file_path,
        dicom_folder=dicom_file_path,
        phase_file=phase_file,
        fallback=delta_TE,
    )

    print("=" * 80)
    print(f">> [{directory}] phase     : {phase_file}")
    print(f">> [{directory}] magnitude : {magnitude_file}")
    print(f">> [{directory}] delta_TE  : {used_delta_te:.8f} s ({used_delta_te * 1000:.4f} ms)")
    print(f">> [{directory}] TE source : {delta_te_source}")
    print(f">> [{directory}] Frequency : {Frequency:.6f} MHz")

    delta_te_info_path = os.path.join(
        nifti_file_path,
        f"{directory}_detected_delta_TE.txt",
    )
    with open(delta_te_info_path, 'w', encoding='utf-8') as file:
        file.write(f"sequence={directory}\n")
        file.write(f"delta_TE_seconds={used_delta_te:.12f}\n")
        file.write(f"delta_TE_milliseconds={used_delta_te * 1000:.6f}\n")
        file.write(f"source={delta_te_source}\n")

    # phase / 4096 * pi

    phase_img = nib.load(phase_file)
    phase_raw = phase_img.get_fdata().astype(np.float64)

    phase_rad = phase_raw / 4096.0 * np.pi

    phase_map_path = os.path.join(
        nifti_file_path,
        f"{directory}_PhaseMap.nii.gz",
    )

    phase_header = phase_img.header.copy()
    phase_header.set_data_dtype(np.float32)
    nib.save(
        nib.Nifti1Image(
            phase_rad.astype(np.float32),
            phase_img.affine,
            phase_header,
        ),
        phase_map_path,
    )

    print(
        f">> [{directory}] phase raw min/max = "
        f"{np.nanmin(phase_raw):.6f}, {np.nanmax(phase_raw):.6f}"
    )
    print(
        f">> [{directory}] phase rad min/max = "
        f"{np.nanmin(phase_rad):.6f}, {np.nanmax(phase_rad):.6f}"
    )

    bet_path = os.path.join(
        nifti_file_path,
        f"{directory}_bet.nii.gz",
    )
    bet(
        magnitude_file,
        bet_path,
        f=0.2,
        m=True,
    )

    mask_path = os.path.join(
        nifti_file_path,
        f"{directory}_bet_mask.nii.gz",
    )

    if not os.path.exists(mask_path):
        raise FileNotFoundError(
            f"BET mask was not generated: {mask_path}"
        )

    # Smooth wrapped phase on the complex unit circle before PRELUDE.  This
    # avoids the false averaging of -pi and +pi produced by scalar Gaussian

    mask_img = nib.load(mask_path)
    _require_same_grid(phase_img, mask_img, "BET mask for phase smoothing")
    phase_smooth_sigma = float(
        os.environ.get("B0_PHASE_SMOOTH_SIGMA", PHASE_COMPLEX_SMOOTH_SIGMA)
    )
    if phase_smooth_sigma < 0:
        raise ValueError("B0_PHASE_SMOOTH_SIGMA must be non-negative.")
    phase_for_prelude_path = phase_map_path
    if phase_smooth_sigma > 0:
        phase_mask = mask_img.get_fdata(dtype=np.float32) > 0.5
        phase_smoothed = complex_smooth_wrapped_phase(
            phase_rad,
            phase_mask,
            sigma=phase_smooth_sigma,
        )
        phase_for_prelude_path = os.path.join(
            nifti_file_path,
            f"{directory}_PhaseMap_complex_smoothed.nii.gz",
        )
        smoothed_header = phase_img.header.copy()
        smoothed_header.set_data_dtype(np.float32)
        smoothed_header["descrip"] = (
            f"circular phase Gaussian sigma={phase_smooth_sigma:g} voxel"
        )[:79]
        nib.save(
            nib.Nifti1Image(
                phase_smoothed.astype(np.float32),
                phase_img.affine,
                smoothed_header,
            ),
            phase_for_prelude_path,
        )
        print(
            f">> [{directory}] PRELUDE phase: complex-domain Gaussian "
            f"sigma={phase_smooth_sigma:g} voxel"
        )
        print(f">> [{directory}] smoothed phase: {phase_for_prelude_path}")
    else:
        print(f">> [{directory}] PRELUDE phase smoothing disabled")

    phase_processing_path = os.path.join(
        nifti_file_path,
        f"{directory}_phase_processing.json",
    )
    with open(phase_processing_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "sequence": directory,
                "raw_phase": os.path.abspath(phase_file),
                "original_phase_map": os.path.abspath(phase_map_path),
                "prelude_phase_input": os.path.abspath(phase_for_prelude_path),
                "prelude_magnitude_input": os.path.abspath(magnitude_file),
                "prelude_mask": os.path.abspath(mask_path),
                "wrapped_phase_smoothing": (
                    "complex_unit_circle_gaussian"
                    if phase_smooth_sigma > 0
                    else "none"
                ),
                "phase_smoothing_sigma_voxels": phase_smooth_sigma,
                "post_unwrap_gaussian_applied": False,
                "delta_TE_seconds": used_delta_te,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    unwrap_path = os.path.join(
        nifti_file_path,
        f"{directory}_unwrapped_Brain.nii.gz",
    )

    cmd = [
        "prelude",
        "-p", phase_for_prelude_path,
        "-a", magnitude_file,
        "-m", mask_path,
        "-o", unwrap_path,
    ]

    print(f">> [{directory}] PRELUDE mode: BET-mask constrained unwrapping")
    print(f">> [{directory}] PRELUDE mask: {mask_path}")
    subprocess.run(cmd, check=True)

    brain_map_path = os.path.join(
        nifti_file_path,
        f"{directory}_BrainMap.nii.gz",
    )
    fslmaths(unwrap_path).mul(mask_path).run(brain_map_path)

    # Hz = unwrapped_phase / (2*pi*delta_TE)

    delta_b0_hz_path = os.path.join(
        nifti_file_path,
        f"{directory}_deltaB0_hertz.nii.gz",
    )
    fslmaths(brain_map_path).div(2).div(np.pi).div(used_delta_te).run(
        delta_b0_hz_path
    )

    # ppm = Hz / Frequency

    delta_b0_ppm_path = os.path.join(
        nifti_file_path,
        f"{directory}_deltaB0_ppm.nii.gz",
    )
    fslmaths(delta_b0_hz_path).div(Frequency).run(delta_b0_ppm_path)

    try:
        hz_data = nib.load(delta_b0_hz_path).get_fdata()
        valid = hz_data[np.isfinite(hz_data) & (np.abs(hz_data) > 0)]
        if valid.size:
            p1, p50, p99 = np.percentile(valid, [1, 50, 99])
            print(
                f">> [{directory}] Hz p1/p50/p99 = "
                f"{p1:.6f}, {p50:.6f}, {p99:.6f}"
            )
    except Exception as exc:
        print(f">> [{directory}] statistics skipped: {exc}")

    print(f"Processing completed for {directory}")
    print("=" * 80)
    return directory, True, f"Processing completed for {directory}"


def process_dicom_to_deltaB0(
    dicom_directory,
    nifti_folder,
    delta_TE=None,
    Frequency=42.58 * 5,
    max_workers=None,
):

    print("Starting B0 processing")

    if not os.path.isdir(dicom_directory):
        raise FileNotFoundError(
            f"DICOM directory does not exist: {dicom_directory}"
        )

    os.makedirs(nifti_folder, exist_ok=True)
    directories = _sorted_dirs(dicom_directory)
    workers = _default_workers(max_workers)

    print(f">> B0 calculation workers = {workers}")
    print(">> B0 processing mode = reference BET-mask constrained PRELUDE")

    failures = []

    if workers <= 1:
        for directory in directories:
            try:
                _, ok, message = _process_one_sequence(
                    directory,
                    dicom_directory,
                    nifti_folder,
                    delta_TE,
                    Frequency,
                )
                print(message)
                if not ok:
                    failures.append(message)
            except Exception as exc:
                message = f"Error processing {directory}: {exc}"
                print(message)
                failures.append(message)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _process_one_sequence,
                    directory,
                    dicom_directory,
                    nifti_folder,
                    delta_TE,
                    Frequency,
                ): directory
                for directory in directories
            }

            for future in as_completed(futures):
                directory = futures[future]
                try:
                    _, ok, message = future.result()
                    print(message)
                    if not ok:
                        failures.append(message)
                except Exception as exc:
                    message = f"Error processing {directory}: {exc}"
                    print(message)
                    failures.append(message)

    if failures:
        print("\n!! Missing or failed B0 sequences:")
        for message in failures:
            print(f"   - {message}")
        raise RuntimeError(
            "Some B0 sequences failed. Check the processing log."
        )


def get_reference_file(nifti_folder):
    reference_folders = sorted(
        glob.glob(os.path.join(nifti_folder, "*reference*"))
    )

    for reference_folder in reference_folders:
        if not os.path.isdir(reference_folder):
            continue

        reference_files = sorted(
            glob.glob(os.path.join(reference_folder, "*e2.nii.gz*"))
        )
        if reference_files:
            print(f">> Registration reference: {reference_files[0]}")
            return reference_files

    print("Reference folder or reference echo-2 image not found.")
    return []


def _register_one_sequence(
    directory,
    nifti_folder,
    reference_file_path,
):

    nii_path = os.path.join(nifti_folder, directory)

    if not os.path.isdir(nii_path):
        return (
            directory,
            False,
            f"Required images for registration not found for {directory}",
        )

    magnitude_files = _first_glob(
        os.path.join(nii_path, "*e2.nii.gz*")
    )

    delta_b0_maps = _first_glob(
        [
            os.path.join(nii_path, "*_deltaB0_ppm.nii.gz"),
            os.path.join(nii_path, "*_deltaB0_ppm.nii"),
            os.path.join(nii_path, "*ppm*"),
        ],
        exclude_keywords=[
            "regis",
            "display",
            "raw",
            "common",
        ],
    )

    if not magnitude_files or not delta_b0_maps:
        return (
            directory,
            False,
            f"Required images for registration not found for {directory}",
        )

    magnitude_file = magnitude_files[0]
    delta_b0_map = delta_b0_maps[0]
    reference_file = reference_file_path[0]

    mask_files = _first_glob(
        [
            os.path.join(nii_path, f"{directory}_bet_mask.nii.gz"),
            os.path.join(nii_path, f"{directory}_bet_mask.nii"),
            os.path.join(nii_path, "*bet_mask.nii.gz"),
            os.path.join(nii_path, "*bet_mask.nii"),
        ],
        exclude_keywords=["regis", "common"],
    )
    reference_dir = os.path.dirname(reference_file)
    reference_mask_files = _first_glob(
        [
            os.path.join(reference_dir, "reference_bet_mask.nii.gz"),
            os.path.join(reference_dir, "reference_bet_mask.nii"),
            os.path.join(reference_dir, "*bet_mask.nii.gz"),
            os.path.join(reference_dir, "*bet_mask.nii"),
        ],
        exclude_keywords=["regis", "common"],
    )
    if not mask_files or not reference_mask_files:
        return (
            directory,
            False,
            f"Original/reference BET mask not found for registration: {directory}",
        )
    mask_file = mask_files[0]
    reference_mask_file = reference_mask_files[0]

    regis_mat = os.path.join(
        nii_path,
        f"{directory}_regis.mat",
    )
    regis_mag = os.path.join(
        nii_path,
        f"{directory}_regis_mag.nii.gz",
    )
    regis_delta_b0_ppm = os.path.join(
        nii_path,
        f"{directory}_regis_deltB0_ppm.nii.gz",
    )
    regis_delta_b0_ppm_nii = regis_delta_b0_ppm.replace(".gz", "")
    regis_mask = os.path.join(nii_path, f"{directory}_regis_bet_mask.nii.gz")
    common_mask = os.path.join(nii_path, f"{directory}_regis_common_mask.nii.gz")
    reliable_delta_b0_ppm = os.path.join(
        nii_path,
        f"{directory}_regis_deltB0_ppm_common.nii.gz",
    )
    qc_path = os.path.join(nii_path, f"{directory}_registration_qc.json")

    print("=" * 80)
    print(f">> [{directory}] registration magnitude: {magnitude_file}")
    print(f">> [{directory}] registration ppm      : {delta_b0_map}")
    print(f">> [{directory}] registration ref      : {reference_file}")
    print(f">> [{directory}] registration mask     : {mask_file}")

    flirt(
        src=magnitude_file,
        ref=reference_file,
        omat=regis_mat,
        out=regis_mag,
        dof=REGISTRATION_DOF,
        cost=REGISTRATION_COST,
        interp="trilinear",
    )

    flirt(
        src=delta_b0_map,
        ref=reference_file,
        applyxfm=True,
        init=regis_mat,
        out=regis_delta_b0_ppm,
        interp="trilinear",
    )

    # Masks are categorical data: always use nearest-neighbour interpolation.
    flirt(
        src=mask_file,
        ref=reference_file,
        applyxfm=True,
        init=regis_mat,
        out=regis_mask,
        interp="nearestneighbour",
    )

    if not os.path.exists(regis_delta_b0_ppm):
        raise FileNotFoundError(
            f"Registered ppm was not generated: {regis_delta_b0_ppm}"
        )
    if not os.path.exists(regis_mask):
        raise FileNotFoundError(f"Registered mask was not generated: {regis_mask}")

    ref_img = nib.load(reference_file)
    ref_mask_img = nib.load(reference_mask_file)
    reg_mask_img = nib.load(regis_mask)
    reg_ppm_img = nib.load(regis_delta_b0_ppm)
    _require_same_grid(ref_img, ref_mask_img, "reference BET mask")
    _require_same_grid(ref_img, reg_mask_img, "registered BET mask")
    _require_same_grid(ref_img, reg_ppm_img, "registered B0 ppm")

    ref_mask = ref_mask_img.get_fdata() > 0.5
    sequence_mask = reg_mask_img.get_fdata() > 0.5
    reliable_mask = ref_mask & sequence_mask
    if REGISTRATION_MASK_EROSION_ITERATIONS > 0:
        eroded = binary_erosion(
            reliable_mask,
            iterations=REGISTRATION_MASK_EROSION_ITERATIONS,
            border_value=0,
        )
        if np.any(eroded):
            reliable_mask = eroded
    if not np.any(reliable_mask):
        raise RuntimeError(f"Registered common mask is empty for {directory}")

    _save_binary_mask(
        reliable_mask,
        ref_img,
        common_mask,
        "Registered reference/sequence common reliable mask",
    )
    ppm_data = reg_ppm_img.get_fdata(dtype=np.float32)
    reliable_ppm = np.zeros_like(ppm_data, dtype=np.float32)
    valid_ppm = reliable_mask & np.isfinite(ppm_data)
    reliable_ppm[valid_ppm] = ppm_data[valid_ppm]
    ppm_header = ref_img.header.copy()
    ppm_header.set_data_dtype(np.float32)
    ppm_header["descrip"] = "Registered B0 ppm within eroded common reliable mask"
    nib.save(
        nib.Nifti1Image(reliable_ppm, ref_img.affine, ppm_header),
        reliable_delta_b0_ppm,
    )

    qc = _registration_qc(
        directory=directory,
        reference_file=reference_file,
        registered_magnitude=regis_mag,
        registered_mask=regis_mask,
        reference_mask=reference_mask_file,
        common_mask=common_mask,
        transform_path=regis_mat,
        output_path=qc_path,
    )
    print(
        f">> [{directory}] registration QC: mask Dice="
        f"{qc['registered_to_reference_mask_dice']:.4f}, "
        f"magnitude r={qc['magnitude_correlation_in_common_mask']}"
    )

    with gzip.open(regis_delta_b0_ppm, "rb") as f_in:
        with open(regis_delta_b0_ppm_nii, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)

    print(f">> [{directory}] registered ppm: {regis_delta_b0_ppm}")
    print(f">> [{directory}] registered mask: {regis_mask}")
    print(f">> [{directory}] reliable common mask: {common_mask}")
    print(f">> [{directory}] reliable ppm: {reliable_delta_b0_ppm}")
    print("=" * 80)

    return directory, True, f"Registration completed for {directory}"


def corigistrator(
    nifti_folder,
    reference_file_path,
    max_workers=None,
):

    if not reference_file_path:
        print("Reference file path not found.")
        return

    directories = _sorted_dirs(nifti_folder)
    workers = _default_workers(max_workers)
    failures = []

    print(f">> FLIRT registration workers = {workers}")
    print(f">> Reference file = {reference_file_path[0]}")
    print(">> Registration mode = rigid + registered reliable common masks")

    if workers <= 1:
        for directory in directories:
            try:
                _, ok, message = _register_one_sequence(
                    directory,
                    nifti_folder,
                    reference_file_path,
                )
                print(message)
                if not ok:
                    failures.append(message)
            except Exception as exc:
                message = f"Error registering {directory}: {exc}"
                print(message)
                failures.append(message)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _register_one_sequence,
                    directory,
                    nifti_folder,
                    reference_file_path,
                ): directory
                for directory in directories
            }

            for future in as_completed(futures):
                directory = futures[future]
                try:
                    _, ok, message = future.result()
                    print(message)
                    if not ok:
                        failures.append(message)
                except Exception as exc:
                    message = f"Error registering {directory}: {exc}"
                    print(message)
                    failures.append(message)

    if failures:
        print("\n!! Missing or failed registrations:")
        for message in failures:
            print(f"   - {message}")


if __name__ == "__main__":
    dicom_directory = r"Dicom_psh"
    nifti_folder = r"Nifti_psh_test"

    Frequency = 42.58 * 5

    process_dicom_to_deltaB0(
        dicom_directory=dicom_directory,
        nifti_folder=nifti_folder,
        delta_TE=None,
        Frequency=Frequency,
    )

    reference_file_path = get_reference_file(nifti_folder)
    corigistrator(nifti_folder, reference_file_path)

    print("Fighting, shut the lab down!")
