# A self-localizing B₀ shim array for concurrent TMS–fMRI at 5 T

This repository accompanies *A self-localizing B₀ shim array mounted on the stimulation coil for concurrent TMS–fMRI at 5 T*. It brings together the nine wire paths, the software used to localize the array and calculate shim settings, and derived MRI maps from eight participants.

The study assessed the static field perturbation caused by a TMS coil and its effect on echo-planar imaging (EPI). The stimulator was disconnected during imaging. No TMS pulses were delivered.

**Use is limited to non-commercial reproduction and verification of the results reported in the accompanying paper.** See [Rights and permissions](#rights-and-permissions).

- **Reproduce the reported imaging metrics** using the [data guide](#data-guide) and [Python example](#calculate-the-study-metrics). Only NumPy and NiBabel are needed.
- **Review the study workflow** in [Shim UI](#shim-ui). The full workflow requires additional inputs that are not included in the release.
- **Inspect the coil geometry** in [Coil_trace](Shim_UI/Coil_trace). Each workbook contains one wire path.

## Repository layout

The complete release uses three top-level directories. The code example also accepts a local copy with B0 and EPI inside a data directory.

```text
.
├── B0/
│   ├── Fields/                32 frequency difference maps
│   └── Masks/                 24 evaluation masks
├── EPI/
│   ├── Masks/                 16 analysis masks
│   ├── Relative_intensity/    32 mean signal ratio maps
│   └── tSNR/                  40 temporal signal-to-noise ratio maps
└── Shim_UI/
    ├── main.py               PyQt5 application
    ├── requirements.txt      Python dependencies
    ├── Codes/                Processing, localization and optimization
    ├── Coil_trace/           ch1.xlsx through ch9.xlsx
    └── Picture/              Interface icons and images
```

## Data guide

P1–P8 identify the same participants across B0 and EPI. Each file is a three-dimensional NIfTI image. Compare conditions within a participant using the supplied masks. B0 and EPI have different grids. Use the masks in the corresponding directory and preserve the image affines.

| File suffix | Acquisition | Correction |
|---|---|---|
| No-TMS | Coil and array absent | Reference for all comparisons |
| TMS | Coil and array present | No additional correction |
| SH | Coil and array present | Scanner first- and second-order spherical harmonic shims |
| AS | Coil and array present | Nine-channel active shim array |
| JS | Coil and array present | Joint scanner and array shimming |

### B₀ maps

Each file in `B0/Fields` contains the registered frequency difference in Hz for one condition relative to No-TMS. For example, `P1_JS.nii.gz` is the residual frequency offset after joint shimming for P1. The reference has already been subtracted. These maps describe measured outcomes. They are distinct from predicted unit-current fields.

| Mask in B0/Masks | Use |
|---|---|
| P1_common_support.nii.gz | Shared valid coverage of the four difference maps. Use for displacement estimates. Through-slice gradients also require valid neighbors on both sides. |
| P1_brain.nii.gz | Whole-brain RMS evaluation. Derived by one six-neighbor erosion of the common support. |
| P1_ROI.nii.gz | Regional RMS evaluation. Intersection of the optimization ROI with the uneroded common support. |

For each participant and condition, compute RMS as the square root of the mean squared frequency difference inside the selected mask. Retain the spatial mean. Use the supplied masks directly because selecting nonzero voxels from each final map separately can change the comparison region.

### EPI maps

| Directory | Definition | Mask |
|---|---|---|
| EPI/Relative_intensity | Mean EPI signal divided by the same participant's No-TMS mean signal at each voxel | P1_intensity.nii.gz |
| EPI/tSNR | Temporal signal-to-noise ratio for each of the five acquisitions, including No-TMS | P1_tsnr.nii.gz |

The primary signal threshold is 0.5. Within the intensity mask, define initial loss as voxels with a TMS signal ratio below 0.5. A voxel recovers when its ratio reaches at least 0.5 after correction. Recovery is a percentage of the initial loss region. New loss is the number of previously unaffected voxels that fall below the threshold, expressed as a percentage of the entire intensity mask.

For whole-brain tSNR, average over the tSNR mask. For regional tSNR, intersect that mask with the initial loss region. Values outside the relevant mask should be excluded.

## Calculate the study metrics

Install the two analysis dependencies with `python -m pip install numpy nibabel`. Run this example from the repository root with the complete data folders. It reads all 144 images, calculates participant-level metrics, and prints group means and sample standard deviations. Each participant contributes equally.

```python
from pathlib import Path
import nibabel as nib
import numpy as np

root = Path(".") if Path("B0").is_dir() else Path("data")
results = {c: [] for c in ("TMS", "SH", "AS", "JS")}
reference = []

for i in range(1, 9):
    def read(folder, suffix):
        path = root / folder / f"P{i}_{suffix}.nii.gz"
        return nib.load(path).get_fdata()

    brain = read("B0/Masks", "brain") > 0
    roi = read("B0/Masks", "ROI") > 0
    support = read("B0/Masks", "common_support") > 0
    assert not ((brain | roi) & ~support).any()
    intensity = read("EPI/Masks", "intensity") > 0
    temporal = read("EPI/Masks", "tsnr") > 0
    initial = intensity & (read("EPI/Relative_intensity", "TMS") < 0.5)
    assert initial.any() and (initial & temporal).any()
    reference.append(read("EPI/tSNR", "No-TMS")[temporal].mean())

    for condition, rows in results.items():
        field = read("B0/Fields", condition)
        ratio = read("EPI/Relative_intensity", condition)
        tsnr = read("EPI/tSNR", condition)
        rows.append([
            np.sqrt(np.mean(field[brain] ** 2)),
            np.sqrt(np.mean(field[roi] ** 2)),
            100 * np.mean(ratio[initial] >= 0.5),
            100 * np.mean((~initial & (ratio < 0.5))[intensity]),
            tsnr[temporal].mean(),
            tsnr[temporal & initial].mean(),
        ])

print("No-TMS whole-brain tSNR", np.mean(reference), np.std(reference, ddof=1))
print("Condition | brain Hz | ROI Hz | recovery % | new loss % | brain tSNR | regional tSNR")
for condition, rows in results.items():
    values = np.asarray(rows)
    cells = [f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" for x in values.T]
    if condition == "TMS":
        cells[2:4] = ["—", "—"]
    print(condition, *cells, sep=" | ")
```

### Expected group means

| Condition | Whole-brain RMS (Hz) | ROI RMS (Hz) | Recovery (%) | New loss (%) | Whole-brain tSNR |
|---|---:|---:|---:|---:|---:|
| No-TMS | — | — | — | — | 57.10 |
| TMS | 43.95 | 94.46 | — | — | 50.39 |
| SH | 16.40 | 16.83 | 71.8 | 3.11 | 49.52 |
| AS | 9.96 | 10.34 | 90.0 | 0.09 | 43.91 |
| JS | 7.20 | 9.65 | 90.6 | 0.17 | 46.82 |

The RMS values above are measured residuals. The bounded least-squares comparator in the paper was evaluated in simulation only. There is no corresponding BLS acquisition.

## Shim UI

### Installation

The study calculations used Python 3.12 on Linux x86-64. Use a graphical desktop for the application. For DICOM conversion and MRI preprocessing, install FSL and dcm2niix separately and configure the FSL shell environment. The Python packages in the requirements file provide interfaces to these tools.

From the repository root on Linux, run the following commands.

```bash
cd Shim_UI
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for tool in dcm2niix bet prelude fslmaths flirt; do command -v "$tool"; done
python main.py
```

Check that the command above prints a path for each external tool before running preprocessing. Start the application from Shim_UI so that relative paths to the icons resolve correctly. Exact optimizer outputs can vary slightly with the numerical libraries and platform.

### Wire paths and channel numbering

Each workbook contains three numeric columns in x, y, z order, in millimeters, without a header. Rows follow the wire path. Preserve row order because it defines the direction used in the field calculation.

### Study workflow

The steps below document the original analysis. They do not authorize use on new acquisitions. The software uses a separate writable project directory for each participant and pose. Copy the Coil_trace folder into it. The application saves the pose file and predicted fields in the parent of the selected trace folder. Keep the original files separate from working outputs.

1. **B0 Processing**. Convert dual-echo DICOM series, unwrap phase, register maps and inspect the masks. For the coil-induced target, subtract No-TMS from TMS. For each marker, subtract the current-off TMS map from its current-on map. Verify the subtraction order and units. The supplied preprocessing code assumes 5 T.
2. **SH Only**. Provide the registered target, masks, original scanner shim settings, native TMS image and TMS-to-reference transformation. The solver fits eight SH terms with bounds on the baseline plus each change. Inspect `SH_parameters.csv`.
3. **Unit Field Calculation**. Select ch1 and ch2 with their corresponding marker difference maps and masks. The study acquired each marker separately at 1 A. Run inverse localization, inspect the pose, then calculate the nine fields using the reference geometry. Outputs include `InverseLoc_Parameters.txt` and `TMS_ash_profile_nii/ch1_nii_deltaFieldmap.nii` through `ch9_nii_deltaFieldmap.nii` in Hz/A.
4. **AS Only**. Fit the nine array currents to the uncorrected target with a limit of ±3.5 A per channel. Inspect `shim_currents_optimized.txt`.
5. **JS**. Combine the array fields and scanner SH model using the same geometry and baseline settings. Inspect `Joint_parameters.csv` and the predicted residual map.

The study used limits of ±2000 in the scanner's native units (µT/m for first-order terms and µT/m² for second-order terms). These settings describe the modeled hardware. The application provides research calculations and does not establish safe operating limits for another system.

### What can be reproduced

The released maps support the measured B₀ and EPI summaries above. Repeating localization and fitting from the original scans requires additional marker maps, native images, transformations, and scanner baselines. Recomputing tSNR from individual volumes requires the original EPI time series. The processed maps alone do not provide these inputs.

## Data and code availability

The public release includes the derived maps and masks, the analysis interface and its source code, and all nine wire paths. Raw human MRI acquisitions and four-dimensional EPI time series are excluded. The [amplifier firmware and control software](https://github.com/EyRaInCg-1/Shim-gui-Teensy4.1-control) are maintained separately.

## Rights and permissions

**Permission is limited to reproducing and verifying this paper’s results.** All other rights are reserved by the respective rights holders.

You may view the materials and, solely for non-commercial reproduction or verification of results reported in the accompanying paper, download and make the necessary local copies, install and run the supplied code, and process the supplied maps, masks and wire-path files. You may save the resulting measurements locally and compare them with the paper. Keep all existing copyright and attribution notices with your copies.

No other use is authorized. In particular, this permission does not cover:

- applying the software to other datasets, participants or research questions, even for non-commercial academic research or teaching
- modifying or redistributing the materials, publishing copies or adaptations, or incorporating them into other software, datasets or products
- using the wire paths to design, fabricate or manufacture coils or other devices
- commercial research, product development, paid services or any other commercial use

For any other use, contact the corresponding author, Zhihua Ren ([renzhh@shanghaitech.edu.cn](mailto:renzhh@shanghaitech.edu.cn)), to request prior written permission from the relevant rights holders. Citation alone does not expand this permission. No patent or trademark license is granted.

These terms cover only rights controlled by the respective rights holders. They do not limit rights independently granted by applicable law, the [GitHub Terms of Service](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#5-license-grant-to-other-users) or applicable third-party licenses. Separately hosted software is governed by its own terms.
