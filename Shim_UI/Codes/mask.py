import os
import datetime

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from PyQt5.QtWidgets import (
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QGridLayout,
    QPushButton,
)
from PyQt5.QtGui import QIcon
from PyQt5.QtCore import Qt, QTimer


def _resolve_save_dir(save_root=None, fallback_dir=None):
    if save_root:
        save_dir = os.path.abspath(save_root)
    elif fallback_dir:
        save_dir = os.path.abspath(fallback_dir)
    else:
        save_dir = os.getcwd()

    os.makedirs(save_dir, exist_ok=True)
    return save_dir


def _nifti_stem(path):
    name = os.path.basename(path)
    lower = name.lower()
    if lower.endswith(".nii.gz"):
        return name[:-7]
    if lower.endswith(".nii"):
        return name[:-4]
    return os.path.splitext(name)[0]


class ChartBoard(QFrame):
    def __init__(self, title="Simulated Currents (A)", save_root=None):
        super().__init__()
        self.save_root = save_root
        self.setStyleSheet(
            "QFrame { background: #FFF; border: 1px solid #CBD5E1; "
            "border-radius: 6px; margin-bottom: 8px; font-family: Arial; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)

        header = QHBoxLayout()
        lbl = QLabel(f"Result: {title}")
        lbl.setStyleSheet(
            "font: bold 18px Arial; color: #004A60; "
            "border: none; padding-left: 5px;"
        )
        header.addWidget(lbl)
        header.addStretch()

        self.btn_save = QPushButton()
        self.btn_save.setFixedSize(32, 32)
        self.btn_save.setIcon(QIcon("Picture/save.png"))
        self.btn_save.setToolTip("Save Chart (600 DPI)")
        self.btn_save.setStyleSheet(
            "QPushButton { border: 1px solid #CBD5E1; border-radius: 4px; "
            "background: #F8FAFC; } "
            "QPushButton:hover { background: #E2E8F0; }"
        )
        self.btn_save.clicked.connect(self.save_chart)
        header.addWidget(self.btn_save)

        layout.addLayout(header)

        self.fig = plt.figure(figsize=(9.8, 2.5), facecolor="#FFF")
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setFixedHeight(220)
        self.canvas.setStyleSheet("border: none;")
        layout.addWidget(self.canvas)

    def draw_bar(self, currents):
        self.fig.clf()
        ax = self.fig.add_subplot(111)
        x = range(1, len(currents) + 1)
        ax.bar(x, currents, color="#004A60")
        ax.set_xlabel("Channel Index", fontweight="bold")
        ax.set_ylabel("Current (A)", fontweight="bold")
        ax.set_xticks(list(x))
        ax.grid(axis="y", linestyle="--", alpha=0.7)
        self.fig.tight_layout()
        self.canvas.draw()

    def save_chart(self):
        save_dir = _resolve_save_dir(self.save_root)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(save_dir, f"Chart_Currents_{timestamp}.png")

        try:
            self.fig.savefig(path, dpi=600, bbox_inches="tight")
            print(f">> Saved High-Res: {path}")

            original_style = self.btn_save.styleSheet()
            self.btn_save.setStyleSheet(
                "background: #DEF7EC; border: 1px solid #10B981;"
            )
            QTimer.singleShot(
                500,
                lambda: self.btn_save.setStyleSheet(original_style),
            )
        except Exception as e:
            print(f">> Save chart failed: {e}")


class MaskSliderBoard(QFrame):
    def __init__(
        self,
        mask_path,
        mag_path=None,
        title="ROI Mask Overlay",
        save_root=None,
    ):
        super().__init__()
        self.mask_path = mask_path
        self.save_root = save_root

        self.setStyleSheet(
            "QFrame { background: #FFF; border: 1px solid #CBD5E1; "
            "border-radius: 6px; margin-bottom: 8px; font-family: Arial; }"
        )

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 8, 10, 8)
        main_layout.setSpacing(5)

        header = QHBoxLayout()
        lbl = QLabel(f"Result: {title}")
        lbl.setStyleSheet(
            "font: bold 18px Arial; color: #004A60; "
            "border: none; padding-left: 5px;"
        )
        header.addWidget(lbl)
        header.addStretch()

        self.btn_save = QPushButton()
        self.btn_save.setFixedSize(32, 32)
        self.btn_save.setIcon(QIcon("Picture/save.png"))
        self.btn_save.setToolTip("Save View (600 DPI)")
        self.btn_save.setStyleSheet(
            "QPushButton { border: 1px solid #CBD5E1; border-radius: 4px; "
            "background: #F8FAFC; } "
            "QPushButton:hover { background: #E2E8F0; }"
        )
        self.btn_save.clicked.connect(self.save_view)
        header.addWidget(self.btn_save)

        main_layout.addLayout(header)

        self.fig = plt.figure(figsize=(9.8, 3), facecolor="#000")
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setFixedHeight(260)
        main_layout.addWidget(self.canvas)

        self.axes = []

        controls = QFrame()
        controls.setStyleSheet("border:none; background:transparent;")
        c_layout = QGridLayout(controls)
        c_layout.setContentsMargins(0, 5, 0, 0)
        c_layout.setVerticalSpacing(8)

        self.sliders = {}
        for idx, (axis, name) in enumerate(
            [("x", "Sagittal"), ("y", "Coronal"), ("z", "Axial")]
        ):
            label = QLabel(f"{name}:")
            label.setStyleSheet(
                "font-weight:bold; color:#475569; font-size:12px;"
            )

            slider = QSlider(Qt.Horizontal)
            slider.setStyleSheet(
                """
                QSlider::groove:horizontal {
                    border: 1px solid #CBD5E1;
                    height: 4px;
                    background: #F1F5F9;
                    border-radius: 2px;
                }
                QSlider::handle:horizontal {
                    background: #004A60;
                    border: 1px solid #003D52;
                    width: 12px;
                    margin: -4px 0;
                    border-radius: 6px;
                }
                """
            )

            self.sliders[axis] = slider
            c_layout.addWidget(label, idx, 0)
            c_layout.addWidget(slider, idx, 1)

        main_layout.addWidget(controls)

        try:
            mask_image = nib.load(mask_path)
            self.mask_data = mask_image.get_fdata()

            if mag_path and os.path.exists(mag_path):
                magnitude_image = nib.load(mag_path)
                self.mag_data = magnitude_image.get_fdata()
                if self.mag_data.shape != self.mask_data.shape:
                    raise ValueError(
                        f"Magnitude shape {self.mag_data.shape} does not match "
                        f"mask shape {self.mask_data.shape}."
                    )
                if not np.allclose(
                    magnitude_image.affine,
                    mask_image.affine,
                    atol=1e-4,
                    rtol=1e-6,
                ):
                    raise ValueError(
                        "Magnitude affine does not match mask affine; refusing "
                        "to display a spatially invalid overlay."
                    )
            else:
                self.mag_data = np.zeros_like(self.mask_data)

            self.shape = self.mask_data.shape

            coords = np.array(np.nonzero(self.mask_data > 0))
            if coords.shape[1] > 0:
                self.init_pos = [
                    int(np.mean(coords[0])),
                    int(np.mean(coords[1])),
                    int(np.mean(coords[2])),
                ]
            else:
                self.init_pos = [size // 2 for size in self.shape]

            self.axes = self.fig.subplots(1, 3)
            self.fig.subplots_adjust(
                left=0.01,
                right=0.99,
                top=0.99,
                bottom=0.01,
                wspace=0.05,
            )

            axes_keys = ["x", "y", "z"]
            for i, axis in enumerate(axes_keys):
                self.sliders[axis].setRange(0, self.shape[i] - 1)
                self.sliders[axis].setValue(self.init_pos[i])

            for axis in axes_keys:
                self.sliders[axis].valueChanged.connect(self.update_views)

            self.update_views()

        except Exception as e:
            lbl.setText(f"{title} (Error: {e})")
            import traceback

            traceback.print_exc()

    def update_views(self):
        if len(self.axes) < 3:
            return

        cx = self.sliders["x"].value()
        cy = self.sliders["y"].value()
        cz = self.sliders["z"].value()

        for ax in self.axes:
            ax.clear()

        try:
            mag_sag = np.rot90(self.mag_data[cx, :, :])
            mask_sag = np.rot90(self.mask_data[cx, :, :])
            self.axes[0].imshow(mag_sag, cmap="gray", interpolation="nearest")
            rgba = np.zeros(mask_sag.shape + (4,))
            rgba[mask_sag > 0] = [1, 0, 0, 0.4]
            self.axes[0].imshow(rgba, interpolation="nearest")
            h, _ = mag_sag.shape
            self.axes[0].axhline(h - 1 - cz, color="#00FF00", lw=1, alpha=0.6)
            self.axes[0].axvline(cy, color="#00FF00", lw=1, alpha=0.6)
            self.axes[0].axis("off")
        except Exception as e:
            print(f">> Sagittal mask view failed: {e}")

        try:
            mag_cor = np.rot90(self.mag_data[:, cy, :])
            mask_cor = np.rot90(self.mask_data[:, cy, :])
            self.axes[1].imshow(mag_cor, cmap="gray", interpolation="nearest")
            rgba = np.zeros(mask_cor.shape + (4,))
            rgba[mask_cor > 0] = [1, 0, 0, 0.4]
            self.axes[1].imshow(rgba, interpolation="nearest")
            h, _ = mag_cor.shape
            self.axes[1].axhline(h - 1 - cz, color="#00FF00", lw=1, alpha=0.6)
            self.axes[1].axvline(cx, color="#00FF00", lw=1, alpha=0.6)
            self.axes[1].axis("off")
        except Exception as e:
            print(f">> Coronal mask view failed: {e}")

        try:
            mag_axi = np.rot90(self.mag_data[:, :, cz])
            mask_axi = np.rot90(self.mask_data[:, :, cz])
            self.axes[2].imshow(mag_axi, cmap="gray", interpolation="nearest")
            rgba = np.zeros(mask_axi.shape + (4,))
            rgba[mask_axi > 0] = [1, 0, 0, 0.4]
            self.axes[2].imshow(rgba, interpolation="nearest")
            h, _ = mag_axi.shape
            self.axes[2].axhline(h - 1 - cy, color="#00FF00", lw=1, alpha=0.6)
            self.axes[2].axvline(cx, color="#00FF00", lw=1, alpha=0.6)
            self.axes[2].axis("off")
        except Exception as e:
            print(f">> Axial mask view failed: {e}")

        self.canvas.draw()

    def save_view(self):
        fallback_dir = os.path.dirname(os.path.abspath(self.mask_path))
        save_dir = _resolve_save_dir(self.save_root, fallback_dir)

        fname = _nifti_stem(self.mask_path)
        x = self.sliders["x"].value()
        y = self.sliders["y"].value()
        z = self.sliders["z"].value()
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        path = os.path.join(
            save_dir,
            f"Vis_{fname}_X{x}_Y{y}_Z{z}_{timestamp}.png",
        )

        try:
            self.fig.savefig(path, dpi=600, bbox_inches="tight")
            print(f">> Saved High-Res: {path}")

            original_style = self.btn_save.styleSheet()
            self.btn_save.setStyleSheet(
                "background: #DEF7EC; border: 1px solid #10B981;"
            )
            QTimer.singleShot(
                500,
                lambda: self.btn_save.setStyleSheet(original_style),
            )
        except Exception as e:
            print(f">> Save mask view failed: {e}")
