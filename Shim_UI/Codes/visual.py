"""Qt widgets for visualizing field maps and masked overlays."""

import numpy as np
import numpy.ma as ma
import nibabel as nib
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.ndimage import gaussian_filter
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from PyQt5.QtWidgets import *
from PyQt5.QtGui import QIcon
from PyQt5.QtCore import Qt, QTimer, QSize
import os
import datetime

try:
    import colorcet as cc
except ImportError:
    cc = None


class ResultItemWidget(QFrame):
    # Light smoothing used only for visualization/export.

    DISPLAY_GAUSSIAN_SIGMA = 0.0

    def __init__(
        self,
        file_path,
        title_text,
        mag_path=None,
        save_root=None,
        mask_paths=None,
        display_gaussian_sigma=None,
    ):
        super().__init__()

        self.save_root = save_root
        self.setFixedHeight(340)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setStyleSheet(
            "QFrame { background: #FFF; border: 1px solid #CBD5E1; "
            "border-radius: 6px; margin-bottom: 8px; font-family: Arial; }"
        )

        self.file_path = file_path
        self.mask_paths = mask_paths or []
        self.display_gaussian_sigma = (
            self.DISPLAY_GAUSSIAN_SIGMA
            if display_gaussian_sigma is None
            else float(display_gaussian_sigma)
        )

        img = nib.load(file_path)
        self.image = img
        self.affine = np.asarray(img.affine, dtype=np.float64)
        self.data = img.get_fdata()
        self.shape = self.data.shape

        self.visual_mask = self._build_visual_mask(self.mask_paths)

        # Smooth only the visualization copy. The loaded NIfTI array in
        # self.data remains untouched and is never written back to disk.
        self.display_data = self._create_smoothed_display_data(
            self.data,
            self.visual_mask,
            sigma=self.display_gaussian_sigma,
        )

        self.mag_data = None
        if mag_path and os.path.exists(mag_path):
            try:
                magnitude_image = nib.load(mag_path)
                self._require_same_grid(magnitude_image, "magnitude background")
                m = magnitude_image.get_fdata()
                mmax = float(np.nanmax(m)) if m is not None else 0.0
                self.mag_data = (m / mmax) if mmax > 0 else m
            except Exception as e:
                raise ValueError(f"Failed to load aligned magnitude background: {e}") from e

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 8, 10, 8)
        main_layout.setSpacing(5)

        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setAlignment(Qt.AlignVCenter)

        full_title = f"Result: {title_text} | File: {os.path.basename(file_path)}"
        title_lbl = QLabel(full_title)
        title_lbl.setToolTip(full_title)
        title_lbl.setMinimumWidth(0)

        title_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        title_lbl.setStyleSheet(
            "font: bold 18px Arial; color: #004A60; "
            "border: none; padding-left: 5px;"
        )
        header_layout.addWidget(title_lbl, 1, alignment=Qt.AlignVCenter)
        header_layout.addStretch(0)

        # Colormap selector: Jet / Colorcet D9

        cmap_lbl = QLabel("Colormap:")
        cmap_lbl.setStyleSheet(
            "border:none; font-size: 13px; color: #475569; font-weight: bold;"
        )
        header_layout.addWidget(cmap_lbl, alignment=Qt.AlignVCenter)

        self.cmap_combo = QComboBox()
        self.cmap_combo.setFixedWidth(125)
        self.cmap_combo.setStyleSheet(
            "QComboBox {"
            "  border: 1px solid #94A3B8;"
            "  border-radius: 3px;"
            "  padding: 3px 7px;"
            "  background: #FFF;"
            "  color: #0F172A;"
            "  font-size: 13px;"
            "  font-weight: bold;"
            "}"
            "QComboBox:hover { border: 1px solid #a40008; }"
            "QComboBox::drop-down { border: none; width: 20px; }"
        )
        self.cmap_combo.addItem("Jet", "jet")
        self.cmap_combo.addItem("Colorcet D9", "colorcet_d9")
        self.cmap_combo.setCurrentIndex(0)

        if cc is None:
            d9_item = self.cmap_combo.model().item(1)
            if d9_item is not None:
                d9_item.setEnabled(False)
            self.cmap_combo.setToolTip(
                "Colorcet D9 requires the colorcet package: pip install colorcet"
            )
        else:
            self.cmap_combo.setToolTip(
                "Choose the field-map colormap: Jet or Colorcet D9"
            )

        self.cmap_combo.currentIndexChanged.connect(
            lambda _: self.update_plot()
        )
        header_layout.addWidget(self.cmap_combo, alignment=Qt.AlignVCenter)
        header_layout.addSpacing(10)

        for v_name, default_val in [("Vmin:", "-150"), ("Vmax:", "150")]:
            lbl = QLabel(v_name)
            lbl.setStyleSheet(
                "border:none; font-size: 14px; color: #475569; font-weight: bold;"
            )
            header_layout.addWidget(lbl, alignment=Qt.AlignVCenter)

            in_box = QLineEdit(default_val)
            in_box.setFixedWidth(55)
            in_box.setAlignment(Qt.AlignCenter)
            in_box.setStyleSheet(
                "border: 1px solid #94A3B8; border-radius: 3px; padding: 2px; "
                "font-size: 14px; font-weight: bold; color: #0F172A;"
            )
            in_box.textChanged.connect(self.update_plot)

            if v_name == "Vmin:":
                self.vmin_input = in_box
            else:
                self.vmax_input = in_box

            header_layout.addWidget(in_box, alignment=Qt.AlignVCenter)
            header_layout.addSpacing(10)

        btn_save = QPushButton()
        btn_save.setFixedSize(32, 32)
        btn_save.setIcon(QIcon("Picture/save.png"))
        btn_save.setToolTip("Save High-Res Image to Results folder")
        btn_save.setStyleSheet(
            """
            QPushButton {
                border: 1px solid #CBD5E1;
                border-radius: 4px;
                background: #F8FAFC;
            }
            QPushButton:hover { background: #E2E8F0; }
            """
        )
        btn_save.clicked.connect(self.save_snapshot)
        header_layout.addWidget(btn_save)

        main_layout.addLayout(header_layout)

        self.fig = plt.figure(figsize=(12, 2.6), facecolor="#FFF")
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setStyleSheet("border: none;")
        self.canvas.setFixedHeight(260)
        self.canvas.setMinimumWidth(0)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        main_layout.addWidget(self.canvas)

        self.axes = self.fig.subplots(1, 3)
        self.fig.subplots_adjust(
            left=0.02,
            right=0.90,
            bottom=0.05,
            top=0.85,
            wspace=0.1,
        )
        self.cbar_ax = self.fig.add_axes([0.92, 0.1, 0.015, 0.75])

        slider_layout = QHBoxLayout()
        slider_layout.setContentsMargins(60, 0, 90, 5)
        slider_layout.setSpacing(80)

        self.sliders = {}
        for idx, name in enumerate(["Sagittal", "Coronal", "Axial"]):
            slider = QSlider(Qt.Horizontal)
            slider.setMinimum(0)
            slider.setMaximum(self.shape[idx] - 1)
            slider.setValue(self.shape[idx] // 2)
            slider.setStyleSheet(
                """
                QSlider::groove:horizontal {
                    border: 1px solid #CBD5E1;
                    height: 5px;
                    background: #F1F5F9;
                    border-radius: 2px;
                }
                QSlider::handle:horizontal {
                    background: #004A60;
                    width: 14px;
                    margin: -5px 0;
                    border-radius: 7px;
                }
                """
            )
            slider.valueChanged.connect(self.update_plot)
            self.sliders[name] = slider
            slider_layout.addWidget(slider)

        main_layout.addLayout(slider_layout)
        main_layout.addStretch()

        self.update_plot()

    def _require_same_grid(self, image, label, atol=1e-4):
        if image.shape[:3] != self.shape[:3]:
            raise ValueError(
                f"{label} shape mismatch: {image.shape[:3]} vs {self.shape[:3]}"
            )
        if not np.allclose(image.affine, self.affine, atol=atol, rtol=1e-6):
            raise ValueError(
                f"{label} affine mismatch. Visualization requires field, mask, "
                "and background on the same reference grid."
            )

    def _build_visual_mask(self, mask_paths):
        if not mask_paths:
            return None

        final_mask = np.ones(self.shape, dtype=bool)
        used_count = 0

        print("=" * 80)
        print(">> Building visualization mask intersection")

        for mask_path in mask_paths:
            if not mask_path:
                print(">> [Visual Warning]: Empty mask path, skipped.")
                continue

            if not os.path.exists(mask_path):
                print(f">> [Visual Warning]: Mask not found, skipped: {mask_path}")
                continue

            try:
                mask_image = nib.load(mask_path)
                self._require_same_grid(mask_image, f"Mask {os.path.basename(mask_path)}")
                mask_data = mask_image.get_fdata()

                current_mask = np.isfinite(mask_data) & (mask_data > 0.5)
                final_mask &= current_mask
                used_count += 1

                print(f">> Visualization mask used: {mask_path}")
                print(
                    f"   current mask voxels: {np.count_nonzero(current_mask)}"
                )

            except Exception as e:
                raise ValueError(f"Invalid visualization mask {mask_path}: {e}") from e

        if used_count == 0:
            print(">> No valid visualization mask was loaded; using original display.")
            print("=" * 80)
            return None

        print(f">> Number of masks used: {used_count}")
        print(f">> Final intersection voxels: {np.count_nonzero(final_mask)}")
        print("=" * 80)

        return final_mask

    def _create_smoothed_display_data(self, data, visual_mask=None, sigma=0.45):
        """
        Create a lightly Gaussian-smoothed copy for display only.

        Weighted, mask-aware smoothing prevents zero-valued background from
        bleeding into the valid field-map region. If a visualization mask is
        supplied, it defines the valid smoothing region; otherwise finite,
        non-zero voxels are used, matching the original display behavior.
        """
        arr = np.asarray(data, dtype=np.float64)
        if sigma is None or sigma <= 0:
            return arr.copy()

        if visual_mask is not None:
            valid = np.asarray(visual_mask, dtype=bool) & np.isfinite(arr)
        else:
            valid = np.isfinite(arr) & (arr != 0)

        if not np.any(valid):
            return arr.copy()

        weighted_data = np.where(valid, arr, 0.0)
        weights = valid.astype(np.float64)

        numerator = gaussian_filter(
            weighted_data,
            sigma=sigma,
            mode="nearest",
        )
        denominator = gaussian_filter(
            weights,
            sigma=sigma,
            mode="nearest",
        )

        smoothed = np.zeros_like(arr, dtype=np.float64)
        good = denominator > 1e-8
        smoothed[good] = numerator[good] / denominator[good]

        # Preserve NaN background and keep non-valid finite background at zero.
        smoothed[~np.isfinite(arr)] = np.nan
        smoothed[~valid & np.isfinite(arr)] = 0.0
        return smoothed

    def _get_selected_colormap(self):
        """Return the currently selected Matplotlib colormap."""
        selected = self.cmap_combo.currentData()

        if selected == "colorcet_d9" and cc is not None:
            # Colorcet's Matplotlib name for D9 is CET_D9.
            return cc.cm["CET_D9"]

        return plt.get_cmap("jet")

    def update_plot(self):
        try:
            vmin = float(self.vmin_input.text() or -150)
            vmax = float(self.vmax_input.text() or 150)
        except ValueError:
            vmin, vmax = -150, 150

        selected_cmap = self._get_selected_colormap()

        s = self.sliders["Sagittal"].value()
        c = self.sliders["Coronal"].value()
        a = self.sliders["Axial"].value()

        slices_ov = [
            (self.display_data[s, :, :].T, "Sagittal", s),
            (self.display_data[:, c, :].T, "Coronal", c),
            (self.display_data[:, :, a].T, "Axial", a),
        ]

        if self.visual_mask is not None:
            mask_slices = [
                self.visual_mask[s, :, :].T,
                self.visual_mask[:, c, :].T,
                self.visual_mask[:, :, a].T,
            ]
        else:
            mask_slices = [None, None, None]

        if self.mag_data is not None:
            try:
                bg_slices = [
                    self.mag_data[s, :, :].T,
                    self.mag_data[:, c, :].T,
                    self.mag_data[:, :, a].T,
                ]
            except IndexError:
                bg_slices = [None, None, None]
        else:
            bg_slices = [None, None, None]

        im_for_cbar = None

        for i, (ov, view_name, val) in enumerate(slices_ov):
            ax = self.axes[i]
            ax.clear()
            bg = bg_slices[i]

            if bg is not None:
                ax.imshow(
                    ma.masked_invalid(bg),
                    cmap="gray",
                    origin="lower",
                    interpolation="nearest",
                )

            # Zero is a valid B0 value inside a reliable mask. Only use zero as
            # background when no explicit mask is available.
            invalid_region = ~np.isfinite(ov)

            current_mask = mask_slices[i]
            if current_mask is not None:
                invalid_region |= ~current_mask
            else:
                invalid_region |= ov == 0

            overlay = ma.masked_where(invalid_region, ov)
            alpha_val = 1.0

            im = ax.imshow(
                overlay,
                cmap=selected_cmap,
                alpha=alpha_val,
                origin="lower",
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )
            im_for_cbar = im

            ax.set_title(
                f"{view_name} (Slice: {val})",
                fontsize=14,
                fontweight="bold",
            )
            ax.axis("off")

        self.cbar_ax.clear()
        if im_for_cbar is not None:
            cb = self.fig.colorbar(im_for_cbar, cax=self.cbar_ax)
            cb.ax.tick_params(labelsize=12)

        self.canvas.draw()

    def _create_export_figure(self):
        """
        Create a dedicated high-resolution export figure.

        The on-screen canvas is deliberately left unchanged.  The exported
        image removes the ``Sagittal/Coronal/Axial (Slice: ...)`` title row and
        places the three views directly next to one another, while preserving
        the same slice indices, orientation, background, overlay, mask,
        colormap, and Vmin/Vmax values shown in the GUI.
        """
        try:
            vmin = float(self.vmin_input.text() or -150)
            vmax = float(self.vmax_input.text() or 150)
        except ValueError:
            vmin, vmax = -150, 150

        selected_cmap = self._get_selected_colormap()

        s = self.sliders["Sagittal"].value()
        c = self.sliders["Coronal"].value()
        a = self.sliders["Axial"].value()

        overlay_slices = [
            self.display_data[s, :, :].T,
            self.display_data[:, c, :].T,
            self.display_data[:, :, a].T,
        ]

        if self.visual_mask is not None:
            mask_slices = [
                self.visual_mask[s, :, :].T,
                self.visual_mask[:, c, :].T,
                self.visual_mask[:, :, a].T,
            ]
        else:
            mask_slices = [None, None, None]

        if self.mag_data is not None:
            try:
                background_slices = [
                    self.mag_data[s, :, :].T,
                    self.mag_data[:, c, :].T,
                    self.mag_data[:, :, a].T,
                ]
            except IndexError:
                background_slices = [None, None, None]
        else:
            background_slices = [None, None, None]

        # Use the actual slice aspect ratios as the axes width ratios. This
        # keeps every view geometrically unchanged while allowing all three
        # panels to touch edge-to-edge in the exported image.
        aspect_ratios = [
            max(float(arr.shape[1]) / max(float(arr.shape[0]), 1.0), 1e-6)
            for arr in overlay_slices
        ]

        # Build the export canvas from the exact physical widths required by
        # the three images plus a compact colorbar.  There is deliberately no
        # unused outer canvas area, so bbox_inches="tight", pad_inches=0 can
        # remove the remaining file border completely.
        fig_height = 4.0
        panel_widths_in = [ratio * fig_height for ratio in aspect_ratios]
        colorbar_gap_in = 0.045
        colorbar_width_in = 0.085
        fig_width = (
            sum(panel_widths_in)
            + colorbar_gap_in
            + colorbar_width_in
        )

        export_fig = plt.figure(
            figsize=(fig_width, fig_height),
            facecolor="#FFF",
        )
        export_fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

        axes = []
        normalized_widths = [width / fig_width for width in panel_widths_in]

        current_x = 0.0
        for width in normalized_widths:
            ax = export_fig.add_axes([current_x, 0.0, width, 1.0])
            axes.append(ax)
            current_x += width  # exactly zero gap between image panels

        im_for_cbar = None
        for idx, ax in enumerate(axes):
            background = background_slices[idx]
            overlay = overlay_slices[idx]

            if background is not None:
                ax.imshow(
                    ma.masked_invalid(background),
                    cmap="gray",
                    origin="lower",
                    interpolation="nearest",
                )

            invalid_region = ~np.isfinite(overlay)
            current_mask = mask_slices[idx]
            if current_mask is not None:
                invalid_region |= ~current_mask
            else:
                invalid_region |= overlay == 0

            overlay_masked = ma.masked_where(invalid_region, overlay)
            im_for_cbar = ax.imshow(
                overlay_masked,
                cmap=selected_cmap,
                alpha=1.0,
                origin="lower",
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )

            # No view title or slice-number row in the saved image.
            ax.axis("off")

        if im_for_cbar is not None:
            colorbar_left = current_x + colorbar_gap_in / fig_width
            colorbar_width = colorbar_width_in / fig_width
            colorbar_ax = export_fig.add_axes(
                [colorbar_left, 0.03, colorbar_width, 0.94]
            )
            colorbar = export_fig.colorbar(im_for_cbar, cax=colorbar_ax)
            colorbar.ax.tick_params(labelsize=12, pad=2)

        return export_fig

    def save_snapshot(self):
        if self.save_root:
            target_dir = self.save_root
        else:
            target_dir = os.path.dirname(self.file_path)

        # save_root is treated as the final output directory.
        # The main window passes <Folder A>/Picture explicitly.
        save_dir = os.path.abspath(target_dir)
        os.makedirs(save_dir, exist_ok=True)

        fname = os.path.splitext(os.path.basename(self.file_path))[0]
        s = self.sliders["Sagittal"].value()
        c = self.sliders["Coronal"].value()
        a = self.sliders["Axial"].value()
        timestamp = datetime.datetime.now().strftime("%H%M%S")

        save_name = f"Vis_{fname}_S{s}_C{c}_A{a}_{timestamp}.png"
        full_path = os.path.join(save_dir, save_name)

        export_fig = None
        try:
            export_fig = self._create_export_figure()
            export_fig.savefig(
                full_path,
                dpi=600,
                facecolor="#FFF",
                bbox_inches="tight",
                pad_inches=0,
            )

            btn = self.sender()
            if btn is not None:
                original_style = btn.styleSheet()
                btn.setStyleSheet(
                    "background: #DEF7EC; border: 1px solid #10B981;"
                )
                QTimer.singleShot(
                    500,
                    lambda: btn.setStyleSheet(original_style),
                )

            print(f">> Saved High-Res: {full_path}")
        except Exception as e:
            print(f"Save failed: {e}")
        finally:
            if export_fig is not None:
                plt.close(export_fig)


class MriBoard(QScrollArea):
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setStyleSheet(
            "QScrollArea { border: none; background: transparent; }"
        )

        self.container = QWidget()
        self.container.setStyleSheet("background: transparent;")
        self.layout = QVBoxLayout(self.container)
        self.layout.setAlignment(Qt.AlignTop)
        self.layout.setContentsMargins(5, 5, 5, 5)
        self.layout.setSpacing(10)

        self.setWidget(self.container)

    def show_result(
        self,
        file_path,
        title_text,
        mag_path=None,
        save_root=None,
        mask_paths=None,
        display_gaussian_sigma=None,
    ):
        item = ResultItemWidget(
            file_path=file_path,
            title_text=title_text,
            mag_path=mag_path,
            save_root=save_root,
            mask_paths=mask_paths,
            display_gaussian_sigma=display_gaussian_sigma,
        )
        self.layout.addWidget(item)
        QTimer.singleShot(
            100,
            lambda: self.verticalScrollBar().setValue(
                self.verticalScrollBar().maximum()
            ),
        )
