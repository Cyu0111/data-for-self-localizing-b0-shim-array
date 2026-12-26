import sys, os, glob, json
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import nibabel as nib

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas


from Codes import visual, TMS_coil_pattern, inverse_loc, mask

# Active Shimming invariant:
# ROI mask is used only for ROI overlay; optimized B0 field is displayed within
# the voxelwise intersection of TMS and reference full-brain masks.


class WorkerThread(QThread):
    finished = pyqtSignal(); error = pyqtSignal(str)
    def __init__(self, d_dir, n_dir):
        super().__init__()
        self.d, self.n = d_dir, n_dir
    def run(self):
        try:
            from Codes import B0_cal
            TE, FREQ = 0.00264, 42.58 * 5
            workers = int(os.environ.get("B0_MAX_WORKERS", os.cpu_count() or 1))
            print(f">> UI B0 worker number = {workers}")
            B0_cal.process_dicom_to_deltaB0(self.d, self.n, TE, FREQ, max_workers=workers)
            B0_cal.corigistrator(self.n, B0_cal.get_reference_file(self.n), max_workers=workers)
            self.finished.emit()
        except Exception as e:
            self.error.emit(str(e))

class InverseLocThread(QThread):
    finished = pyqtSignal(tuple, tuple, tuple)
    error = pyqtSignal(str)
    def __init__(self, kwargs):
        super().__init__()
        self.kwargs = kwargs
    def run(self):
        try:
            self.diagnostics = {}
            plot_data, pose_data, metrics_data = inverse_loc.execute_optimization(
                **self.kwargs, diagnostics=self.diagnostics
            )
            self.finished.emit(plot_data, pose_data, metrics_data)
        except Exception as e:
            self.error.emit(str(e))

class CalcFieldThread(QThread):
    finished = pyqtSignal(list, str)
    error = pyqtSignal(str)
    def __init__(self, txt_path, coil_dir, n_dir, ref_mask_path):
        super().__init__()
        self.txt_path, self.coil_dir, self.n_dir, self.ref_mask_path = txt_path, coil_dir, n_dir, ref_mask_path
    def run(self):
        try:
            from Codes import Field
            paths, mag = Field.generate_fields(self.txt_path, self.coil_dir, self.n_dir, self.ref_mask_path)
            self.finished.emit(paths, mag or "")
        except Exception as e:
            self.error.emit(str(e))

class ShimmingThread(QThread):
    finished = pyqtSignal(list, str, str)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)

    def __init__(self, target_b0, unit_dir, tms_mask_path, reference_mask_path):
        super().__init__()
        self.target_b0 = target_b0
        self.unit_dir = unit_dir
        self.tms_mask_path = tms_mask_path
        self.reference_mask_path = reference_mask_path
    def run(self):
        try:
            from Codes import ActiveShim as active_shim_module
            res = active_shim_module.run_active_shimming(
                self.target_b0,
                self.unit_dir,
                self.tms_mask_path,
                self.reference_mask_path,
                progress_callback=self.progress.emit
            )
            self.finished.emit(*res)
        except Exception as e:
            self.error.emit(str(e))


class SHOnlyThread(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(
        self,
        target_b0,
        brain_mask,
        output_dir,
        reference_ppm=None,
        roi_candidate_tms_mask=None,
        roi_candidate_reference_mask=None,
        limit_sh_delta=False,
        limit_energy=1e5,
        sh_source_path=None,
        sh_transform_path=None,
        sh_search_dirs=None,
        original_sh_parameters=None,
        hardware_limit=2000.0,
    ):
        super().__init__()
        self.target_b0 = target_b0
        self.brain_mask = brain_mask
        self.output_dir = output_dir
        self.reference_ppm = reference_ppm
        self.roi_candidate_tms_mask = roi_candidate_tms_mask
        self.roi_candidate_reference_mask = roi_candidate_reference_mask
        self.limit_sh_delta = limit_sh_delta
        self.limit_energy = limit_energy
        self.sh_source_path = sh_source_path
        self.sh_transform_path = sh_transform_path
        self.sh_search_dirs = sh_search_dirs
        self.original_sh_parameters = original_sh_parameters
        self.hardware_limit = hardware_limit

    def run(self):
        try:
            from Codes.SH_Only import run_sh_only
            result = run_sh_only(
                self.target_b0,
                self.brain_mask,
                output_dir=self.output_dir,
                roi_candidate_tms_mask_path=self.roi_candidate_tms_mask,
                roi_candidate_reference_mask_path=self.roi_candidate_reference_mask,
                reference_ppm_path=self.reference_ppm,
                limit_sh_delta=self.limit_sh_delta,
                limit_energy=self.limit_energy,
                sh_source_path=self.sh_source_path,
                sh_transform_path=self.sh_transform_path,
                sh_search_dirs=self.sh_search_dirs,
                original_sh_parameters=self.original_sh_parameters,
                hardware_limit=self.hardware_limit,
            )
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))

class JointThread(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)

    def __init__(
        self,
        target_b0,
        unit_dir,
        roi_mask,
        reference_mask,
        tms_mask,
        reference_ppm,
        output_dir,
        limit_sh_delta=False,
        limit_energy=1e5,
        sh_source_path=None,
        sh_transform_path=None,
        sh_search_dirs=None,
        original_sh_parameters=None,
        hardware_limit=2000.0,
    ):
        super().__init__()
        self.target_b0 = target_b0
        self.unit_dir = unit_dir
        self.roi_mask = roi_mask
        self.reference_mask = reference_mask
        self.tms_mask = tms_mask
        self.reference_ppm = reference_ppm
        self.output_dir = output_dir
        self.limit_sh_delta = limit_sh_delta
        self.limit_energy = limit_energy
        self.sh_source_path = sh_source_path
        self.sh_transform_path = sh_transform_path
        self.sh_search_dirs = sh_search_dirs
        self.original_sh_parameters = original_sh_parameters
        self.hardware_limit = hardware_limit

    def run(self):
        try:
            from Codes.Joint import run_joint_shimming
            self.progress.emit(5)
            result = run_joint_shimming(
                self.target_b0,
                self.unit_dir,
                self.roi_mask,
                self.reference_mask,
                self.tms_mask,
                self.reference_ppm,
                output_dir=self.output_dir,
                save_diagnostics=True,
                limit_sh_delta=self.limit_sh_delta,
                limit_energy=self.limit_energy,
                sh_source_path=self.sh_source_path,
                sh_transform_path=self.sh_transform_path,
                sh_search_dirs=self.sh_search_dirs,
                original_sh_parameters=self.original_sh_parameters,
                hardware_limit=self.hardware_limit,
            )
            self.progress.emit(100)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))

class PremiumMessageBox(QDialog):
    def __init__(self, parent, title, message, is_error=False):
        super().__init__(parent)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.Dialog)
        self.setAttribute(Qt.WA_TranslucentBackground)
        clr = "#E11D48" if is_error else "#a40008"
        self.resize(460, 240)
        f = QFrame(self); f.setGeometry(10, 10, 440, 220)
        f.setStyleSheet(f"background:#FFF; border:1px solid #E2E8F0; border-radius:10px;")
        shadow = QGraphicsDropShadowEffect(self, blurRadius=25, xOffset=0, yOffset=8, color=QColor(0,0,0,60))
        f.setGraphicsEffect(shadow)
        l = QVBoxLayout(f); l.setContentsMargins(0,0,0,0); l.setSpacing(0)
        head = QWidget(); head.setFixedHeight(50); head.setStyleSheet("background:#F8FAFC; border-bottom:1px solid #F1F5F9;")
        hl = QHBoxLayout(head); hl.addWidget(QLabel(title, styleSheet=f"font:bold 15px Arial; color:{clr};"))
        l.addWidget(head)
        body = QHBoxLayout(); body.setContentsMargins(25,25,25,25); body.setSpacing(20)
        ic = QLabel("✕" if is_error else "✓"); ic.setFixedSize(40,40); ic.setAlignment(Qt.AlignCenter)
        ic.setStyleSheet(f"border:2px solid {clr}; border-radius:20px; color:{clr}; font:bold 20px Arial;")
        body.addWidget(ic)
        msg = QLabel(message); msg.setStyleSheet("font:14px Arial; color:#475569;"); msg.setWordWrap(True)
        body.addWidget(msg, 1); l.addLayout(body)
        foot = QHBoxLayout(); foot.setContentsMargins(20,0,20,15); foot.addStretch()
        btn = QPushButton("Confirm"); btn.setFixedSize(130,36); btn.setStyleSheet(f"background:{clr}; color:#FFF; border-radius:5px; font:bold 13px Arial;")
        btn.clicked.connect(self.accept); foot.addWidget(btn); l.addLayout(foot)

class InverseLocBoard(QFrame):
    def __init__(self):
        super().__init__()
        self.setStyleSheet("QFrame { background: #FFF; border: none; border-radius: 8px; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        self.fig = plt.figure(figsize=(8, 5.5), facecolor='#FFF')
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setFixedHeight(500)
        layout.addWidget(self.canvas)

        info_layout = QHBoxLayout()
        self.pose_lbl = QLabel()
        self.pose_lbl.setStyleSheet("background: #F8FAFC; border: 1px dashed #94A3B8; border-radius: 4px; padding: 10px; color: #004A60; font: bold 13px Consolas;")

        self.metrics_lbl = QLabel()
        self.metrics_lbl.setStyleSheet("background: #F8FAFC; border: 1px dashed #94A3B8; border-radius: 4px; padding: 10px; color: #004A60; font: bold 13px Consolas;")

        info_layout.addWidget(self.pose_lbl)
        info_layout.addWidget(self.metrics_lbl)
        layout.addLayout(info_layout)

        self.pose_lbl.hide()
        self.metrics_lbl.hide()

    def update_board(self, plot_data, pose_data, metrics_data):
        inverse_loc.draw_four_panels(self.fig, *plot_data)
        self.canvas.draw()

        x, y, z, rx, ry, rz = pose_data
        self.pose_lbl.setText(
            f"OPTIMIZED POSE\n"
            f"---------------------------------\n"
            f"Trans(mm): X={x*1000:6.2f} | Y={y*1000:6.2f} | Z={z*1000:6.2f}\n"
            f"Rot(deg) : Rx={np.degrees(rx):5.2f} | Ry={np.degrees(ry):5.2f} | Rz={np.degrees(rz):5.2f}"
        )

        m_A, m_B = metrics_data
        metrics_text = (
            f"{'METRICS':<15} | {'Coil A':<10} | {'Coil B':<10}\n"
            f"------------------------------------------\n"
            f"{'R² Score':<15} | {m_A[0]:<10.4f} | {m_B[0]:<10.4f}\n"
            f"{'Correlation':<15} | {m_A[1]:<10.4f} | {m_B[1]:<10.4f}\n"
            f"{'RMSE (Hz)':<15} | {m_A[2]:<10.2f} | {m_B[2]:<10.2f}\n"
            f"{'NRMSE (%)':<15} | {m_A[3]:<10.2f} | {m_B[3]:<10.2f}\n"
            f"{'Mean Bias':<15} | {m_A[4]:<10.2f} | {m_B[4]:<10.2f}"
        )
        self.metrics_lbl.setText(metrics_text)
        self.pose_lbl.show()
        self.metrics_lbl.show()


class SHParameterPanel(QFrame):
    MACHINE_ORDER = ["A10", "B11", "A11", "A20", "A21", "B21", "A22", "B22"]
    baseline_changed = pyqtSignal(str, str)

    def __init__(self, title="SH PARAMETERS"):
        super().__init__()
        self.delta_values = {name: 0.0 for name in self.MACHINE_ORDER}
        self.delta_edits = {}
        self.origin_edits = {}
        self.final_edits = {}
        self.setStyleSheet(
            "QFrame { background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px; }"
            "QLabel { border:none; color:#475569; }"
            "QLineEdit[readonly='true'] { background:#F8FAFC; color:#0F172A; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        heading = QLabel(title)
        heading.setStyleSheet("font:bold 14px Arial; color:#64748B;")
        layout.addWidget(heading)

        note = QLabel(
            "Enter original scanner SH settings once. SH and JS share these values; "
            "the applied setting is baseline + delta and is constrained to +/-2000."
        )
        note.setWordWrap(True)
        note.setStyleSheet("font:11px Arial; color:#64748B; border:none;")
        layout.addWidget(note)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        for col, text in enumerate(["Channel", "delta", "", "baseline", "", "applied"]):
            label = QLabel(text)
            label.setAlignment(Qt.AlignCenter)
            label.setStyleSheet("font:bold 12px Arial; color:#a40008;")
            grid.addWidget(label, 0, col)

        validator = QDoubleValidator(-2000.0, 2000.0, 4, self)
        validator.setNotation(QDoubleValidator.StandardNotation)

        for row, name in enumerate(self.MACHINE_ORDER, start=1):
            ch = QLabel(name)
            ch.setAlignment(Qt.AlignCenter)
            ch.setStyleSheet("font:bold 12px Arial; color:#475569;")
            grid.addWidget(ch, row, 0)

            delta_edit = QLineEdit("0.000")
            delta_edit.setReadOnly(True)
            delta_edit.setProperty("readonly", True)
            delta_edit.setAlignment(Qt.AlignRight)
            grid.addWidget(delta_edit, row, 1)

            plus = QLabel("+")
            plus.setAlignment(Qt.AlignCenter)
            plus.setStyleSheet("font:bold 16px Arial; color:#a40008;")
            grid.addWidget(plus, row, 2)

            origin_edit = QLineEdit()
            origin_edit.setPlaceholderText("s_base")
            origin_edit.setValidator(validator)
            origin_edit.setAlignment(Qt.AlignRight)
            origin_edit.returnPressed.connect(lambda n=name: self.focus_next_origin(n))
            origin_edit.textChanged.connect(lambda value, n=name: self._origin_text_changed(n, value))
            grid.addWidget(origin_edit, row, 3)

            equals = QLabel("=")
            equals.setAlignment(Qt.AlignCenter)
            equals.setStyleSheet("font:bold 16px Arial; color:#a40008;")
            grid.addWidget(equals, row, 4)

            final_edit = QLineEdit()
            final_edit.setReadOnly(True)
            final_edit.setProperty("readonly", True)
            final_edit.setAlignment(Qt.AlignRight)
            grid.addWidget(final_edit, row, 5)

            self.delta_edits[name] = delta_edit
            self.origin_edits[name] = origin_edit
            self.final_edits[name] = final_edit

        layout.addLayout(grid)

    def set_deltas(self, delta_by_name):
        for name in self.MACHINE_ORDER:
            value = float(delta_by_name.get(name, 0.0))
            self.delta_values[name] = value
            self.delta_edits[name].setText(f"{value:.3f}")
            self.update_final(name)

    def _origin_text_changed(self, name, value):
        self.update_final(name)
        self.baseline_changed.emit(name, value)

    def set_origin(self, name, value):
        if name not in self.origin_edits:
            return
        edit = self.origin_edits[name]
        previous = edit.blockSignals(True)
        edit.setText("" if value is None else str(value))
        edit.blockSignals(previous)
        self.update_final(name)

    def set_origins(self, values):
        values = values or {}
        previous = {name: self.origin_edits[name].blockSignals(True) for name in self.MACHINE_ORDER}
        try:
            for name in self.MACHINE_ORDER:
                value = values.get(name)
                self.origin_edits[name].setText("" if value is None else f"{float(value):.6f}")
                self.update_final(name)
        finally:
            for name, state in previous.items():
                self.origin_edits[name].blockSignals(state)

    def origin_values(self):
        values = {}
        missing = []
        for name in self.MACHINE_ORDER:
            text = self.origin_edits[name].text().strip()
            if not text:
                missing.append(name)
                continue
            try:
                value = float(text)
            except ValueError:
                raise ValueError(f"Invalid original SH parameter for {name}: {text}")
            if not np.isfinite(value):
                raise ValueError(f"Original SH parameter for {name} is not finite")
            values[name] = value
        if missing:
            raise ValueError("Missing original SH parameters: " + ", ".join(missing))
        return values

    def focus_next_origin(self, name):
        try:
            index = self.MACHINE_ORDER.index(name)
        except ValueError:
            return
        if index + 1 < len(self.MACHINE_ORDER):
            next_edit = self.origin_edits[self.MACHINE_ORDER[index + 1]]
            next_edit.setFocus()
            next_edit.selectAll()

    def update_final(self, name):
        text = self.origin_edits[name].text().strip()
        if not text:
            self.final_edits[name].clear()
            return
        try:
            origin = float(text)
        except ValueError:
            self.final_edits[name].clear()
            return
        self.final_edits[name].setText(f"{origin + self.delta_values.get(name, 0.0):.3f}")

    def summary_text(self):
        lines = []
        for name in self.MACHINE_ORDER:
            delta = self.delta_edits[name].text().strip() or "--"
            origin = self.origin_edits[name].text().strip() or "--"
            final = self.final_edits[name].text().strip() or "--"
            lines.append(f"{name:>3}: delta={delta:>10}  baseline={origin:>10}  applied={final:>10}")
        return "\n".join(lines)

class PremiumStudio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TMS Studio")
        self.resize(1350, 880)
        self.setWindowFlags(Qt.FramelessWindowHint)
        # Avoid black outer edge caused by transparent top-level window margins.
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        self.click_sequence = []
        self.path_status_labels = {}
        self.manual_path_keys = set()

        self.setStyleSheet("""
            QMainWindow { background: #F8FAFC; }
            QFrame#MainContainer { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; }
            QWidget { font-family: 'Arial'; }
            QFrame#TopBar { background: #FFF; border-bottom: 1px solid #E2E8F0; border-top-left-radius: 8px; border-top-right-radius: 8px; }

            QPushButton.top_nav_btn { padding: 12px 20px; border: none; background: transparent; color: #64748B; font-weight: 800; font-size: 16px; border-bottom: 3px solid transparent; margin-top: 5px; }
            QPushButton.top_nav_btn:checked { color: #a40008; border-bottom: 3px solid #a40008; }

            QFrame#RightPanel { background: #FFF; border-left: 1px solid #E2E8F0; border-bottom-right-radius: 8px;}

            QPushButton.primary_btn {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #a40008, stop:1 #a40008);
                color: #FFF; border: none; border-radius: 6px; padding: 12px 20px; font-weight: 800; font-size: 14px; letter-spacing: 1px;
            }
            QPushButton.primary_btn:hover { background: #A81D22; }
            QPushButton.primary_btn:pressed { background: #7A1519; }

            QPushButton.secondary_btn { background: #FFF; border: 1px solid #CBD5E1; color: #64748B; border-radius: 4px; padding: 8px 12px; font-weight: 700; font-size: 13px; }
            QPushButton.secondary_btn:hover { border: 1px solid #a40008; color: #a40008; }
            QPushButton.secondary_btn:disabled { background: #F1F5F9; color: #CBD5E1; border: 1px solid #E2E8F0; }

            QLineEdit { border: 1px solid #CBD5E1; border-radius: 4px; padding: 6px; font-size: 13px; background: #FFF; color: #334155; }
            QLineEdit:focus { border: 1px solid #a40008; }

            QProgressBar { border: 1px solid #E2E8F0; border-radius: 4px; text-align: center; background: #F8FAFC; color: #0F172A; font-weight: bold; }
            QProgressBar::chunk { background-color: #a40008; border-radius: 3px; }

            QGroupBox { font-weight: bold; color: #475569; border: 1px solid #E2E8F0; border-radius: 6px; margin-top: 15px; padding-top: 15px; }
        """)

        cv = QWidget(); self.setCentralWidget(cv); bl = QVBoxLayout(cv); bl.setContentsMargins(0, 0, 0, 0)
        self.mc = QFrame(); self.mc.setObjectName("MainContainer"); bl.addWidget(self.mc)
        mv = QVBoxLayout(self.mc); mv.setContentsMargins(0,0,0,0); mv.setSpacing(0)

        self.tb = QFrame(); self.tb.setFixedHeight(65); mv.addWidget(self.tb)
        tl = QHBoxLayout(self.tb); tl.setContentsMargins(20,0,0,0)
        self.logo_icon = QLabel()
        pix = QPixmap("Picture/logo_red_2.png")
        if not pix.isNull(): self.logo_icon.setPixmap(pix.scaledToHeight(55, Qt.SmoothTransformation))
        else: self.logo_icon.setText("UNITED IMAGING"); self.logo_icon.setStyleSheet("color:#004A60; font:bold 18px Arial;")
        tl.addWidget(self.logo_icon, 0, Qt.AlignBottom); tl.addSpacing(20)

        self.ng = QButtonGroup(self)
        for i, n in enumerate(["1. B0 Processing", "2. SH Only", "3. Unit Field Calculation", "4. AS Only", "5. JS"]):
            b = QPushButton(n); b.setCheckable(True); b.setProperty("class", "top_nav_btn")
            if i == 0: b.setChecked(True)
            b.clicked.connect(lambda _, x=i: (self.cs.setCurrentIndex(x), self.ps.setCurrentIndex(x)))
            self.ng.addButton(b); tl.addWidget(b, 0, Qt.AlignCenter)
        tl.addStretch()

        ctrl_btns = [
            ("Picture/lessen.png", self.showMinimized),
            ("Picture/zoom.png", self.toggle_max),
            ("Picture/close.png", self.close)
        ]

        for icon_path, func in ctrl_btns:
            b = QPushButton()
            b.setFixedSize(40, 30)
            b.setStyleSheet("QPushButton { border: none; background: transparent; } QPushButton:hover { background: #F1F5F9; border-radius: 4px; }")
            b.setIcon(QIcon(icon_path))
            b.setIconSize(QSize(18, 18))
            b.clicked.connect(func)
            tl.addWidget(b, 0, Qt.AlignTop)

        ws = QWidget(); mv.addWidget(ws, 1); wl = QHBoxLayout(ws); wl.setContentsMargins(20,20,0,20); wl.setSpacing(20)
        self.cc = QFrame(); self.cc.setStyleSheet("background:#FFF; border:1px solid #E2E8F0; border-radius:8px;")
        cl = QVBoxLayout(self.cc); cl.setContentsMargins(5,5,5,5); self.cs = QStackedWidget(); cl.addWidget(self.cs)

        scroll_style = """
            QScrollArea { border: none; background: transparent; }
            QScrollBar:vertical { width: 8px; background: transparent; margin: 0px 0px 0px 0px; }
            QScrollBar::handle:vertical { background: #CBD5E1; min-height: 20px; border-radius: 4px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
        """

        self.sh_scroll = QScrollArea(); self.sh_scroll.setWidgetResizable(True)
        self.sh_scroll.setStyleSheet(scroll_style)
        self.sh_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.sh_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self.sh_container = QWidget(); self.sh_container.setStyleSheet("background: transparent;")
        self.sh_layout = QVBoxLayout(self.sh_container); self.sh_layout.setAlignment(Qt.AlignTop)
        self.sh_layout.setContentsMargins(0, 0, 30, 0)
        self.sh_layout.setSpacing(10)
        self.sh_placeholder = QLabel("[ Enter the original SH settings in the panel below; results will appear here ]")
        self.sh_placeholder.setAlignment(Qt.AlignCenter)
        self.sh_placeholder.setStyleSheet("color:#94A3B8; font:bold 15px Arial; padding:40px;")
        self.sh_layout.addWidget(self.sh_placeholder)
        self.sh_param_panel = SHParameterPanel("SH ONLY PARAMETERS")
        self.sh_layout.addWidget(self.sh_param_panel)
        self.sh_info_edit = QTextEdit()
        self.sh_info_edit.setReadOnly(True)
        self.sh_info_edit.setMinimumHeight(120)
        self.sh_info_edit.setStyleSheet("background:#F8FAFC; border:1px solid #CBD5E1; border-radius:4px; padding:6px; color:#0F172A; font:13px Consolas;")
        self.sh_info_edit.setText("[ Ready to run SH Only ]")
        self.sh_info_edit.hide()
        self.sh_layout.addWidget(self.sh_info_edit)

        self.p2_scroll = QScrollArea(); self.p2_scroll.setWidgetResizable(True)
        self.p2_scroll.setStyleSheet(scroll_style)
        self.p2_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.p2_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self.p2_container = QWidget(); self.p2_container.setStyleSheet("background: transparent;")
        self.p2_layout = QVBoxLayout(self.p2_container); self.p2_layout.setAlignment(Qt.AlignTop); self.p2_layout.setContentsMargins(0, 0, 10, 0); self.p2_layout.setSpacing(10)

        self.p3_scroll = QScrollArea(); self.p3_scroll.setWidgetResizable(True)
        self.p3_scroll.setStyleSheet(scroll_style)
        self.p3_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.p3_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self.p3_container = QWidget(); self.p3_container.setStyleSheet("background: transparent;")
        self.p3_layout = QVBoxLayout(self.p3_container); self.p3_layout.setAlignment(Qt.AlignTop)
        self.p3_layout.setContentsMargins(0, 0, 30, 0)
        self.p3_layout.setSpacing(10)
        self.as_result_label = QLabel("OPTIMIZED CURRENTS")
        self.as_result_label.setStyleSheet("font:bold 14px Arial; color:#64748B;")
        self.as_result_label.hide()
        self.p3_layout.addWidget(self.as_result_label)
        self.p3_curr_edit = QTextEdit()
        self.p3_curr_edit.setReadOnly(True)
        self.p3_curr_edit.setStyleSheet("background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 4px; padding: 5px; color: #0F172A; font: bold 13px Consolas;")
        self.p3_curr_edit.setText("[ Ready to optimize ]")
        self.p3_curr_edit.hide()
        self.p3_layout.addWidget(self.p3_curr_edit)

        self.mri_board = visual.MriBoard()
        self.inv_board = InverseLocBoard()

        self.p2_layout.addWidget(self.inv_board)
        self.inv_board.hide()
        self.p2_scroll.setWidget(self.p2_container)
        self.p3_scroll.setWidget(self.p3_container)

        self.joint_scroll = QScrollArea(); self.joint_scroll.setWidgetResizable(True)
        self.joint_scroll.setStyleSheet(scroll_style)
        self.joint_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.joint_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self.joint_container = QWidget(); self.joint_container.setStyleSheet("background: transparent;")
        self.joint_layout = QVBoxLayout(self.joint_container); self.joint_layout.setAlignment(Qt.AlignTop)
        self.joint_layout.setContentsMargins(0, 0, 30, 0)
        self.joint_layout.setSpacing(10)
        self.joint_placeholder = QLabel("[ Enter the original SH settings in the panel below; results will appear here ]")
        self.joint_placeholder.setAlignment(Qt.AlignCenter)
        self.joint_placeholder.setStyleSheet("color:#94A3B8; font:bold 15px Arial; padding:40px;")
        self.joint_layout.addWidget(self.joint_placeholder)
        self.joint_param_panel = SHParameterPanel("JOINT SH PARAMETERS")
        self.joint_layout.addWidget(self.joint_param_panel)
        self.joint_info_edit = QTextEdit()
        self.joint_info_edit.setReadOnly(True)
        self.joint_info_edit.setMinimumHeight(150)
        self.joint_info_edit.setStyleSheet("background:#F8FAFC; border:1px solid #CBD5E1; border-radius:4px; padding:6px; color:#0F172A; font:13px Consolas;")
        self.joint_info_edit.setText("[ Ready to run JS ]")
        self.joint_info_edit.hide()
        self.joint_layout.addWidget(self.joint_info_edit)
        self.joint_scroll.setWidget(self.joint_container)

        # JS panels.  Typing them in either panel immediately mirrors them in
        # the other panel, so either workflow can be run first.
        self._syncing_sh_baseline = False
        self.sh_param_panel.baseline_changed.connect(
            lambda name, value: self._sync_sh_baseline(self.sh_param_panel, name, value)
        )
        self.joint_param_panel.baseline_changed.connect(
            lambda name, value: self._sync_sh_baseline(self.joint_param_panel, name, value)
        )

        self.cs.addWidget(self.mri_board)
        self.sh_scroll.setWidget(self.sh_container)
        self.cs.addWidget(self.sh_scroll)
        self.cs.addWidget(self.p2_scroll)
        self.cs.addWidget(self.p3_scroll)
        self.cs.addWidget(self.joint_scroll)

        wl.addWidget(self.cc, 1)

        self.rp = QFrame(); self.rp.setObjectName("RightPanel"); self.rp.setFixedWidth(340)
        self.rl = QVBoxLayout(self.rp); self.rl.setContentsMargins(20, 20, 20, 25)

        self.top_s = QWidget(); self.top_s.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding); self.top_s.hide()
        self.rl.addWidget(self.top_s)

        header = QHBoxLayout(); self.panel_t = QLabel("Control Panel"); self.panel_t.setStyleSheet("font:bold 18px Arial;")
        self.toggle_btn = QPushButton(); self.toggle_btn.setFixedSize(40,40); self.toggle_btn.setIcon(QIcon("Picture/Right_red.png")); self.toggle_btn.setIconSize(QSize(35,35))
        self.toggle_btn.setStyleSheet("QPushButton{border:none; background:transparent;} QPushButton:hover{background:rgba(226,232,240,0.5); border-radius:6px;}")
        self.toggle_btn.clicked.connect(self.toggle_right_panel)
        header.addWidget(self.toggle_btn); header.addSpacing(5); header.addWidget(self.panel_t); header.addStretch()
        self.rl.addLayout(header)

        self.line = QFrame(); self.line.setFrameShape(QFrame.HLine); self.line.setStyleSheet("border-top:1px solid #E2E8F0; margin:10px 0;"); self.rl.addWidget(self.line)
        self.ps = QStackedWidget(); self.rl.addWidget(self.ps)

        # P1: DATA PROCESSING

        p1_w = QWidget(); p1_l = QVBoxLayout(p1_w); p1_l.setContentsMargins(0,0,0,0); p1_l.setSpacing(12); p1_l.setAlignment(Qt.AlignTop)

        p1_l.addWidget(QLabel("PROJECT ROOT", styleSheet="font:bold 16px Arial; color:#64748B;"))
        self.in_root, _, _ = self.create_smart_input(p1_l, "Folder A (Root)...", self.browse_root_folder, key="root")
        p1_l.addSpacing(5)

        p1_l.addWidget(QLabel("DATA IMPORT", styleSheet="font:bold 16px Arial; color:#64748B;"))
        self.in_d, _, _ = self.create_smart_input(p1_l, "DICOM Folder (Auto/Manual)...", lambda: self.browse_generic(self.in_d, "d"), key="d")
        self.in_n, _, _ = self.create_smart_input(p1_l, "NIfTI Output (Auto/Manual)...", lambda: self.browse_generic(self.in_n, "n"), key="n")

        self.in_n.textChanged.connect(self.run_global_autodetect)

        self.btn_b0 = QPushButton("COMPUTE B0 FIELDS"); self.btn_b0.setProperty("class", "primary_btn")
        self.btn_b0.clicked.connect(self.run_b0_task); p1_l.addWidget(self.btn_b0)
        p1_l.addSpacing(10)
        p1_l.addWidget(QLabel("DATA PROCESSING", styleSheet="font:bold 16px Arial; color:#64748B;"))

        # Populate the sequence selectors from available NIfTI output folders.
        seq_grid = QGridLayout()
        seq_grid.setContentsMargins(0, 0, 0, 0)
        seq_grid.setHorizontalSpacing(6)
        seq_grid.setVerticalSpacing(6)

        combo_style = "padding: 4px; border: 1px solid #CBD5E1; border-radius: 4px; background: #FFF; color:#334155;"
        self.cb_dp_a = QComboBox()
        self.cb_dp_b = QComboBox()
        self.cb_dp_a.setStyleSheet(combo_style)
        self.cb_dp_b.setStyleSheet(combo_style)
        self.cb_dp_a.currentTextChanged.connect(lambda _: self.update_data_processing_selection())
        self.cb_dp_b.currentTextChanged.connect(lambda _: self.update_data_processing_selection())

        self.cb_subject_type = QComboBox()
        self.cb_subject_type.setStyleSheet(combo_style)
        self.cb_subject_type.addItems(["human", "phantom"])
        self.cb_subject_type.setCurrentText("human")
        self.cb_subject_type.currentTextChanged.connect(lambda _: self.update_data_processing_selection())

        self.btn_refresh_dp_seq = QPushButton("REFRESH")
        self.btn_refresh_dp_seq.setProperty("class", "secondary_btn")
        self.btn_refresh_dp_seq.clicked.connect(self.refresh_data_processing_sequences)

        seq_grid.addWidget(QLabel("A:", styleSheet="color:#64748B; font-weight:bold;"), 0, 0)
        seq_grid.addWidget(self.cb_dp_a, 0, 1)
        seq_grid.addWidget(self.btn_refresh_dp_seq, 0, 2)
        seq_grid.addWidget(QLabel("B:", styleSheet="color:#64748B; font-weight:bold;"), 1, 0)
        seq_grid.addWidget(self.cb_dp_b, 1, 1)
        seq_grid.addWidget(QLabel("Type:", styleSheet="color:#64748B; font-weight:bold;"), 2, 0)
        seq_grid.addWidget(self.cb_subject_type, 2, 1)
        p1_l.addLayout(seq_grid)

        self.formula_lbl = QLabel("Formula: [ ? ] - [ ? ]")
        self.formula_lbl.setStyleSheet("color:#64748B; font:italic 12px Arial; margin-top: 5px;")
        p1_l.addWidget(self.formula_lbl)

        f_layout = QGridLayout()
        f_layout.setContentsMargins(0,0,0,0)
        self.in_f1 = QLineEdit(); self.in_f1.setPlaceholderText("File A (Auto-filled or Select...)")
        self.in_f2 = QLineEdit(); self.in_f2.setPlaceholderText("File B (Auto-filled or Select...)")
        f_layout.addWidget(QLabel("A:", styleSheet="color:#64748B; font-weight:bold;"), 0, 0)
        f_layout.addWidget(self.in_f1, 0, 1)
        btn1 = QPushButton("..."); btn1.setFixedWidth(30); btn1.setProperty("class", "secondary_btn")
        btn1.clicked.connect(lambda: self._select_file_into(
            self.in_f1,
            "Select A",
            "NIfTI files (*.nii *.nii.gz *.NII *.NII.GZ);;All files (*)",
        ))
        f_layout.addWidget(btn1, 0, 2)

        f_layout.addWidget(QLabel("B:", styleSheet="color:#64748B; font-weight:bold;"), 1, 0)
        f_layout.addWidget(self.in_f2, 1, 1)
        btn2 = QPushButton("..."); btn2.setFixedWidth(30); btn2.setProperty("class", "secondary_btn")
        btn2.clicked.connect(lambda: self._select_file_into(
            self.in_f2,
            "Select B",
            "NIfTI files (*.nii *.nii.gz *.NII *.NII.GZ);;All files (*)",
        ))
        f_layout.addWidget(btn2, 1, 2)
        p1_l.addLayout(f_layout)

        self.z_info_lbl = QLabel("Z-Range: (Layers: --)")
        self.z_info_lbl.setStyleSheet("font-size:13px; font-weight:bold; color:#475569; margin-top:5px;")
        p1_l.addWidget(self.z_info_lbl)

        z_box = QHBoxLayout()
        self.z_min = QLineEdit(); self.z_max = QLineEdit()
        self.z_min.setPlaceholderText("Min"); self.z_max.setPlaceholderText("Max")
        z_box.addWidget(self.z_min); z_box.addWidget(QLabel("-")); z_box.addWidget(self.z_max); z_box.addStretch()
        p1_l.addLayout(z_box)

        p1_l.addSpacing(10)
        self.btn_execute = QPushButton("EXECUTE PROCESSING"); self.btn_execute.setProperty("class", "primary_btn")
        self.btn_execute.clicked.connect(self.run_pattern_task); p1_l.addWidget(self.btn_execute)
        p1_l.addStretch(1)

        # P2: SH ONLY

        sh_w = QWidget(); sh_l = QVBoxLayout(sh_w); sh_l.setContentsMargins(0,0,0,0); sh_l.setSpacing(12); sh_l.setAlignment(Qt.AlignTop)
        sh_l.addWidget(QLabel("SH ONLY DATA BINDING", styleSheet="font:bold 16px Arial; color:#64748B;"))
        self.in_sh_target, _, _ = self.create_smart_input(
            sh_l,
            "Target Field (.nii)...",
            lambda: self.browse_generic(self.in_sh_target, "sh_target"),
            key="sh_target",
        )
        self.in_sh_mask, _, _ = self.create_smart_input(
            sh_l,
            "Brain / Analysis Mask (.nii)...",
            lambda: self.browse_generic(self.in_sh_mask, "sh_mask"),
            key="sh_mask",
        )
        self.in_sh_out, _, _ = self.create_smart_input(
            sh_l,
            "SH Output Folder...",
            lambda: self.browse_generic(self.in_sh_out, "sh_out"),
            key="sh_out",
        )
        sh_l.addWidget(QLabel(
            "SH hardware constraint: -2000 <= baseline + delta <= 2000.",
            styleSheet="font:11px Arial; color:#64748B;"
        ))

        self.btn_sh_run = QPushButton("RUN SH ONLY")
        self.btn_sh_run.setProperty("class", "primary_btn")
        self.btn_sh_run.clicked.connect(self.run_sh_only_task)
        sh_l.addWidget(self.btn_sh_run)

        self.btn_sh_vis = QPushButton("VISUALIZE SH RESULT")
        self.btn_sh_vis.setProperty("class", "secondary_btn")
        self.btn_sh_vis.setEnabled(False)
        self.btn_sh_vis.clicked.connect(self.run_sh_visualization_task)
        sh_l.addWidget(self.btn_sh_vis)

        sh_l.addStretch(1)

        # P2: INVERSE LOC

        p2_w = QWidget(); p2_l = QVBoxLayout(p2_w); p2_l.setContentsMargins(0,0,0,0); p2_l.setSpacing(12); p2_l.setAlignment(Qt.AlignTop)

        p2_l.addWidget(QLabel("COIL TRACE EXCEL", styleSheet="font:bold 16px Arial; color:#64748B;"))
        self.in_coil_dir, _, _ = self.create_smart_input(p2_l, "Coil_Trace Folder (Auto/Manual)...", lambda: self.browse_generic(self.in_coil_dir, "coil"), key="coil")
        self.in_coil_dir.textChanged.connect(self.run_global_autodetect)

        h_cb = QHBoxLayout()
        self.cb_a = QComboBox(); self.cb_a.setStyleSheet("padding: 3px; border: 1px solid #CBD5E1; border-radius: 4px; background: #FFF;")
        self.cb_b = QComboBox(); self.cb_b.setStyleSheet("padding: 3px; border: 1px solid #CBD5E1; border-radius: 4px; background: #FFF;")
        h_cb.addWidget(QLabel("Coil A:", styleSheet="font-weight:bold; color:#475569;")); h_cb.addWidget(self.cb_a)
        h_cb.addWidget(QLabel("Coil B:", styleSheet="font-weight:bold; color:#475569;")); h_cb.addWidget(self.cb_b)
        p2_l.addLayout(h_cb)

        p2_l.addSpacing(10)

        header_p2 = QHBoxLayout()
        header_p2.addWidget(QLabel("DATA BINDING", styleSheet="font:bold 16px Arial; color:#64748B;"))
        p2_l.addLayout(header_p2)

        self.p2_paths = {}
        self.p2_target_labels = {}
        for key in ['A', 'B']:
            lbl = QLabel(f"Target {key}: --")
            lbl.setStyleSheet("color:#64748B; font-weight:bold; font-size:13px;")
            p2_l.addWidget(lbl)
            self.p2_target_labels[key] = lbl

            n_in, _, _ = self.create_smart_input(p2_l, f"NIfTI Path {key}...", lambda k=key: self.browse_p2_file(k, 'n'), key=f"p2_{key}_n")
            m_in, _, _ = self.create_smart_input(p2_l, f"Mask Path {key}...", lambda k=key: self.browse_p2_file(k, 'm'), key=f"p2_{key}_m")
            self.p2_paths[key] = {'n': n_in, 'm': m_in}

        self.cb_a.currentTextChanged.connect(self.update_p2_data_binding_from_selected_coils)
        self.cb_b.currentTextChanged.connect(self.update_p2_data_binding_from_selected_coils)

        p2_l.addSpacing(5)
        self.btn_inv = QPushButton("RUN INVERSE LOC"); self.btn_inv.setProperty("class", "primary_btn")
        self.btn_inv.clicked.connect(self.run_inverse_loc)
        p2_l.addWidget(self.btn_inv)
        self.inv_summary = QLabel("DE + multistart LM")
        self.inv_summary.setStyleSheet("color:#475569; font: 12px Arial;")
        p2_l.addWidget(self.inv_summary)

        p2_l.addSpacing(15)
        self.line_p2 = QFrame(); self.line_p2.setFrameShape(QFrame.HLine); self.line_p2.setStyleSheet("border-top:1px dashed #CBD5E1;"); p2_l.addWidget(self.line_p2)
        p2_l.addSpacing(5)

        p2_l.addWidget(QLabel("UNIT FIELD GENERATION", styleSheet="font:bold 16px Arial; color:#64748B;"))
        self.in_txt_pose, _, _ = self.create_smart_input(p2_l, "InverseLoc_Parameters.txt...", lambda: self.browse_generic(self.in_txt_pose, "pose_txt"), key="pose_txt")
        self.in_ref_mask, _, _ = self.create_smart_input(p2_l, "Ref Mask (Generation)...", lambda: self.browse_generic(self.in_ref_mask, "ref_mask"), key="ref_mask")

        p2_l.addSpacing(5)
        self.btn_calc = QPushButton("CALCULATE UNIT FIELDS"); self.btn_calc.setProperty("class", "primary_btn")
        self.btn_calc.clicked.connect(self.run_calc_fields)
        p2_l.addWidget(self.btn_calc)
        p2_l.addStretch(1)

        p3_w = QWidget(); p3_l = QVBoxLayout(p3_w); p3_l.setContentsMargins(0,0,0,0); p3_l.setSpacing(12); p3_l.setAlignment(Qt.AlignTop)

        h_p3 = QHBoxLayout()
        h_p3.addWidget(QLabel("DATA BINDING | AS GLOBAL PROTECTION", styleSheet="font:bold 16px Arial; color:#64748B;"))
        p3_l.addLayout(h_p3)

        self.in_p3_target, _, _ = self.create_smart_input(p3_l, "Target Field...", lambda: self.browse_generic(self.in_p3_target, "p3_t"), key="p3_t")
        self.in_p3_unit, _, _ = self.create_smart_input(p3_l, "Unit Fields Folder...", lambda: self.browse_generic(self.in_p3_unit, "p3_u"), key="p3_u")

        p3_l.addSpacing(10)

        self.p3_progress = QProgressBar()
        self.p3_progress.setFixedHeight(8)
        self.p3_progress.setTextVisible(False)
        self.p3_progress.hide()
        p3_l.addWidget(self.p3_progress)

        self.btn_opt = QPushButton("1. RUN AS OPTIMIZATION")
        self.btn_opt.setProperty("class", "primary_btn")
        self.btn_opt.clicked.connect(self.run_optimization_task)
        p3_l.addWidget(self.btn_opt)

        p3_l.addSpacing(5)

        vis_group = QGroupBox("Visualization Inputs"); vis_group.setStyleSheet("QGroupBox { font-weight: bold; color: #475569; border: 1px solid #E2E8F0; border-radius: 6px; margin-top: 6px; padding-top: 10px; }")
        vis_layout = QVBoxLayout(vis_group); vis_layout.setSpacing(5); vis_layout.setContentsMargins(5, 10, 5, 5)

        self.in_res_nii, _, _ = self.create_smart_input(
            vis_layout,
            "Optimized Field (.nii)...",
            lambda: self.browse_generic(self.in_res_nii, "vis_nii"),
            key="vis_nii",
        )
        self.in_res_mask, _, _ = self.create_smart_input(
            vis_layout,
            "ROI Mask (.nii)...",
            lambda: self.browse_generic(self.in_res_mask, "vis_mask"),
            key="vis_mask",
        )
        self.in_res_tms_mask, _, _ = self.create_smart_input(
            vis_layout,
            "TMS Full-Brain Mask (.nii)...",
            lambda: self.browse_generic(self.in_res_tms_mask, "vis_tms_mask"),
            key="vis_tms_mask",
        )
        self.in_res_ref_mask, _, _ = self.create_smart_input(
            vis_layout,
            "Reference Full-Brain Mask (.nii)...",
            lambda: self.browse_generic(self.in_res_ref_mask, "vis_ref_mask"),
            key="vis_ref_mask",
        )
        self.in_res_mag, _, _ = self.create_smart_input(
            vis_layout,
            "Anatomy/Mag (.nii)...",
            lambda: self.browse_generic(self.in_res_mag, "vis_mag"),
            key="vis_mag",
        )
        self.in_res_txt, _, _ = self.create_smart_input(
            vis_layout,
            "Currents (.txt)...",
            lambda: self.browse_generic(self.in_res_txt, "vis_txt"),
            key="vis_txt",
        )

        for inp in [
            self.in_res_nii,
            self.in_res_mask,
            self.in_res_tms_mask,
            self.in_res_ref_mask,
            self.in_res_mag,
            self.in_res_txt,
        ]:
            inp.textChanged.connect(self.check_vis_status)

        p3_l.addWidget(vis_group)

        self.btn_vis = QPushButton("2. VISUALIZE RESULTS")
        self.btn_vis.setProperty("class", "primary_btn")
        self.btn_vis.setEnabled(False)
        self.btn_vis.clicked.connect(self.run_visualization_task)
        p3_l.addWidget(self.btn_vis)
        p3_l.addStretch(1)

        # P5: JOINT AS + SH

        joint_w = QWidget(); joint_l = QVBoxLayout(joint_w); joint_l.setContentsMargins(0,0,0,0); joint_l.setSpacing(12); joint_l.setAlignment(Qt.AlignTop)
        joint_l.addWidget(QLabel("JOINT DATA BINDING", styleSheet="font:bold 16px Arial; color:#64748B;"))
        self.in_joint_target, _, _ = self.create_smart_input(joint_l, "Target Field (.nii)...", lambda: self.browse_generic(self.in_joint_target, "joint_target"), key="joint_target")
        self.in_joint_unit, _, _ = self.create_smart_input(joint_l, "Unit Fields Folder...", lambda: self.browse_generic(self.in_joint_unit, "joint_unit"), key="joint_unit")
        self.in_joint_roi, _, _ = self.create_smart_input(joint_l, "Shared ROI Mask (auto-generated)...", lambda: self.browse_generic(self.in_joint_roi, "joint_roi"), key="joint_roi")
        self.in_joint_tms_mask, _, _ = self.create_smart_input(joint_l, "TMS Full-Brain Mask (.nii)...", lambda: self.browse_generic(self.in_joint_tms_mask, "joint_tms_mask"), key="joint_tms_mask")
        self.in_joint_ref_mask, _, _ = self.create_smart_input(joint_l, "Reference Full-Brain Mask (.nii)...", lambda: self.browse_generic(self.in_joint_ref_mask, "joint_ref_mask"), key="joint_ref_mask")
        self.in_joint_ref_ppm, _, _ = self.create_smart_input(joint_l, "Reference ppm Field (.nii)...", lambda: self.browse_generic(self.in_joint_ref_ppm, "joint_ref_ppm"), key="joint_ref_ppm")
        self.in_joint_out, _, _ = self.create_smart_input(joint_l, "JS Output Folder...", lambda: self.browse_generic(self.in_joint_out, "joint_out"), key="joint_out")
        joint_l.addWidget(QLabel(
            "JS uses the same original SH settings; applied SH values are bounded to +/-2000.",
            styleSheet="font:11px Arial; color:#64748B;"
        ))

        self.joint_progress = QProgressBar()
        self.joint_progress.setFixedHeight(8)
        self.joint_progress.setTextVisible(False)
        self.joint_progress.hide()
        joint_l.addWidget(self.joint_progress)

        self.btn_joint_run = QPushButton("RUN JS")
        self.btn_joint_run.setProperty("class", "primary_btn")
        self.btn_joint_run.clicked.connect(self.run_joint_task)
        joint_l.addWidget(self.btn_joint_run)

        self.btn_joint_vis = QPushButton("VISUALIZE JOINT RESULT")
        self.btn_joint_vis.setProperty("class", "secondary_btn")
        self.btn_joint_vis.setEnabled(False)
        self.btn_joint_vis.clicked.connect(self.run_joint_visualization_task)
        joint_l.addWidget(self.btn_joint_vis)

        joint_l.addStretch(1)

        self.ps.addWidget(p1_w)
        self.ps.addWidget(sh_w)
        self.ps.addWidget(p2_w)
        self.ps.addWidget(p3_w)
        self.ps.addWidget(joint_w)

        self.bot_s = QWidget(); self.bot_s.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding); self.bot_s.hide()
        self.rl.addWidget(self.bot_s)
        wl.addWidget(self.rp)

    def get_project_root_dir(self):
        """
        Return the selected project root.

        Priority:
            1. Project Root selected by the user;
            2. Parent folder of NIfTI Output;
            3. Parent folder of DICOM Folder;
            4. Current working directory.
        """
        if hasattr(self, "in_root"):
            root = self.in_root.text().strip()
            if root:
                return os.path.abspath(root)

        if hasattr(self, "in_n"):
            nifti_dir = self.in_n.text().strip()
            if nifti_dir:
                nifti_dir = os.path.abspath(nifti_dir)
                return nifti_dir if os.path.isfile(nifti_dir) else os.path.dirname(nifti_dir)

        if hasattr(self, "in_d"):
            dicom_dir = self.in_d.text().strip()
            if dicom_dir:
                dicom_dir = os.path.abspath(dicom_dir)
                return dicom_dir if os.path.isfile(dicom_dir) else os.path.dirname(dicom_dir)

        return os.path.abspath(os.getcwd())

    def get_result_picture_dir(self):
        """Create and return the image-only directory <Folder A>/Picture.

        Only PNG/PDF visualization files are written here. Reports, CSV/JSON,
        masks and temporary NIfTI files remain in the analysis-data directory.
        """
        picture_dir = os.path.join(
            self.get_project_root_dir(),
            "Picture",
        )
        os.makedirs(picture_dir, exist_ok=True)
        return picture_dir

    def _sync_sh_baseline(self, source_panel, name, value):
        """Mirror baseline SH edits between the SH-only and JS panels."""
        if self._syncing_sh_baseline:
            return
        target_panel = (
            self.joint_param_panel
            if source_panel is self.sh_param_panel
            else self.sh_param_panel
        )
        self._syncing_sh_baseline = True
        try:
            target_panel.set_origin(name, value)
        finally:
            self._syncing_sh_baseline = False

    def _get_original_sh_parameters(self):
        """Read the shared original scanner SH settings from either panel."""
        try:
            return self.sh_param_panel.origin_values()
        except ValueError as sh_error:
            try:
                return self.joint_param_panel.origin_values()
            except ValueError:
                raise sh_error

    def run_global_autodetect(self):
        if hasattr(self, "cb_dp_a") and hasattr(self, "cb_dp_b"):
            self.refresh_data_processing_sequences()
        self.auto_detect_paths()
        self.auto_detect_p3()
        self.auto_detect_sh_only()
        self.auto_detect_joint()

    def create_smart_input(self, layout, placeholder, browse_cb, key):
        h = QHBoxLayout()
        inp = QLineEdit()
        inp.setPlaceholderText(placeholder)
        # ``textEdited`` is emitted only for real user edits, not for AUTO
        # ``setText`` calls.  This prevents later auto-detection from
        # overwriting a path typed manually.
        inp.textEdited.connect(
            lambda _value, path_key=key: self._mark_path_as_manual(path_key)
        )

        status_lbl = QLabel("NONE")
        status_lbl.setFixedSize(55, 24)
        status_lbl.setAlignment(Qt.AlignCenter)
        status_lbl.setStyleSheet("background: #E2E8F0; color: #94A3B8; border-radius: 3px; font-weight: bold; font-size: 10px;")
        self.path_status_labels[key] = status_lbl

        btn = QPushButton("...")
        btn.setFixedWidth(30)
        btn.setProperty("class", "secondary_btn")
        btn.clicked.connect(browse_cb)

        h.addWidget(inp)
        h.addWidget(btn)
        h.addWidget(status_lbl)
        layout.addLayout(h)
        return inp, btn, status_lbl

    def update_status_label(self, key, state):
        if key not in self.path_status_labels: return
        lbl = self.path_status_labels[key]
        if state == "AUTO":
            lbl.setText("AUTO")
            lbl.setStyleSheet("background: #DCFCE7; color: #166534; border: 1px solid #22C55E; border-radius: 3px; font-weight: bold; font-size: 10px;")
        elif state == "MANUAL":
            lbl.setText("MANUAL")
            lbl.setStyleSheet("background: #DBEAFE; color: #1E40AF; border: 1px solid #3B82F6; border-radius: 3px; font-weight: bold; font-size: 10px;")
        else:
            lbl.setText("NONE")
            lbl.setStyleSheet("background: #E2E8F0; color: #94A3B8; border-radius: 3px; font-weight: bold; font-size: 10px;")

    def _mark_path_as_manual(self, key):
        """Record a user-edited path and update its badge."""
        self.mark_manual_path(key)
        self.update_status_label(key, "MANUAL")

    def _dialog_start_dir(self, input_field=None):
        """Return a useful initial directory for a file/folder dialog."""
        current = ""
        if input_field is not None:
            try:
                current = input_field.text().strip()
            except Exception:
                current = ""

        if current:
            current = os.path.abspath(os.path.expanduser(current))
            if os.path.isdir(current):
                return current
            parent = os.path.dirname(current)
            if parent and os.path.isdir(parent):
                return parent

        root = self.get_project_root_dir()
        return root if os.path.isdir(root) else os.getcwd()

    def _select_file_into(self, input_field, title, file_filter, key=None):
        """Open a permissive file dialog and store the selected path."""
        path = QFileDialog.getOpenFileName(
            self,
            title,
            self._dialog_start_dir(input_field),
            file_filter,
        )[0]
        if not path:
            return ""

        path = os.path.abspath(path)
        input_field.setText(path)
        if key:
            self._mark_path_as_manual(key)
        return path

    def mark_manual_path(self, key):
        if not hasattr(self, "manual_path_keys"):
            self.manual_path_keys = set()
        self.manual_path_keys.add(key)

    def is_manual_path(self, key):
        return hasattr(self, "manual_path_keys") and key in self.manual_path_keys

    def set_auto_path(self, input_field, key, path, force=False):
        if not path or not os.path.exists(path):
            return False
        if self.is_manual_path(key) and not force:
            return False
        input_field.setText(os.path.abspath(path))
        self.update_status_label(key, "AUTO")
        return True

    def set_auto_text_path(self, input_field, key, path, force=False):
        if not path:
            return False
        if self.is_manual_path(key) and not force:
            return False
        input_field.setText(os.path.abspath(path))
        self.update_status_label(key, "AUTO")
        return True

    def browse_root_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Select Project Root Folder (Folder A)")
        if d:
            self.in_root.setText(d)
            self.mark_manual_path("root")
            self.update_status_label("root", "MANUAL")
            self.auto_scan_root(d)

    def browse_generic(self, input_field, key):
        """Browse for a file or folder according to the input's real type.

        Important fixes:
            * ``pose_txt`` opens a TXT file instead of a folder;
            * ``ref_mask`` opens a NIfTI file instead of a folder;
            * every file dialog also includes ``All files (*)`` so files with
              non-standard capitalization/naming can still be selected;
            * a manual selection is protected from later AUTO detection.
        """
        folder_keys = {
            "d", "n", "coil", "p3_u", "sh_out", "joint_unit", "joint_out",
        }
        nifti_keys = {
            "ref_mask",
            "p3_t",
            "vis_nii",
            "vis_mask",
            "vis_tms_mask",
            "vis_ref_mask",
            "vis_mag",
            "sh_target",
            "sh_mask",
            "joint_target",
            "joint_roi",
            "joint_tms_mask",
            "joint_ref_mask",
            "joint_ref_ppm",
        }
        text_keys = {"vis_txt", "pose_txt"}

        if key in folder_keys:
            selected = QFileDialog.getExistingDirectory(
                self,
                "Select Folder",
                self._dialog_start_dir(input_field),
                QFileDialog.ShowDirsOnly,
            )
            if selected:
                selected = os.path.abspath(selected)
                input_field.setText(selected)
                self._mark_path_as_manual(key)
                if key == "coil":
                    self.load_coil_combos(selected)
        else:
            if key in nifti_keys:
                file_filter = (
                    "NIfTI files (*.nii *.nii.gz *.NII *.NII.GZ);;"
                    "All files (*)"
                )
            elif key in text_keys:
                file_filter = "Text files (*.txt *.TXT);;All files (*)"
            else:
                # Unknown inputs default to file selection rather than silently
                # forcing a folder dialog.
                file_filter = "All files (*)"

            self._select_file_into(
                input_field,
                "Select File",
                file_filter,
                key=key,
            )

        # Fill only other empty/AUTO fields.  MANUAL fields are protected by
        # ``manual_path_keys``.
        self.run_global_autodetect()

    def browse_p2_file(self, key_coil, type_str):
        status_key = f"p2_{key_coil}_{type_str}"
        self._select_file_into(
            self.p2_paths[key_coil][type_str],
            f"Select {type_str.upper()} NIfTI",
            "NIfTI files (*.nii *.nii.gz *.NII *.NII.GZ);;All files (*)",
            key=status_key,
        )

    def auto_scan_root(self, root_dir):
        b0_dir = os.path.join(root_dir, "B0")
        target_b0 = b0_dir if os.path.exists(b0_dir) else root_dir

        found_d, found_n = False, False
        if os.path.exists(target_b0):
            for name in os.listdir(target_b0):
                full_path = os.path.join(target_b0, name)
                if os.path.isdir(full_path):
                    lower_n = name.lower()
                    if "dicom" in lower_n and not found_d:
                        self.set_auto_path(self.in_d, "d", full_path)
                        found_d = True
                    elif "nifti" in lower_n and not found_n:
                        self.set_auto_path(self.in_n, "n", full_path)
                        found_n = True

        for name in os.listdir(root_dir):
            if "coil_trace" in name.lower() and os.path.isdir(os.path.join(root_dir, name)):
                 full_path = os.path.join(root_dir, name)
                 if self.set_auto_path(self.in_coil_dir, "coil", full_path):
                     self.load_coil_combos(full_path)
                 break

        self.run_global_autodetect()

    def load_coil_combos(self, d):
        self.cb_a.blockSignals(True)
        self.cb_b.blockSignals(True)

        self.cb_a.clear()
        self.cb_b.clear()

        excels = glob.glob(os.path.join(d, "ch[1-9].xlsx"))
        if not excels:
            excels = glob.glob(os.path.join(d, "Coil_*.xlsx"))
        self.trace_filenames = {}
        names = []
        for e in sorted(excels):
            fname = os.path.basename(e)
            name_no_ext = os.path.splitext(fname)[0]
            if name_no_ext.startswith("Coil_"):
                clean_name = name_no_ext[5:]
            else:
                clean_name = name_no_ext
            names.append(clean_name)
            self.trace_filenames[clean_name] = fname

        self.cb_a.addItems(names)
        self.cb_b.addItems(names)

        if "A" in names:
            self.cb_a.setCurrentText("A")
        elif len(names) >= 1:
            self.cb_a.setCurrentIndex(0)

        if "B" in names:
            self.cb_b.setCurrentText("B")
        elif len(names) >= 2:
            self.cb_b.setCurrentIndex(1)
        elif len(names) >= 1:
            self.cb_b.setCurrentIndex(0)

        self.cb_a.blockSignals(False)
        self.cb_b.blockSignals(False)

        self.update_p2_data_binding_from_selected_coils()

    def get_trace_excel_name(self, coil_name):
        coil_name = coil_name.strip()
        if not coil_name:
            return ""
        if coil_name in getattr(self, "trace_filenames", {}):
            return self.trace_filenames[coil_name]
        if coil_name.startswith("Coil_"):
            return f"{coil_name}.xlsx"
        return f"Coil_{coil_name}.xlsx"

    def normalize_trace_selection_name(self, coil_name):
        coil_name = coil_name.strip()
        if coil_name.startswith("Coil_"):
            return coil_name[5:]
        return coil_name

    def find_first_existing(self, candidates):
        for p in candidates:
            if p and os.path.exists(p):
                return os.path.abspath(p)
        return ""

    def find_p2_paths_for_coil(self, coil_name):
        n_dir = self.in_n.text().strip()
        d_dir = self.in_d.text().strip() if hasattr(self, "in_d") else ""
        root_dir = self.in_root.text().strip() if hasattr(self, "in_root") else ""
        coil_dir = self.in_coil_dir.text().strip() if hasattr(self, "in_coil_dir") else ""

        seq_name = self.normalize_trace_selection_name(coil_name)
        result = {"nii": "", "mask": ""}

        if not seq_name:
            return result

        search_bases = []

        # Search the project-level output locations for the selected sequence.
        if d_dir and os.path.exists(d_dir):
            search_bases.append(os.path.dirname(os.path.abspath(d_dir)))

        if n_dir and os.path.exists(n_dir):

            search_bases.append(os.path.dirname(os.path.abspath(n_dir)))

            search_bases.append(os.path.abspath(n_dir))

        if root_dir and os.path.exists(root_dir):
            search_bases.append(os.path.abspath(root_dir))

        if coil_dir and os.path.exists(coil_dir):

            search_bases.append(os.path.dirname(os.path.abspath(coil_dir)))

        clean_bases = []
        for b in search_bases:
            if b and os.path.exists(b) and b not in clean_bases:
                clean_bases.append(b)

        paths = self.find_sequence_maps(seq_name, clean_bases, n_dir)
        if not any(paths.values()) and seq_name in [f"ch{i}" for i in range(1, 10)]:
            # Original scanner sequence labels for ch1 through ch9.
            legacy = "B1CH0" if seq_name == "ch9" else f"B0CH{int(seq_name[2:]) - 1}"
            return self.find_sequence_maps(legacy, clean_bases, n_dir)
        return paths

    def find_sequence_maps(self, seq_name, clean_bases, n_dir):
        result = {}
        nii_candidates = []
        for base in clean_bases:
            nii_candidates.extend([
                os.path.join(base, f"{seq_name}_deltaB0_hertz.nii.gz"),
                os.path.join(base, f"{seq_name}_deltaB0_hertz.nii"),
                os.path.join(base, f"{seq_name}_deltaB0_hz.nii.gz"),
                os.path.join(base, f"{seq_name}_deltaB0_hz.nii"),
            ])

            nii_candidates.extend(glob.glob(os.path.join(base, f"{seq_name}*deltaB0*hertz*.nii*")))
            nii_candidates.extend(glob.glob(os.path.join(base, f"{seq_name}*deltaB0*hz*.nii*")))

        result["nii"] = self.find_first_existing(nii_candidates)

        mask_candidates = []
        if n_dir and os.path.exists(n_dir):
            mask_folder = os.path.join(n_dir, f"{seq_name}_nii")
            mask_candidates.extend([
                os.path.join(mask_folder, f"{seq_name}_nii_regis_common_mask.nii.gz"),
                os.path.join(mask_folder, f"{seq_name}_nii_regis_bet_mask.nii.gz"),
            ])
            mask_candidates.extend(
                sorted(glob.glob(os.path.join(mask_folder, "*regis_common_mask.nii*")))
            )
            mask_candidates.extend(
                sorted(glob.glob(os.path.join(mask_folder, "*regis_bet_mask.nii*")))
            )

        result["mask"] = self.find_first_existing(mask_candidates)
        return result

    def update_p2_data_binding_from_selected_coils(self):
        if not hasattr(self, "p2_paths"):
            return

        selections = {
            "A": self.cb_a.currentText().strip(),
            "B": self.cb_b.currentText().strip(),
        }

        for slot, coil_name in selections.items():
            seq_name = self.normalize_trace_selection_name(coil_name)

            if hasattr(self, "p2_target_labels") and slot in self.p2_target_labels:
                self.p2_target_labels[slot].setText(f"Target {slot}: {seq_name if seq_name else '--'}")

            paths = self.find_p2_paths_for_coil(seq_name)

            nii_key = f"p2_{slot}_n"
            mask_key = f"p2_{slot}_m"

            if not self.is_manual_path(nii_key):
                if paths["nii"]:
                    self.p2_paths[slot]["n"].setText(paths["nii"])
                    self.update_status_label(nii_key, "AUTO")
                else:
                    self.p2_paths[slot]["n"].clear()
                    self.update_status_label(nii_key, "NONE")

            if not self.is_manual_path(mask_key):
                if paths["mask"]:
                    self.p2_paths[slot]["m"].setText(paths["mask"])
                    self.update_status_label(mask_key, "AUTO")
                else:
                    self.p2_paths[slot]["m"].clear()
                    self.update_status_label(mask_key, "NONE")

    def collect_project_search_bases(self):
        bases = []

        def add_base(path):
            if not path:
                return
            path = os.path.abspath(path)
            if os.path.exists(path) and path not in bases:
                bases.append(path)

        for attr in ("in_root", "in_n", "in_d", "in_coil_dir"):
            if not hasattr(self, attr):
                continue
            value = getattr(self, attr).text().strip()
            if not value:
                continue
            if os.path.isfile(value):
                add_base(os.path.dirname(value))
            elif os.path.isdir(value):
                add_base(value)
                add_base(os.path.dirname(value))

        if hasattr(self, "in_n") and self.in_n.text().strip():
            n_dir = os.path.abspath(self.in_n.text().strip())
            add_base(os.path.join(n_dir, "TMS_nii"))
            add_base(os.path.join(n_dir, "reference_nii"))
            add_base(os.path.dirname(n_dir))
            add_base(os.path.dirname(os.path.dirname(n_dir)))

        add_base(os.getcwd())
        add_base(os.path.join(os.getcwd(), "DATA"))
        return bases

    def find_first_named_file(self, bases, names):
        for base in bases:
            for name in names:
                candidate = os.path.join(base, name)
                if os.path.isfile(candidate):
                    return os.path.abspath(candidate)
        return ""

    def find_reference_ppm_path(self):
        bases = self.collect_project_search_bases()
        ref_ppm = self.find_first_named_file(
            bases,
            [
                "reference_nii_regis_deltB0_ppm_common.nii.gz",
                "reference_nii_regis_deltB0_ppm.nii.gz",
                "reference_nii_regis_deltB0_ppm.nii",
                "reference_deltB0_ppm.nii.gz",
                "reference_deltaB0_ppm.nii.gz",
            ],
        )
        if not ref_ppm and hasattr(self, "in_n"):
            ref_ppm = self.get_ppm_path_for_sequence("reference", "human")
        return ref_ppm or ""

    def find_reference_mag_path(self):
        candidates = []
        for base in self.collect_project_search_bases():
            candidates.extend(glob.glob(os.path.join(base, "*regis_mag.nii*")))
            candidates.extend(glob.glob(os.path.join(base, "*reg_mag.nii*")))
            candidates.extend(glob.glob(os.path.join(base, "*e2.nii*")))
        return self.find_first_existing(candidates)

    def find_sh_coordinate_inputs(self, target_path):
        """Find the native TMS grid and its existing TMS-to-reference matrix."""
        from Codes.SH_Only import resolve_sh_coordinate_inputs

        return resolve_sh_coordinate_inputs(
            target_path,
            search_dirs=self.collect_project_search_bases(),
        )

    def auto_detect_sh_only(self):
        if not hasattr(self, "in_sh_target"):
            return
        bases = self.collect_project_search_bases()
        target = self.find_first_named_file(
            bases,
            [
                "TMS_deltaB0_hertz.nii.gz",
                "TMS_deltaB0_hertz.nii",
                "TMS_deltaB0_hz.nii.gz",
                "TMS_deltaB0_hz.nii",
            ],
        )
        mask_path = self.find_first_named_file(
            bases,
            [
                "TMS_nii_regis_common_mask.nii.gz",
                "TMS_nii_regis_bet_mask.nii.gz",
            ],
        )

        if target:
            self.set_auto_path(self.in_sh_target, "sh_target", target)
            out_dir = os.path.join(os.path.dirname(target), "SH_Only")
            self.set_auto_text_path(self.in_sh_out, "sh_out", out_dir)
        if mask_path:
            self.set_auto_path(self.in_sh_mask, "sh_mask", mask_path)

    def auto_detect_joint(self):
        if not hasattr(self, "in_joint_target"):
            return

        if hasattr(self, "in_p3_target"):
            self.set_auto_path(self.in_joint_target, "joint_target", self.in_p3_target.text().strip())
        if hasattr(self, "in_p3_unit"):
            self.set_auto_path(self.in_joint_unit, "joint_unit", self.in_p3_unit.text().strip())
        if hasattr(self, "in_res_nii") and self.in_res_nii.text().strip():
            as_dir = os.path.dirname(os.path.abspath(self.in_res_nii.text().strip()))
            self.set_auto_text_path(self.in_joint_out, "joint_out", os.path.join(as_dir, "Joint"))

        target_for_roi = self.in_joint_target.text().strip()
        if target_for_roi:
            shared_roi_path = os.path.join(
                os.path.dirname(os.path.abspath(target_for_roi)),
                "active_shim_roi_mask.nii.gz",
            )
            self.set_auto_text_path(self.in_joint_roi, "joint_roi", shared_roi_path)

        if hasattr(self, "in_res_tms_mask"):
            self.set_auto_path(self.in_joint_tms_mask, "joint_tms_mask", self.in_res_tms_mask.text().strip())
        if hasattr(self, "in_res_ref_mask"):
            self.set_auto_path(self.in_joint_ref_mask, "joint_ref_mask", self.in_res_ref_mask.text().strip())

        ref_ppm = self.find_reference_ppm_path()
        self.set_auto_path(self.in_joint_ref_ppm, "joint_ref_ppm", ref_ppm)

    def auto_detect_p3(self):
        n_dir = self.in_n.text().strip()
        coil_dir = self.in_coil_dir.text().strip()
        root_dir = self.in_root.text().strip() if hasattr(self, "in_root") else ""

        search_bases = []

        def add_base(p):
            if not p:
                return
            p = os.path.abspath(p)
            if os.path.exists(p) and p not in search_bases:
                search_bases.append(p)

        if n_dir and os.path.exists(n_dir):
            n_abs = os.path.abspath(n_dir)
            add_base(os.path.dirname(n_abs))
            add_base(os.path.dirname(os.path.dirname(n_abs)))
            add_base(n_abs)

        if coil_dir and os.path.exists(coil_dir):
            c_abs = os.path.abspath(coil_dir)
            add_base(os.path.dirname(c_abs))
            add_base(c_abs)

        if root_dir and os.path.exists(root_dir):
            r_abs = os.path.abspath(root_dir)
            add_base(r_abs)
            add_base(os.path.join(r_abs, "B0"))

        add_base(os.getcwd())
        add_base(os.path.join(os.getcwd(), "B0"))

        def find_unit_fields_dir_by_priority():
            priority_names = [
                "TMS_ash_profile_nii",
                "TMS_ash_profile",
                "Unit_Fields",
                "Unit_Field",
                "unit_fields",
                "unit_field",
                "CH",
            ]

            for folder_name in priority_names:
                for base in search_bases:
                    p = os.path.join(base, folder_name)
                    if os.path.isdir(p):
                        return os.path.abspath(p)
            return ""

        found_target = os.path.exists(self.in_p3_target.text().strip())
        found_unit = os.path.isdir(self.in_p3_unit.text().strip())

        if not found_unit:
            unit_dir = find_unit_fields_dir_by_priority()
            if unit_dir and self.set_auto_path(self.in_p3_unit, "p3_u", unit_dir):
                found_unit = True

        for base in search_bases:
            if not base or not os.path.exists(base):
                continue

            # Target Field

            if not found_target:
                tms_candidates = [
                    os.path.join(base, "TMS_deltaB0_hertz.nii.gz"),
                    os.path.join(base, "TMS_deltaB0_hertz.nii"),
                    os.path.join(base, "TMS_deltaB0_hz.nii.gz"),
                    os.path.join(base, "TMS_deltaB0_hz.nii"),
                ]
                for p in tms_candidates:
                    if self.set_auto_path(self.in_p3_target, "p3_t", p):
                        found_target = True
                        break

            # Visualization Inputs

            res_nii_candidates = [
                os.path.join(base, "TMS_coil_pattern_optimized.nii.gz"),
                os.path.join(base, "TMS_coil_pattern_optimized.nii"),
                os.path.join(base, "TMS_coil_pattern_simulated.nii.gz"),
                os.path.join(base, "TMS_coil_pattern_simulated.nii"),
                os.path.join(base, "active_shim_optimized_field.nii.gz"),
                os.path.join(base, "optimized_field.nii.gz"),
                os.path.join(base, "optimized_field.nii"),
            ]
            res_mask_candidates = [
                os.path.join(base, "active_shim_roi_mask.nii.gz"),
                os.path.join(base, "active_shim_roi_mask.nii"),
                os.path.join(base, "FYX_mask_noshim.nii.gz"),
                os.path.join(base, "FYX_mask_noshim.nii"),
                os.path.join(base, "ROI_mask.nii.gz"),
                os.path.join(base, "ROI_mask.nii"),
                os.path.join(base, "roi_mask.nii.gz"),
                os.path.join(base, "roi_mask.nii"),
            ]
            res_txt_candidates = [
                os.path.join(base, "shim_currents_optimized.txt"),
                os.path.join(base, "shim_currents_simulated.txt"),
                os.path.join(base, "shim_currents.txt"),
                os.path.join(base, "optimized_currents.txt"),
            ]

            for p in res_nii_candidates:
                if self.set_auto_path(self.in_res_nii, "vis_nii", p):
                    break
            for p in res_mask_candidates:
                if self.set_auto_path(self.in_res_mask, "vis_mask", p):
                    break
            for p in res_txt_candidates:
                if self.set_auto_path(self.in_res_txt, "vis_txt", p):
                    break

        self.auto_fill_active_shim_full_brain_masks()

        if n_dir and os.path.exists(n_dir):
            search_dir = os.path.join(n_dir, "reference_nii")
            if os.path.exists(search_dir):
                for pattern in ["*regis_mag.nii*", "*reg_mag.nii*", "*e2.nii*"]:
                    matches = sorted(glob.glob(os.path.join(search_dir, pattern)))
                    if matches and self.set_auto_path(self.in_res_mag, "vis_mag", matches[0]):
                        break

        if not found_target and not os.path.exists(self.in_p3_target.text().strip()):
            print(">> P3 Target Field not found: TMS_deltaB0_hertz.nii.gz")
        if not found_unit and not os.path.isdir(self.in_p3_unit.text().strip()):
            print(">> P3 Unit Fields Folder not found.")

        self.check_vis_status()

    def check_vis_status(self):
        required_paths = [
            self.in_res_nii.text().strip(),
            self.in_res_mask.text().strip(),
            self.in_res_tms_mask.text().strip(),
            self.in_res_ref_mask.text().strip(),
        ]
        is_ready = all(path and os.path.exists(path) for path in required_paths)

        self.btn_vis.setEnabled(is_ready)
        self.btn_vis.style().unpolish(self.btn_vis)
        self.btn_vis.style().polish(self.btn_vis)

    def clear_result_layout(self, layout):
        while layout.count() > 0:
            item = layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

    def remove_dynamic_result_widgets(self, layout, keep_widgets):
        kept_items = []
        while layout.count() > 0:
            item = layout.takeAt(0)
            widget = item.widget()
            if widget in keep_widgets:
                kept_items.append(widget)
            elif widget:
                widget.deleteLater()
        for widget in kept_items:
            layout.addWidget(widget)

    def run_sh_only_task(self):
        target = self.in_sh_target.text().strip()
        brain_mask = self.in_sh_mask.text().strip()
        out_dir = self.in_sh_out.text().strip()
        if not os.path.isfile(target):
            return PremiumMessageBox(self, "Error", "Please check SH target field.", True).exec_()
        if not os.path.isfile(brain_mask):
            return PremiumMessageBox(self, "Error", "Please check SH brain/analysis mask.", True).exec_()
        try:
            original_sh = self._get_original_sh_parameters()
        except ValueError as exc:
            return PremiumMessageBox(
                self,
                "Original SH Settings Required",
                str(exc) + "\nEnter all eight baseline SH values in either the SH or JS panel.",
                True,
            ).exec_()
        try:
            sh_source_path, sh_transform_path = self.find_sh_coordinate_inputs(target)
        except (FileNotFoundError, ValueError) as exc:
            return PremiumMessageBox(self, "SH Coordinate Error", str(exc), True).exec_()
        if not out_dir:
            out_dir = os.path.join(os.path.dirname(os.path.abspath(target)), "SH_Only")
            self.set_auto_text_path(self.in_sh_out, "sh_out", out_dir, force=True)

        # Use the same TMS/reference intersection as AS when generating the
        # shared active_shim_roi_mask.nii.gz. Missing masks fall back inside
        # SH_Only.py to the user-supplied analysis mask.
        self.auto_fill_active_shim_full_brain_masks()
        roi_candidate_tms_mask = self.in_res_tms_mask.text().strip()
        roi_candidate_reference_mask = self.in_res_ref_mask.text().strip()

        self.btn_sh_run.setEnabled(False)
        self.btn_sh_run.setText("RUNNING SH...")
        self.btn_sh_vis.setEnabled(False)
        self.sh_placeholder.hide()
        self.sh_info_edit.show()
        self.sh_info_edit.setText("Calculating SH Only...")

        self.sh_worker = SHOnlyThread(
            target,
            brain_mask,
            out_dir,
            self.find_reference_ppm_path(),
            roi_candidate_tms_mask=roi_candidate_tms_mask,
            roi_candidate_reference_mask=roi_candidate_reference_mask,
            limit_sh_delta=False,
            limit_energy=1e5,
            sh_source_path=sh_source_path,
            sh_transform_path=sh_transform_path,
            sh_search_dirs=self.collect_project_search_bases(),
            original_sh_parameters=original_sh,
            hardware_limit=2000.0,
        )
        self.sh_worker.finished.connect(self.on_sh_only_finished)
        self.sh_worker.error.connect(lambda e: (
            self.btn_sh_run.setEnabled(True),
            self.btn_sh_run.setText("RUN SH ONLY"),
            self.sh_info_edit.setText("[ SH Only failed ]"),
            PremiumMessageBox(self, "SH Only Error", e, True).exec_()
        ))
        self.sh_worker.start()

    def on_sh_only_finished(self, result):
        self.btn_sh_run.setEnabled(True)
        self.btn_sh_run.setText("RUN SH ONLY")
        self.btn_sh_vis.setEnabled(True)
        self.last_sh_result = result
        self.sh_placeholder.hide()
        self.sh_param_panel.show()
        self.sh_info_edit.show()
        self.sh_param_panel.set_deltas(result["delta"])
        if result.get("original_sh"):
            self.sh_param_panel.set_origins(result["original_sh"])

        before = result["before"]
        after = result["after"]
        improvement = 100.0 * (before["rms"] - after["rms"]) / before["rms"] if before["rms"] else 0.0
        info = [
            f"Mask voxels : {result['mask_voxels']}",
            f"RMS         : {before['rms']:.3f} Hz -> {after['rms']:.3f} Hz ({improvement:.2f}%)",
            f"SH hardware : |baseline + delta| <= {result.get('hardware_limit', 2000.0):.0f}; "
            f"max applied = {result.get('max_abs_applied_sh', float('nan')):.3f}",
            f"Residual    : {result['residual_path']}",
            f"Delta CSV   : {result['delta_path']}",
            f"Parameters  : {result.get('parameters_path', '--')}",
            "",
            self.sh_param_panel.summary_text(),
        ]
        self.sh_info_edit.setText("\n".join(info))
        PremiumMessageBox(self, "Success", "SH Only finished. Check delta/origin/final values below.").exec_()

    def run_sh_visualization_task(self):
        result = getattr(self, "last_sh_result", None)
        if not result:
            return PremiumMessageBox(self, "Error", "Please run SH Only first.", True).exec_()
        field_path = result["residual_path"]
        mask_path = self.in_sh_mask.text().strip()
        if not os.path.isfile(field_path) or not os.path.isfile(mask_path):
            return PremiumMessageBox(self, "Error", "SH result or mask is missing.", True).exec_()

        self.remove_dynamic_result_widgets(self.sh_layout, keep_widgets={self.sh_placeholder, self.sh_param_panel, self.sh_info_edit})
        mag_path = self.find_reference_mag_path()
        board = visual.ResultItemWidget(
            field_path,
            "SH Only Residual B0 Field",
            mag_path if mag_path and os.path.exists(mag_path) else None,
            save_root=self.get_result_picture_dir(),
            mask_paths=[mask_path],
        )
        self.sh_layout.addWidget(board)
        measured_path = result.get("measured_path")
        if measured_path and os.path.isfile(measured_path):
            measured_board = visual.ResultItemWidget(
                measured_path,
                "SH Only Simulated Field",
                mag_path if mag_path and os.path.exists(mag_path) else None,
                save_root=self.get_result_picture_dir(),
                mask_paths=[mask_path],
            )
            self.sh_layout.addWidget(measured_board)

    def run_joint_task(self):
        target = self.in_joint_target.text().strip()
        unit_dir = self.in_joint_unit.text().strip()
        try:
            original_sh = self._get_original_sh_parameters()
        except ValueError as exc:
            return PremiumMessageBox(
                self,
                "Original SH Settings Required",
                str(exc) + "\nEnter all eight baseline SH values in either the SH or JS panel.",
                True,
            ).exec_()
        roi_mask = os.path.join(
            os.path.dirname(os.path.abspath(target)),
            "active_shim_roi_mask.nii.gz",
        )
        self.set_auto_text_path(self.in_joint_roi, "joint_roi", roi_mask, force=True)
        tms_mask = self.in_joint_tms_mask.text().strip()
        ref_mask = self.in_joint_ref_mask.text().strip()
        ref_ppm = self.in_joint_ref_ppm.text().strip()
        out_dir = self.in_joint_out.text().strip()
        checks = [
            ("Target field", target, os.path.isfile),
            ("Unit fields folder", unit_dir, os.path.isdir),
            ("TMS mask", tms_mask, os.path.isfile),
            ("Reference mask", ref_mask, os.path.isfile),
            ("Reference ppm", ref_ppm, os.path.isfile),
        ]
        missing = [label for label, path, predicate in checks if not path or not predicate(path)]
        if missing:
            return PremiumMessageBox(self, "JS Input Error", "Please check: " + ", ".join(missing), True).exec_()
        try:
            sh_source_path, sh_transform_path = self.find_sh_coordinate_inputs(target)
        except (FileNotFoundError, ValueError) as exc:
            return PremiumMessageBox(self, "JS Coordinate Error", str(exc), True).exec_()
        if not out_dir:
            out_dir = os.path.join(os.path.dirname(os.path.abspath(target)), "Joint")
            self.set_auto_text_path(self.in_joint_out, "joint_out", out_dir, force=True)

        self.btn_joint_run.setEnabled(False)
        self.btn_joint_run.setText("RUNNING JOINT...")
        self.btn_joint_vis.setEnabled(False)
        self.joint_placeholder.hide()
        self.joint_info_edit.show()
        self.joint_info_edit.setText("Calculating JS...")
        self.joint_progress.setValue(0)
        self.joint_progress.show()

        self.joint_worker = JointThread(
            target,
            unit_dir,
            roi_mask,
            ref_mask,
            tms_mask,
            ref_ppm,
            out_dir,
            limit_sh_delta=False,
            limit_energy=1e5,
            sh_source_path=sh_source_path,
            sh_transform_path=sh_transform_path,
            sh_search_dirs=self.collect_project_search_bases(),
            original_sh_parameters=original_sh,
            hardware_limit=2000.0,
        )
        self.joint_worker.progress.connect(self.joint_progress.setValue)
        self.joint_worker.finished.connect(self.on_joint_finished)
        self.joint_worker.error.connect(lambda e: (
            self.btn_joint_run.setEnabled(True),
            self.btn_joint_run.setText("RUN JS"),
            self.joint_progress.hide(),
            self.joint_info_edit.setText("[ JS failed ]"),
            PremiumMessageBox(self, "JS Error", e, True).exec_()
        ))
        self.joint_worker.start()

    def on_joint_finished(self, result):
        self.btn_joint_run.setEnabled(True)
        self.btn_joint_run.setText("RUN JS")
        self.joint_progress.hide()
        self.btn_joint_vis.setEnabled(True)
        self.last_joint_result = result
        self.joint_placeholder.hide()
        self.joint_param_panel.show()
        self.joint_info_edit.show()
        self.joint_param_panel.set_deltas(result["theta"])
        if result.get("original_sh"):
            self.joint_param_panel.set_origins(result["original_sh"])

        lines = ["AS currents:"]
        for index, current in enumerate(result["currents"], start=1):
            lines.append(f"CH {index:02d}: {current:8.4f} A")
        lines.extend(["", "SH parameters:", self.joint_param_panel.summary_text(), ""])
        lines.append(
            f"SH hardware: |baseline + delta| <= {result.get('hardware_limit', 2000.0):.0f}; "
            f"max applied = {result.get('max_abs_applied_sh', float('nan')):.3f}"
        )
        stages = result.get("stages", {})
        if "original" in stages and "stage3_joint" in stages:
            original = stages["original"]
            final = stages["stage3_joint"]
            improvements = result.get("improvements", {}).get("stage3_joint", {})
            brain_opt = improvements.get("brain_rms_optimization_percent", np.nan)
            roi_opt = improvements.get("roi_rms_optimization_percent", np.nan)
            brain_suffix = f" ({brain_opt:.2f}%)" if np.isfinite(brain_opt) else ""
            roi_suffix = f" ({roi_opt:.2f}%)" if np.isfinite(roi_opt) else ""
            lines.append(
                f"Brain RMS: {original['brain_rms']:.3f} Hz -> "
                f"{final['brain_rms']:.3f} Hz{brain_suffix}"
            )
            lines.append(
                f"ROI RMS  : {original['roi_rms']:.3f} Hz -> "
                f"{final['roi_rms']:.3f} Hz{roi_suffix}"
            )
        lines.append(f"Residual: {result['residual_path']}")
        self.joint_info_edit.setText("\n".join(lines))

        PremiumMessageBox(self, "Success", "JS finished. Check SH delta/origin/final values below.").exec_()

    def run_joint_visualization_task(self):
        result = getattr(self, "last_joint_result", None)
        if not result:
            return PremiumMessageBox(self, "Error", "Please run JS first.", True).exec_()
        field_path = result["residual_path"]
        roi_mask = result.get("roi_mask_path", self.in_joint_roi.text().strip())
        tms_mask = self.in_joint_tms_mask.text().strip()
        ref_mask = self.in_joint_ref_mask.text().strip()
        if not all(os.path.isfile(path) for path in [field_path, roi_mask, tms_mask, ref_mask]):
            return PremiumMessageBox(self, "Error", "JS result or masks are missing.", True).exec_()

        self.remove_dynamic_result_widgets(self.joint_layout, keep_widgets={self.joint_placeholder, self.joint_param_panel, self.joint_info_edit})
        mag_path = self.find_reference_mag_path()
        if result.get("currents"):
            chart_board = mask.ChartBoard(
                title="JS AS Currents (A)",
                save_root=self.get_result_picture_dir(),
            )
            chart_board.draw_bar(result["currents"])
            self.joint_layout.addWidget(chart_board)

        mask_board = mask.MaskSliderBoard(
            roi_mask,
            mag_path if mag_path and os.path.exists(mag_path) else None,
            title="JS ROI Mask Overlay",
            save_root=self.get_result_picture_dir(),
        )
        self.joint_layout.addWidget(mask_board)

        field_board = visual.ResultItemWidget(
            field_path,
            "JS Residual B0 Field",
            mag_path if mag_path and os.path.exists(mag_path) else None,
            save_root=self.get_result_picture_dir(),
            mask_paths=[tms_mask, ref_mask],
        )
        self.joint_layout.addWidget(field_board)
        measured_path = result.get("measured_path")
        if measured_path and os.path.isfile(measured_path):
            measured_board = visual.ResultItemWidget(
                measured_path,
                "JS Simulated Field",
                mag_path if mag_path and os.path.exists(mag_path) else None,
                save_root=self.get_result_picture_dir(),
                mask_paths=[tms_mask, ref_mask],
            )
            self.joint_layout.addWidget(measured_board)

    def run_optimization_task(self):
        target = self.in_p3_target.text().strip()
        unit_dir = self.in_p3_unit.text().strip()

        if not os.path.exists(target) or not os.path.exists(unit_dir):
            return PremiumMessageBox(self, "Error", "Please check Target Field and Unit Fields Folder!", True).exec_()

        # Fill existing TMS/reference BET paths before starting optimization.
        self.auto_fill_active_shim_full_brain_masks()
        tms_mask_path = self.in_res_tms_mask.text().strip()
        reference_mask_path = self.in_res_ref_mask.text().strip()

        missing_masks = []
        if not os.path.isfile(tms_mask_path):
            missing_masks.append("TMS BET mask")
        if not os.path.isfile(reference_mask_path):
            missing_masks.append("Reference BET mask")
        if missing_masks:
            return PremiumMessageBox(
                self,
                "Error",
                "Missing required mask(s): " + ", ".join(missing_masks),
                True,
            ).exec_()

        self.btn_opt.setEnabled(False)
        self.btn_vis.setEnabled(False)
        self.btn_opt.setText("OPTIMIZING...")
        self.as_result_label.show()
        self.p3_curr_edit.show()
        self.p3_curr_edit.setText("Calculating...")

        self.p3_progress.setValue(0)
        self.p3_progress.show()

        self.shim_worker = ShimmingThread(
            target,
            unit_dir,
            tms_mask_path,
            reference_mask_path,
        )
        self.shim_worker.progress.connect(self.p3_progress.setValue)

        self.shim_worker.finished.connect(self.on_optimization_finished)
        self.shim_worker.error.connect(lambda e: (
            self.btn_opt.setEnabled(True),
            self.p3_progress.hide(),
            self.btn_opt.setText("1. RUN AS OPTIMIZATION"),
            PremiumMessageBox(self, "Error", e, True).exec_()
        ))
        self.shim_worker.start()

    def on_optimization_finished(self, currents, mask_path, opt_field_path):
        self.btn_opt.setEnabled(True)
        self.btn_opt.setText("1. RUN AS OPTIMIZATION")
        self.p3_progress.hide()
        self.as_result_label.show()
        self.p3_curr_edit.show()

        self.in_res_nii.setText(opt_field_path)
        self.in_res_mask.setText(mask_path)

        self.update_status_label("vis_nii", "AUTO")
        self.update_status_label("vis_mask", "AUTO")

        self.auto_fill_active_shim_full_brain_masks()

        n_dir = self.in_n.text().strip()
        mag_path = ""
        if os.path.exists(n_dir):
            search_dir = os.path.join(n_dir, "reference_nii")
            for pattern in ["*reg_mag.nii*", "*e2.nii*"]:
                matches = glob.glob(os.path.join(search_dir, pattern))
                if matches: mag_path = matches[0]; break
        if mag_path:
            self.in_res_mag.setText(mag_path)
            self.update_status_label("vis_mag", "AUTO")

        txt_path = os.path.join(os.path.dirname(opt_field_path), "shim_currents_optimized.txt")
        if os.path.exists(txt_path):
            self.in_res_txt.setText(txt_path)
            self.update_status_label("vis_txt", "AUTO")

        if hasattr(self, "auto_detect_joint"):
            self.auto_detect_joint()

        curr_text = ""
        for idx, c in enumerate(currents):
            curr_text += f"CH {idx+1:02d}: {c:6.3f} A\n"
        diagnostics_path = os.path.join(
            os.path.dirname(opt_field_path),
            "active_shim_v3_diagnostics.json",
        )
        if os.path.isfile(diagnostics_path):
            try:
                with open(diagnostics_path, "r", encoding="utf-8") as handle:
                    diagnostics = json.load(handle)
                before = diagnostics["before"]
                after = diagnostics["after"]
                limits = diagnostics["optimization"]
                curr_text += (
                    "\nWHOLE-BRAIN PROTECTION\n"
                    f"Brain RMS : {before['brain_rms_hz']:.3f} -> "
                    f"{after['brain_rms_hz']:.3f} Hz\n"
                    f"Brain mean: {before['brain_mean_hz']:.3f} -> "
                    f"{after['brain_mean_hz']:.3f} Hz\n"
                    "Mean range: "
                    f"{limits['global_mean_lower_limit_hz']:.3f} to "
                    f"{limits['global_mean_upper_limit_hz']:.3f} Hz\n"
                    f"ROI RMS   : {before['roi_rms_hz']:.3f} -> "
                    f"{after['roi_rms_hz']:.3f} Hz\n"
                    "ROI gain retained: "
                    f"{100.0 * limits['roi_improvement_retention']:.1f}%\n"
                    f"Current RMS/max: {limits['current_rms_a']:.3f} / "
                    f"{limits['current_max_abs_a']:.3f} A\n"
                    "Channels at operating bound: "
                    f"{limits['channels_at_operating_bound']}\n"
                )
                if limits.get("used_zero_current_fallback"):
                    curr_text += "Safety fallback: zero current\n"
            except (OSError, KeyError, TypeError, ValueError) as exc:
                curr_text += f"\nAS diagnostics unavailable: {exc}\n"
        self.p3_curr_edit.setText(curr_text)

        self.check_vis_status()

        PremiumMessageBox(
            self,
            "Success",
            "AS optimization completed with whole-brain RMS and mean-offset "
            "protection. Paths were filled below; click VISUALIZE to proceed.",
        ).exec_()

    def run_visualization_task(self):
        opt_field_path = self.in_res_nii.text().strip()
        roi_mask_path = self.in_res_mask.text().strip()
        mag_path = self.in_res_mag.text().strip()
        txt_path = self.in_res_txt.text().strip()

        if not opt_field_path or not os.path.exists(opt_field_path):
            return PremiumMessageBox(
                self, "Error", "Optimized field is missing.", True
            ).exec_()

        if not roi_mask_path or not os.path.exists(roi_mask_path):
            return PremiumMessageBox(
                self, "Error", "ROI mask is missing.", True
            ).exec_()

        full_brain_mask_paths, missing_full_masks = (
            self.get_active_shim_full_brain_mask_paths()
        )
        if missing_full_masks:
            return PremiumMessageBox(
                self,
                "Full Brain Mask Error",
                "Optimized B0 visualization requires both TMS and reference "
                "full-brain masks. Missing: " + ", ".join(missing_full_masks),
                True,
            ).exec_()

        print(">> Active Shimming optimized-field display mask:")
        print("   TMS mask ∩ reference mask")
        for path in full_brain_mask_paths:
            print(f"   {path}")

        save_root_dir = self.get_result_picture_dir()

        currents = []
        if txt_path and os.path.exists(txt_path):
            try:
                with open(txt_path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                if "," in content:
                    currents = [float(x) for x in content.split(",") if x.strip()]
                else:
                    currents = [float(x) for x in content.split()]
            except Exception as exc:
                print(f">> Warning: failed to read currents: {exc}")

        self.remove_dynamic_result_widgets(self.p3_layout, keep_widgets={self.as_result_label, self.p3_curr_edit})

        if currents:
            chart_board = mask.ChartBoard(
                title="Optimized Currents (A)",
                save_root=save_root_dir,
            )
            chart_board.draw_bar(currents)
            self.p3_layout.addWidget(chart_board)

        mask_board = mask.MaskSliderBoard(
            roi_mask_path,
            mag_path if mag_path and os.path.exists(mag_path) else None,
            title="ROI Mask Overlay",
            save_root=save_root_dir,
        )
        self.p3_layout.addWidget(mask_board)

        opt_board = visual.ResultItemWidget(
            opt_field_path,
            "Optimized B0 Field Map",
            mag_path if mag_path and os.path.exists(mag_path) else None,
            save_root=save_root_dir,
            mask_paths=full_brain_mask_paths,
        )
        self.p3_layout.addWidget(opt_board)

    def auto_fill_active_shim_full_brain_masks(self):
        if not hasattr(self, "in_res_tms_mask") or not hasattr(self, "in_res_ref_mask"):
            return

        subject_type = "human"
        if hasattr(self, "cb_subject_type"):
            subject_type = self.cb_subject_type.currentText().strip().lower() or "human"

        bindings = [
            ("TMS", self.in_res_tms_mask, "vis_tms_mask"),
            ("reference", self.in_res_ref_mask, "vis_ref_mask"),
        ]

        for seq_name, input_field, status_key in bindings:
            path = self.get_mask_path_for_sequence(seq_name, subject_type)
            if path and os.path.exists(path):
                self.set_auto_path(input_field, status_key, path)
            elif not self.is_manual_path(status_key):
                input_field.clear()
                self.update_status_label(status_key, "NONE")

    def get_active_shim_full_brain_mask_paths(self):
        mask_specs = [
            ("TMS", self.in_res_tms_mask.text().strip()),
            ("reference", self.in_res_ref_mask.text().strip()),
        ]
        mask_paths = []
        missing = []
        for label, path in mask_specs:
            if path and os.path.exists(path):
                mask_paths.append(os.path.abspath(path))
            else:
                missing.append(label)
        return mask_paths, missing

    def auto_detect_paths(self):
        n_dir = self.in_n.text().strip()
        if not n_dir or not os.path.exists(n_dir): return

        self.update_p2_data_binding_from_selected_coils()

        if self.in_coil_dir.text():
            txt_path = os.path.join(os.path.dirname(self.in_coil_dir.text()), "InverseLoc_Parameters.txt")
            if os.path.exists(txt_path):
                self.set_auto_path(self.in_txt_pose, "pose_txt", txt_path)

        subject_type = (
            self.cb_subject_type.currentText().strip().lower()
            if hasattr(self, "cb_subject_type")
            else "human"
        ) or "human"
        ref_m_path = self.get_mask_path_for_sequence("reference", subject_type)
        if os.path.exists(ref_m_path):
            self.set_auto_path(self.in_ref_mask, "ref_mask", ref_m_path)

    def run_inverse_loc(self):
        name_a = self.cb_a.currentText().strip()
        name_b = self.cb_b.currentText().strip()

        file_a = self.get_trace_excel_name(name_a)
        file_b = self.get_trace_excel_name(name_b)

        ex_A = os.path.join(self.in_coil_dir.text(), file_a)
        n_A = self.p2_paths['A']['n'].text()
        m_A = self.p2_paths['A']['m'].text()

        ex_B = os.path.join(self.in_coil_dir.text(), file_b)
        n_B = self.p2_paths['B']['n'].text()
        m_B = self.p2_paths['B']['m'].text()

        if not all(os.path.exists(p) for p in [ex_A, n_A, m_A, ex_B, n_B, m_B] if p):
            return PremiumMessageBox(
                self,
                "Error",
                "Please check Excel, NIfTI, and Mask paths for the selected target coils!",
                True
            ).exec_()

        kwargs = {
            'coil_A_ex': ex_A, 'nii_A': n_A, 'mask_A': m_A,
            'coil_B_ex': ex_B, 'nii_B': n_B, 'mask_B': m_B
        }

        self.btn_inv.setEnabled(False)
        self.btn_inv.setText("OPTIMIZING (Please Wait...)")
        self.inv_summary.setText("DE + multistart LM")

        self.inv_worker = InverseLocThread(kwargs)
        self.inv_worker.finished.connect(self.on_inverse_loc_done)
        self.inv_worker.error.connect(lambda e: (self.btn_inv.setEnabled(True), self.btn_inv.setText("RUN INVERSE LOC"), PremiumMessageBox(self, "Error", e, True).exec_()))
        self.inv_worker.start()

    def on_inverse_loc_done(self, plot_data, pose_data, metrics_data):
        self.btn_inv.setEnabled(True)
        self.btn_inv.setText("RUN INVERSE LOC")
        info = self.inv_worker.diagnostics
        self.inv_summary.setText(
            f"{info['total_s']:.1f} s   ·   LM starts: {info['lm_starts']}"
        )
        self.inv_summary.setToolTip(
            f"Selected: {info['selected_solution']}\nLM out of bounds: {info['out_of_bounds']}"
        )
        self.inv_board.show()
        self.inv_board.update_board(plot_data, pose_data, metrics_data)

        coil_dir = self.in_coil_dir.text()
        if coil_dir:
            save_dir = os.path.dirname(coil_dir)
            save_path = os.path.join(save_dir, "InverseLoc_Parameters.txt")
            x, y, z, rx, ry, rz = pose_data
            pose_text = (f"OPTIMIZED POSE:\n"
                         f"Trans(mm): X={x*1000:.2f}, Y={y*1000:.2f}, Z={z*1000:.2f}\n"
                         f"Rot(deg) : Rx={np.degrees(rx):.2f}, Ry={np.degrees(ry):.2f}, Rz={np.degrees(rz):.2f}")
            try:
                with open(save_path, "w", encoding='utf-8') as f:
                    f.write(pose_text)
                field_paths = [
                    self.p2_paths[slot]["n"].text().strip()
                    for slot in ("A", "B")
                    if self.p2_paths[slot]["n"].text().strip()
                ]
                reference_image = nib.load(field_paths[0]) if field_paths else None
                pose_metadata = {
                    "inverse_localization": info,
                    "space": "registration_reference",
                    "coordinate_units": "mm",
                    "pose_file": os.path.abspath(save_path),
                    "source_fields": [os.path.abspath(path) for path in field_paths],
                    "source_masks": [
                        os.path.abspath(self.p2_paths[slot]["m"].text().strip())
                        for slot in ("A", "B")
                        if self.p2_paths[slot]["m"].text().strip()
                    ],
                    "reference_shape": (
                        list(reference_image.shape[:3]) if reference_image is not None else None
                    ),
                    "reference_affine": (
                        np.asarray(reference_image.affine).tolist()
                        if reference_image is not None
                        else None
                    ),
                }
                pose_metadata_path = os.path.splitext(save_path)[0] + "_space.json"
                with open(pose_metadata_path, "w", encoding="utf-8") as f:
                    json.dump(pose_metadata, f, indent=2, ensure_ascii=False)
                self.in_txt_pose.setText(os.path.abspath(save_path))
                self.update_status_label("pose_txt", "AUTO")
            except Exception as e:
                print(f"Failed to save parameters: {e}")

    def run_calc_fields(self):
        txt_path = self.in_txt_pose.text().strip()
        coil_dir = self.in_coil_dir.text().strip()
        n_dir = self.in_n.text().strip()
        ref_mask_path = self.in_ref_mask.text().strip()

        if not os.path.exists(txt_path) or not os.path.exists(coil_dir) or not os.path.exists(ref_mask_path):
            return PremiumMessageBox(self, "Error", "Please verify TXT path, Coil Folder, and Reference Mask path!", True).exec_()

        self.btn_calc.setEnabled(False)
        self.btn_calc.setText("GENERATING FIELDS...")

        self.field_worker = CalcFieldThread(txt_path, coil_dir, n_dir, ref_mask_path)
        self.field_worker.finished.connect(self.on_calc_fields_done)
        self.field_worker.error.connect(lambda e: (self.btn_calc.setEnabled(True), self.btn_calc.setText("CALCULATE UNIT FIELDS"), PremiumMessageBox(self, "Error", e, True).exec_()))
        self.field_worker.start()

    def on_calc_fields_done(self, generated_paths, mag_path):
        self.btn_calc.setEnabled(True)
        self.btn_calc.setText("CALCULATE UNIT FIELDS")
        reference_mask_path = self.in_ref_mask.text().strip()
        display_masks = (
            [reference_mask_path]
            if reference_mask_path and os.path.isfile(reference_mask_path)
            else []
        )

        while self.p2_layout.count() > 1:
            item = self.p2_layout.takeAt(1)
            widget = item.widget()
            if widget: widget.deleteLater()

        for i, p in enumerate(generated_paths):
            ch_num = i + 1
            board = visual.ResultItemWidget(
                p,
                f"Channel {ch_num} Unit Field",
                mag_path if mag_path and os.path.exists(mag_path) else None,
                save_root=self.get_result_picture_dir(),
                mask_paths=display_masks,
            )
            self.p2_layout.addWidget(board)

        PremiumMessageBox(self, "Success", f"Successfully generated {len(generated_paths)} unit fields! Scroll to view.").exec_()

    def list_data_processing_sequences(self):
        n_dir = self.in_n.text().strip()
        if not n_dir or not os.path.exists(n_dir):
            return []

        seqs = []
        subject_type = (
            self.cb_subject_type.currentText().strip().lower()
            if hasattr(self, "cb_subject_type")
            else "human"
        ) or "human"
        for folder in sorted(os.listdir(n_dir)):
            folder_path = os.path.join(n_dir, folder)
            if not os.path.isdir(folder_path):
                continue
            if not folder.endswith("_nii"):
                continue

            seq_name = folder[:-4]

            if subject_type == "human":
                candidates = [
                    os.path.join(folder_path, f"{folder}_regis_deltB0_ppm_common.nii.gz"),
                    *glob.glob(os.path.join(folder_path, "*regis_deltB0_ppm_common.nii*")),
                ]
            else:
                candidates = []
                candidates += glob.glob(os.path.join(folder_path, "*deltB0_ppm.nii*"))
                candidates += glob.glob(os.path.join(folder_path, "*deltaB0_ppm.nii*"))
                candidates = [
                    path for path in candidates
                    if "regis" not in os.path.basename(path).lower()
                ]

            if any(os.path.exists(p) for p in candidates):
                seqs.append(seq_name)

        return seqs

    def refresh_data_processing_sequences(self):
        if not hasattr(self, "cb_dp_a") or not hasattr(self, "cb_dp_b"):
            return

        seqs = self.list_data_processing_sequences()
        old_a = self.cb_dp_a.currentText().strip()
        old_b = self.cb_dp_b.currentText().strip()

        self.cb_dp_a.blockSignals(True)
        self.cb_dp_b.blockSignals(True)
        self.cb_dp_a.clear()
        self.cb_dp_b.clear()
        self.cb_dp_a.addItems(seqs)
        self.cb_dp_b.addItems(seqs)

        if old_a in seqs:
            self.cb_dp_a.setCurrentText(old_a)
        elif "TMS" in seqs:
            self.cb_dp_a.setCurrentText("TMS")
        elif seqs:
            self.cb_dp_a.setCurrentIndex(0)

        if old_b in seqs:
            self.cb_dp_b.setCurrentText(old_b)
        elif "reference" in seqs:
            self.cb_dp_b.setCurrentText("reference")
        elif len(seqs) >= 2:

            a_now = self.cb_dp_a.currentText().strip()
            for i, s in enumerate(seqs):
                if s != a_now:
                    self.cb_dp_b.setCurrentIndex(i)
                    break
        elif seqs:
            self.cb_dp_b.setCurrentIndex(0)

        self.cb_dp_a.blockSignals(False)
        self.cb_dp_b.blockSignals(False)

        self.update_data_processing_selection()

    def get_registered_ppm_path_for_sequence(self, seq_name):
        n_dir = self.in_n.text().strip()
        if not n_dir or not seq_name:
            return ""

        folder = f"{seq_name}_nii"
        folder_path = os.path.join(n_dir, folder)

        candidates = [
            os.path.join(folder_path, f"{folder}_regis_deltB0_ppm_common.nii.gz"),
        ]
        candidates += sorted(glob.glob(os.path.join(folder_path, "*regis*deltB0*ppm*common*.nii*")))

        for p in candidates:
            if os.path.exists(p):
                return os.path.abspath(p)

        return os.path.abspath(candidates[0]) if candidates else ""

    def get_ppm_path_for_sequence(self, seq_name, subject_type="human"):
        n_dir = self.in_n.text().strip()
        if not n_dir or not seq_name:
            return ""

        subject_type = (subject_type or "human").strip().lower()
        folder = f"{seq_name}_nii"
        folder_path = os.path.join(n_dir, folder)

        if subject_type == "human":
            candidates = [
                os.path.join(folder_path, f"{folder}_regis_deltB0_ppm_common.nii.gz"),
            ]
            candidates += sorted(glob.glob(os.path.join(folder_path, "*regis*deltB0*ppm*common*.nii*")))
        else:
            candidates = [
                os.path.join(folder_path, f"{folder}_deltB0_ppm.nii"),
                os.path.join(folder_path, f"{folder}_deltB0_ppm.nii.gz"),
                os.path.join(folder_path, f"{folder}_deltaB0_ppm.nii"),
                os.path.join(folder_path, f"{folder}_deltaB0_ppm.nii.gz"),
                os.path.join(folder_path, f"{seq_name}_deltB0_ppm.nii"),
                os.path.join(folder_path, f"{seq_name}_deltB0_ppm.nii.gz"),
                os.path.join(folder_path, f"{seq_name}_deltaB0_ppm.nii"),
                os.path.join(folder_path, f"{seq_name}_deltaB0_ppm.nii.gz"),
            ]

            loose = []
            loose += sorted(glob.glob(os.path.join(folder_path, "*deltB0*ppm*.nii*")))
            loose += sorted(glob.glob(os.path.join(folder_path, "*deltaB0*ppm*.nii*")))

            for p in loose:
                base = os.path.basename(p).lower()
                if "regis" not in base and "reg_" not in base and "_reg" not in base:
                    candidates.append(p)

        clean_candidates = []
        for p in candidates:
            if p and p not in clean_candidates:
                clean_candidates.append(p)

        for p in clean_candidates:
            if os.path.exists(p):
                return os.path.abspath(p)

        return os.path.abspath(clean_candidates[0]) if clean_candidates else ""

    def get_mask_path_for_sequence(self, seq_name, subject_type="human"):
        n_dir = self.in_n.text().strip()
        if not n_dir or not seq_name:
            return ""

        folder = f"{seq_name}_nii"
        folder_path = os.path.join(n_dir, folder)

        subject_type = (subject_type or "human").strip().lower()
        if subject_type == "human":
            candidates = [
                os.path.join(folder_path, f"{folder}_regis_common_mask.nii.gz"),
                os.path.join(folder_path, f"{folder}_regis_bet_mask.nii.gz"),
            ]
            candidates += sorted(glob.glob(os.path.join(folder_path, "*regis_common_mask.nii*")))
            candidates += sorted(glob.glob(os.path.join(folder_path, "*regis_bet_mask.nii*")))
        else:
            candidates = [
                os.path.join(folder_path, f"{seq_name}_bet_mask.nii.gz"),
                os.path.join(folder_path, f"{seq_name}_bet_mask.nii"),
            ]
            candidates += glob.glob(os.path.join(folder_path, "*bet_mask.nii*"))

        for p in candidates:
            if os.path.exists(p):
                return os.path.abspath(p)

        return os.path.abspath(candidates[0]) if candidates else ""

    def update_data_processing_selection(self):
        if not hasattr(self, "cb_dp_a") or not hasattr(self, "cb_dp_b"):
            return

        op1 = self.cb_dp_a.currentText().strip()
        op2 = self.cb_dp_b.currentText().strip()

        subject_type = "human"
        if hasattr(self, "cb_subject_type"):
            subject_type = self.cb_subject_type.currentText().strip().lower() or "human"

        if op1:
            self.in_f1.setText(self.get_ppm_path_for_sequence(op1, subject_type))
        else:
            self.in_f1.clear()

        if op2:
            self.in_f2.setText(self.get_ppm_path_for_sequence(op2, subject_type))
        else:
            self.in_f2.clear()

        self.formula_lbl.setText(f"Formula ({subject_type}): [ {op1 or '?'} ] - [ {op2 or '?'} ]")

        try:
            if self.in_f1.text().strip() and os.path.exists(self.in_f1.text().strip()):
                vol = nib.load(self.in_f1.text().strip())
                self.z_info_lbl.setText(f"Z-Range: (Layers: 0-{vol.shape[2]-1})")
            else:
                self.z_info_lbl.setText("Z-Range: (Layers: --)")
        except Exception:
            self.z_info_lbl.setText("Z-Range: (Layers: --)")

    def handle_sequence_click(self, name):
        if hasattr(self, "cb_dp_a") and hasattr(self, "cb_dp_b"):
            if not self.cb_dp_a.currentText():
                self.cb_dp_a.setCurrentText(name)
            else:
                self.cb_dp_b.setCurrentText(name)
            self.update_data_processing_selection()

    def run_pattern_task(self):
        f1 = self.in_f1.text().strip()
        f2 = self.in_f2.text().strip()
        if not f1 or not f2 or not os.path.exists(f1) or not os.path.exists(f2):
            return PremiumMessageBox(self, "Error", "Please specify valid NIfTI files for A and B!", True).exec_()

        op1 = self.cb_dp_a.currentText().strip() if hasattr(self, "cb_dp_a") else "Custom_A"
        op2 = self.cb_dp_b.currentText().strip() if hasattr(self, "cb_dp_b") else "Custom_B"
        if not op1:
            op1 = "Custom_A"
        if not op2:
            op2 = "Custom_B"

        n_dir = os.path.abspath(self.in_n.text().strip()) if self.in_n.text() else "."
        subject_type = (
            self.cb_subject_type.currentText().strip().lower()
            if hasattr(self, "cb_subject_type")
            else "human"
        ) or "human"
        m1 = self.get_mask_path_for_sequence(op1, subject_type) if op1 != "Custom_A" else ""
        m2 = self.get_mask_path_for_sequence(op2, subject_type) if op2 != "Custom_B" else ""
        masks_list = [m1, m2]

        #   Project/Dicom
        #   Project/Nifti

        #   Project/{op1}_deltaB0_hertz.nii.gz
        d_dir = os.path.abspath(self.in_d.text().strip()) if self.in_d.text() else ""
        if d_dir and os.path.exists(d_dir):
            save_dir = os.path.dirname(d_dir)
        elif n_dir and os.path.exists(n_dir):
            save_dir = os.path.dirname(n_dir)
        else:
            save_dir = os.getcwd()

        os.makedirs(save_dir, exist_ok=True)
        out_name = f"{op1}_deltaB0_hertz.nii.gz"
        out_p = os.path.join(save_dir, out_name)
        print(f">> Subtraction result will be saved to: {out_p}")

        if not self.z_min.text().strip() or not self.z_max.text().strip():
            z_range = (0, 999)
        else:
            try:
                z_range = (int(self.z_min.text()), int(self.z_max.text()))
            except ValueError:
                z_range = (0, 999)

        search_dir = os.path.join(n_dir, f"{op1}_nii")
        mag_path = None
        for pattern in ["*regis_mag.nii*", "*reg_mag.nii*", "*e2.nii*"]:
            matches = glob.glob(os.path.join(search_dir, pattern))
            if matches:
                mag_path = matches[0]
                break

        title_str = f"{op1} - {op2}"
        if TMS_coil_pattern.execute_subtraction(
            f1,
            f2,
            masks_list,
            out_p,
            z_range,
            require_masks=(subject_type == "human"),
        ):
            display_masks = [
                path for path in masks_list if path and os.path.isfile(path)
            ]
            self.mri_board.show_result(
                out_p,
                title_str,
                mag_path,
                save_root=self.get_result_picture_dir(),
                mask_paths=display_masks,
            )

    def convert_ppm_to_hz_for_display(self, ppm_path, frequency=42.58 * 5):
        if not ppm_path or not os.path.exists(ppm_path):
            return None

        if ppm_path.endswith("_ppm.nii.gz"):
            hz_path = ppm_path.replace("_ppm.nii.gz", "_hertz_display.nii.gz")
        elif ppm_path.endswith("_ppm.nii"):
            hz_path = ppm_path.replace("_ppm.nii", "_hertz_display.nii.gz")
        elif ppm_path.endswith(".nii.gz"):
            hz_path = ppm_path.replace(".nii.gz", "_hertz_display.nii.gz")
        elif ppm_path.endswith(".nii"):
            hz_path = ppm_path.replace(".nii", "_hertz_display.nii.gz")
        else:
            hz_path = ppm_path + "_hertz_display.nii.gz"

        img = nib.load(ppm_path)
        data_ppm = img.get_fdata()
        data_hz = data_ppm * frequency

        header = img.header.copy()
        header.set_data_dtype(np.float32)

        nib.save(
            nib.Nifti1Image(data_hz.astype(np.float32), img.affine, header),
            hz_path
        )

        print(">> Convert registered B0 ppm -> Hz for display")
        print(f"   ppm: {ppm_path}")
        print(f"   Hz : {hz_path}")
        print(f"   Hz min/max: {np.nanmin(data_hz):.4f}, {np.nanmax(data_hz):.4f}")

        return hz_path

    def collect_registered_b0_display_items(self):
        n_dir = self.in_n.text().strip()
        if not n_dir or not os.path.exists(n_dir):
            return []

        items = []

        for folder in sorted(os.listdir(n_dir)):
            folder_path = os.path.join(n_dir, folder)
            if not os.path.isdir(folder_path):
                continue

            ppm_candidates = [
                os.path.join(folder_path, f"{folder}_regis_deltB0_ppm_common.nii.gz"),
            ]

            ppm_candidates += sorted(
                glob.glob(os.path.join(folder_path, "*regis_deltB0_ppm_common.nii*"))
            )

            ppm_path = None
            for p in ppm_candidates:
                if os.path.exists(p):
                    ppm_path = p
                    break

            if ppm_path is None:
                continue

            mag_candidates = [
                os.path.join(folder_path, f"{folder}_regis_mag.nii.gz"),
                os.path.join(folder_path, f"{folder}_regis_mag.nii"),
            ]
            mag_candidates += sorted(glob.glob(os.path.join(folder_path, "*regis_mag.nii*")))
            mag_candidates += sorted(glob.glob(os.path.join(folder_path, "*e2.nii*")))

            mag_path = None
            for p in mag_candidates:
                if os.path.exists(p):
                    mag_path = p
                    break

            title_name = folder[:-4] if folder.endswith("_nii") else folder
            mask_candidates = [
                os.path.join(folder_path, f"{folder}_regis_common_mask.nii.gz"),
                os.path.join(folder_path, f"{folder}_regis_bet_mask.nii.gz"),
            ]
            mask_candidates += sorted(
                glob.glob(os.path.join(folder_path, "*regis_common_mask.nii*"))
            )
            mask_path = self.find_first_existing(mask_candidates)

            hz_path = self.convert_ppm_to_hz_for_display(ppm_path, frequency=42.58 * 5)
            if hz_path is None or not os.path.exists(hz_path):
                continue

            title = f"{title_name} Registered B0 (Hz)"

            print(">> Registered B0 display item")
            print(f"   title: {title}")
            print(f"   ppm  : {ppm_path}")
            print(f"   Hz   : {hz_path}")
            print(f"   mag  : {mag_path}")
            print(f"   mask : {mask_path}")

            items.append((hz_path, title, mag_path, mask_path))

        return items

    def run_b0_task(self):
        if not os.path.exists(self.in_d.text()):
            return PremiumMessageBox(self, "Error", "Path Invalid!", True).exec_()

        self.btn_b0.setEnabled(False)
        self.btn_b0.setText("COMPUTING B0...")

        self.worker = WorkerThread(self.in_d.text(), self.in_n.text())

        def handle_b0_error(e):
            self.btn_b0.setEnabled(True)
            self.btn_b0.setText("COMPUTE B0 FIELDS")
            PremiumMessageBox(self, "Error", e, True).exec_()

        def handle_b0_done():
            self.btn_b0.setEnabled(True)
            self.btn_b0.setText("COMPUTE B0 FIELDS")

            self.refresh_data_processing_sequences()
            items = self.collect_registered_b0_display_items()

            if not items:
                PremiumMessageBox(
                    self,
                    "Warning",
                    "B0 finished, but no registered B0 ppm files were found. Please check *_regis_deltB0_ppm.nii files.",
                    True
                ).exec_()
                return

            reference_mask_path = next(
                (
                    mask_path
                    for _, title, _, mask_path in items
                    if title.lower().startswith("reference ")
                    and mask_path
                    and os.path.isfile(mask_path)
                ),
                None,
            )

            for hz_path, title, mag_path, mask_path in items:
                display_masks = []
                for candidate in (reference_mask_path, mask_path):
                    if not candidate or not os.path.isfile(candidate):
                        continue
                    absolute_path = os.path.abspath(candidate)
                    if absolute_path not in display_masks:
                        display_masks.append(absolute_path)
                self.mri_board.show_result(
                    hz_path,
                    title,
                    mag_path if mag_path and os.path.exists(mag_path) else None,
                    save_root=self.get_result_picture_dir(),
                    mask_paths=display_masks,
                    display_gaussian_sigma=0.0,
                )

            self.cs.setCurrentIndex(0)

        self.worker.error.connect(handle_b0_error)
        self.worker.finished.connect(handle_b0_done)
        self.worker.start()

    def toggle_max(self): self.showNormal() if self.isMaximized() else self.showMaximized()
    def mousePressEvent(self, e):
        if e.y() < 60: self.dp = e.globalPos()
    def mouseMoveEvent(self, e):
        if hasattr(self, 'dp'): self.move(self.pos() + e.globalPos() - self.dp); self.dp = e.globalPos()

    def toggle_right_panel(self):
        is_ex = self.rp.width() > 100
        self.rp.setFixedWidth(68 if is_ex else 340)
        self.rl.setContentsMargins(14 if is_ex else 20, 0 if is_ex else 20, 14 if is_ex else 20, 0 if is_ex else 25)
        self.toggle_btn.setIcon(QIcon(f"Picture/{'Left_red' if is_ex else 'Right_red'}.png"))
        self.line.setVisible(not is_ex); self.panel_t.setVisible(not is_ex); self.ps.setVisible(not is_ex)
        self.top_s.setVisible(is_ex); self.bot_s.setVisible(is_ex)

if __name__ == "__main__":
    app = QApplication(sys.argv); window = PremiumStudio(); window.show(); sys.exit(app.exec_())
