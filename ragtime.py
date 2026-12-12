"""
Ragtime v6.0: analysis of SEC-SAXS series (part of the SAXSier suite).

WORKFLOW
1. Select the folder of .dat files. The frame with the highest integral ("best" frame)
   is analysed automatically and its Guinier range is applied to every frame.
2. Change qmin/qmax if needed, then "Update Ragtime".
3. Drag with the mouse on one of the two right-hand plots to choose the frames to merge.
   The selection can be moved or resized, or typed in First/Last.
4. "Extract & Average Peak" copies these frames to a new Peak-N folder and writes their average.

CONVENTIONS
- Frame numbers are those of the file names, as in SubMe: the number in {braces}, otherwise
  the last number. If they are missing or not unique, frames are numbered 1, 2, 3...
- q is in A^-1. Files in nm^-1 are converted: see "q unit in files".
- qmin/qmax are indices in the data, both included.

METHODS
- Guinier: ln I(q) = ln I(0) - (Rg^2 / 3) q^2
- MW (proteins): Vc = I(0) / integral(q.I(q) dq) ; MW = Vc^2 / Rg / 0.1231
  The upper limit of the integral is chosen in "MW up to q" (see saxs_common.mw_q_limit).
  8/Rg and log(I0/I(q)) are calculated on the best frame, and the same limit is used for
  every frame so that their MW can be compared.
- Average: each frame is divided by its own I(0), then weighted by 1/sigma^2.

OUTPUT, next to the data folder
- Ragtime-Results/ : Guinier_Analysis.png, Ragtime_Analysis.png/.svg, Ragtime_Results.txt
- Peak-N/          : copies of the frames and average-FIRST-LAST.dat (q in A^-1, I(0) = 1)
"""
import os
import shutil

from saxs_common import (
    BLUE, LIGHT_BLUE, RED, DARK_RED, NOTE_BG,
    set_role, run_standalone, read_dat, is_nm, parse_frame_number,
    guinier_fit, find_guinier_region, mw_from_vc, vc_integral,
    MW_LIMITS, LIMIT_MANUAL, mw_q_limit,
)

import numpy as np
import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.widgets import SpanSelector
from scipy.integrate import simpson

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

UNIT_AUTO, UNIT_A, UNIT_NM = "Auto", "Å⁻¹", "nm⁻¹"


class FileLoadingThread(QThread):
    """Reads every .dat file of a folder in the background."""
    loading_finished = Signal(list)

    def __init__(self, directory):
        super().__init__()
        self.directory = directory

    def run(self):
        files = []
        try:
            names = sorted(f for f in os.listdir(self.directory) if f.endswith(".dat"))
        except OSError as e:
            print(f"Cannot read {self.directory}: {e}")
            names = []
        # An average written by Ragtime is not a frame of the series
        names = [n for n in names if not n.startswith("average-")]
        for name in names:
            try:
                files.append((name, read_dat(os.path.join(self.directory, name))))
            except (OSError, ValueError) as e:
                print(f"Skipped: {e}")
        self.loading_finished.emit(files)


def average_normalized(curves):
    """
    Weighted average of curves already divided by their I(0).
    If all curves share the same q values they are used as they are,
    otherwise they are interpolated on the q values of the first one.
    Returns an (n, 3) array: q, I, error.
    """
    q = curves[0][:, 0]
    same_q = all(len(c) == len(q) and np.allclose(c[:, 0], q, rtol=1e-6, atol=0) for c in curves)
    weight_sum, value_sum = np.zeros_like(q), np.zeros_like(q)
    for c in curves:
        if same_q:
            i, err = c[:, 1], c[:, 2]
        else:
            i = np.interp(q, c[:, 0], c[:, 1], left=np.nan, right=np.nan)
            err = np.interp(q, c[:, 0], c[:, 2], left=np.nan, right=np.nan)
        ok = np.isfinite(i) & np.isfinite(err) & (err > 0)
        weight = 1 / err[ok]**2
        weight_sum[ok] += weight
        value_sum[ok] += i[ok] * weight
    ok = weight_sum > 0
    if not ok.any():
        raise ValueError("No usable point: the frames have no positive error values.")
    return np.c_[q[ok], value_sum[ok] / weight_sum[ok], 1 / np.sqrt(weight_sum[ok])]


###############################################
# Plots of one frame. Each function draws in the given figure (or part of a figure).
###############################################

def draw_form_factor(fig, r):
    ax = fig.subplots()
    ax.plot(r['q'], r['i'], c=BLUE, lw=1)
    ax.set_yscale('log')
    # A few points close to zero must not squash the curve towards the top
    positive = r['i'][r['i'] > 0]
    ax.set_ylim(np.percentile(positive, 2) / 3, positive.max() * 2)
    ax.grid(True, alpha=0.5)
    ax.set(title='Form Factor', xlabel='q (Å⁻¹)', ylabel='I(q)')


def draw_guinier(fig, r):
    fit, part = r['fit'], slice(r['fit'].imin, r['fit'].imax + 1)
    ok = r['i'][part] > 0
    q, i, err = r['q'][part][ok], r['i'][part][ok], r['err'][part][ok]
    ax, ax_res = fig.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 1]})

    ax.errorbar(q**2, np.log(i), yerr=err / i, fmt='o', ms=3, c=BLUE, label='exp.')
    ax.plot(fit.q**2, fit.ln_fit, c=DARK_RED, label='Fit', zorder=3)
    ax.set(title='Guinier', ylabel='ln I(q)')
    ax.legend(loc='upper right')
    ax.text(0.04, 0.05,
            f'Rg = {fit.rg:.2f} ± {fit.rg_err:.2f} Å\nI(0) = {fit.i0:.2e}\n'
            f'q·Rg: {fit.qmin_rg:.2f}–{fit.qmax_rg:.2f}',
            transform=ax.transAxes, ha='left', va='bottom',
            bbox=dict(boxstyle='round', fc=NOTE_BG, alpha=0.7))

    ax_res.plot(fit.q**2, fit.residuals, 'o', ms=2, c=BLUE)
    ax_res.axhline(0, c=DARK_RED, lw=1)
    ax_res.set(xlabel='q² (Å⁻²)', ylabel='Res/σ')
    ax_res.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))


def draw_kratky(fig, r):
    fit = r['fit']
    x = r['q'] * fit.rg
    y = x**2 * r['i'] / fit.i0
    ax = fig.subplots()
    ax.plot(x, y, c=RED, lw=1)
    # Globular protein: maximum 1.1 at q.Rg = sqrt(3)
    ax.axvline(np.sqrt(3), c='grey', ls='--')
    ax.axhline(1.1, c='grey', ls='--')
    # Height set by the useful part of the curve, not by the noise at high q
    useful = y[x <= 6]
    ax.set_ylim(0, np.clip(1.25 * useful.max(), 1.5, 5) if useful.size else 2)
    ax.grid(True, alpha=0.5)
    ax.set(title='Kratky', xlabel='q·Rg', ylabel='(q·Rg)²·I(q)/I(0)')


def draw_vc(fig, r):
    q, i = r['q'], r['i']
    ax = fig.subplots()
    ax_int = ax.twinx()
    line1, = ax.plot(q, q * i, c=BLUE, lw=1, label='q·I(q)')
    line2, = ax_int.plot(q, vc_integral(q, i), c=RED, label='Integral')
    ax.axvline(r['q_limit'], c=LIGHT_BLUE, ls='--')
    ax.set_ylim(bottom=0)
    ax_int.set_ylim(bottom=0)
    ax.grid(True, alpha=0.5)
    ax.set(title='Volume of Correlation', xlabel='q (Å⁻¹)', ylabel='q·I(q)')
    ax.tick_params(axis='y', labelcolor=BLUE)
    ax_int.tick_params(axis='y', labelcolor=RED)
    for a in (ax, ax_int):
        a.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
    ax_int.legend(handles=[line1, line2], loc='center right')
    ax_int.text(0.96, 0.05, f"MW (q<{r['q_limit']:.2f}): {r['mw'] / 1000:,.1f} kDa",
                transform=ax_int.transAxes, ha='right', va='bottom',
                bbox=dict(boxstyle='round', fc=NOTE_BG, alpha=0.7))


def draw_overview(fig, r):
    parts = fig.subfigures(2, 2)
    draw_form_factor(parts[0, 0], r)
    draw_guinier(parts[0, 1], r)
    draw_kratky(parts[1, 0], r)
    draw_vc(parts[1, 1], r)


# (tab name, drawing function, font size)
TABS = [
    ("Overview", draw_overview, 8),
    ("Form Factor", draw_form_factor, 11),
    ("Guinier", draw_guinier, 11),
    ("Kratky", draw_kratky, 11),
    ("Vc", draw_vc, 11),
]


###############################################
# Main window
###############################################

class SAXSAnalysisApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("JMB-Scripts: Ragtime v6.0, SEC-SAXS analysis")

        self.worker = None
        self.spans = []
        self._clear_data()
        self._build_ui()

        # Guinier_Analysis.png is saved once browsing stops, not at every frame
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(800)
        self.save_timer.timeout.connect(self._save_overview)

        screen = self.screen().availableGeometry()
        self.resize(min(1600, int(screen.width() * 0.97)), min(850, int(screen.height() * 0.92)))
        self.reset()

    def _clear_data(self):
        self.directory_path = None
        self.raw_files = []           # [(file name, data as read)]
        self.files_data = []          # [(file name, data with q in A^-1)]
        self.frames = np.array([], dtype=int)  # frame number of each file
        self.best_index = None
        self.current_index = None
        self.result = None            # everything needed to plot the current frame
        self.reference = None         # Guinier fit of the best frame
        self.q_limit = 0.3            # upper limit of the Vc integral, A^-1
        self.batch = None             # index, frame, i0, rg, mw arrays of the last Ragtime run
        self.ragtime_axes = []
        self.frame_markers = []

    @property
    def output_path(self):
        if not self.directory_path:
            return None
        path = os.path.join(os.path.dirname(self.directory_path), "Ragtime-Results")
        os.makedirs(path, exist_ok=True)
        return path

    # --- Interface ---

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)

        self.tabs = QTabWidget()
        self.canvases = []
        for name, _, _ in TABS:
            canvas = self._new_canvas()
            self.canvases.append(canvas)
            self.tabs.addTab(canvas, name)
        self.outdated = set()         # tabs to redraw when they are shown
        self.tabs.currentChanged.connect(self._draw_current_tab)

        self.ragtime_canvas = self._new_canvas()

        layout.addWidget(self.tabs, stretch=1)
        layout.addWidget(self._build_controls())
        layout.addWidget(self.ragtime_canvas, stretch=1)

    def _new_canvas(self):
        # The constrained layout is computed again each time the window is resized
        canvas = FigureCanvasQTAgg(Figure(layout='constrained'))
        canvas.setMinimumSize(250, 250)
        canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        canvas.mpl_connect('motion_notify_event', self._show_cursor)
        return canvas

    def _build_controls(self):
        panel = QFrame()
        panel.setFixedWidth(260)
        box = QVBoxLayout(panel)
        box.setContentsMargins(4, 0, 4, 0)
        box.setSpacing(5)

        def button(text, slot, role=None):
            b = QPushButton(text)
            b.clicked.connect(lambda: slot())
            return set_role(b, role) if role else b

        def entries(*labels):
            """Adds a row of 'label [entry]' pairs and returns the entries."""
            row, result = QHBoxLayout(), []
            for text in labels:
                entry = QLineEdit()
                row.addWidget(QLabel(text))
                row.addWidget(entry)
                result.append(entry)
            box.addLayout(row)
            return result

        def section(text):
            box.addSpacing(8)
            box.addWidget(QLabel(f"<b>{text}</b>"))

        # Data
        self.browse_button = button("Select Data Folder", self.browse_directory)
        box.addWidget(self.browse_button)
        self.folder_label = set_role(QLabel(), "hint")
        self.folder_label.setWordWrap(True)
        box.addWidget(self.folder_label)
        row = QHBoxLayout()
        row.addWidget(QLabel("q unit in files:"))
        self.unit_combo = QComboBox()
        self.unit_combo.addItems([UNIT_AUTO, UNIT_A, UNIT_NM])
        self.unit_combo.activated.connect(self._on_unit_changed)
        row.addWidget(self.unit_combo, stretch=1)
        box.addLayout(row)
        self.unit_label = set_role(QLabel(), "hint")
        box.addWidget(self.unit_label)

        # Current frame
        section("Frame")
        self.file_label = QLabel()
        self.file_label.setWordWrap(True)
        box.addWidget(self.file_label)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.prev_button = button("<", lambda: self.show_index(self.current_index - 1), "secondary")
        self.next_button = button(">", lambda: self.show_index(self.current_index + 1), "secondary")
        self.best_button = button("Best", self.show_best, "secondary")
        self.frame_entry = QLineEdit()
        self.frame_entry.setPlaceholderText("No.")
        self.goto_button = button("Go", self.show_typed_frame, "secondary")
        self.frame_entry.returnPressed.connect(self.show_typed_frame)
        for w in (self.prev_button, self.best_button, self.next_button,
                  self.frame_entry, self.goto_button):
            row.addWidget(w)
        box.addLayout(row)
        self.result_label = QLabel()
        box.addWidget(self.result_label)

        section("Guinier range (index)")
        self.qmin_entry, self.qmax_entry = entries("qmin", "qmax")
        self.update_button = button("Update Ragtime", self.update_reference)
        box.addWidget(self.update_button)

        row = QHBoxLayout()
        row.addWidget(QLabel("MW up to q"))
        self.limit_combo = QComboBox()
        self.limit_combo.addItems(MW_LIMITS)
        self.limit_combo.setToolTip(
            "Upper limit of the Vc integral (Å⁻¹).\n"
            "8/Rg and log(I0/I(q)) are calculated on the best frame and used for all frames.")
        self.limit_combo.activated.connect(self._on_limit_chosen)
        self.limit_entry = QLineEdit()
        self.limit_entry.setFixedWidth(54)
        self.limit_entry.setEnabled(False)
        self.limit_entry.editingFinished.connect(self._on_limit_changed)
        row.addWidget(self.limit_combo, stretch=1)
        row.addWidget(self.limit_entry)
        box.addLayout(row)

        section("Analysis range (optional)")
        self.start_entry, self.end_entry = entries("Start", "End")
        self.run_button = button("Run Ragtime", self.run_ragtime)
        box.addWidget(self.run_button)

        section("Frames to merge")
        self.first_entry, self.last_entry = entries("First", "Last")
        self.first_entry.editingFinished.connect(self._draw_selection)
        self.last_entry.editingFinished.connect(self._draw_selection)
        self.selection_label = QLabel()
        box.addWidget(self.selection_label)
        self.extract_button = button("Extract && Average Peak", self.extract_and_average)
        box.addWidget(self.extract_button)

        box.addStretch()
        row = QHBoxLayout()
        row.addWidget(button("Reset", self.reset, "secondary"))
        row.addWidget(button("Quit", self.close, "danger"))
        box.addLayout(row)
        self.coord_label = set_role(QLabel(), "hint")
        self.coord_label.setAlignment(Qt.AlignCenter)
        box.addWidget(self.coord_label)
        return panel

    def _enable_buttons(self, enabled):
        for b in (self.update_button, self.run_button, self.extract_button,
                  self.best_button, self.goto_button):
            b.setEnabled(enabled)
        i = self.current_index
        self.prev_button.setEnabled(enabled and i is not None and i > 0)
        self.next_button.setEnabled(enabled and i is not None and i < len(self.files_data) - 1)

    def _show_cursor(self, event):
        if event.inaxes:
            self.coord_label.setText(f"x = {event.xdata:.4g}   y = {event.ydata:.4g}")
        else:
            self.coord_label.setText("")

    # --- Loading ---

    def browse_directory(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Directory")
        if folder:
            self.load_directory(folder)

    def load_directory(self, folder):
        self.reset()
        self.directory_path = folder
        self.folder_label.setText(_breakable(f"Loading {os.path.basename(folder)}..."))
        self.browse_button.setEnabled(False)
        self.worker = FileLoadingThread(folder)
        self.worker.loading_finished.connect(self._on_files_loaded)
        self.worker.start()

    def _on_files_loaded(self, files):
        self.browse_button.setEnabled(True)
        if not self.directory_path:   # Reset was clicked while loading
            return
        if not files:
            self.reset()
            QMessageBox.warning(self, "No Data", "No valid .dat files could be read.")
            return

        numbers = [parse_frame_number(name) for name, _ in files]
        if None in numbers or len(set(numbers)) < len(numbers):
            numbers = list(range(1, len(files) + 1))
        order = np.argsort(numbers)
        self.raw_files = [files[k] for k in order]
        self.frames = np.array(numbers)[order]
        self.folder_label.setText(_breakable(
            f"{os.path.basename(self.directory_path)}: {len(files)} frames "
            f"({self.frames[0]}–{self.frames[-1]})"))
        self._convert_and_analyse()

    def _on_unit_changed(self):
        if self.raw_files:
            self._convert_and_analyse()

    def _convert_and_analyse(self):
        """Puts q in A^-1 according to the chosen unit, then runs the automatic analysis."""
        choice = self.unit_combo.currentText()
        self.files_data, n_converted = [], 0
        for name, raw in self.raw_files:
            data = raw.copy()
            if choice == UNIT_NM or (choice == UNIT_AUTO and is_nm(raw[:, 0])):
                data[:, 0] /= 10.0
                n_converted += 1
            self.files_data.append((name, data))
        qmax = self.files_data[0][1][-1, 0]
        origin = "from nm⁻¹" if n_converted else "not converted"
        if 0 < n_converted < len(self.files_data):
            origin = f"{n_converted} files from nm⁻¹"
        self.unit_label.setText(f"qmax = {qmax:.3f} Å⁻¹ ({origin})")

        integrals = [simpson(d[:, 1], x=d[:, 0]) for _, d in self.files_data]
        self.best_index = int(np.argmax(integrals))
        if self._auto_guinier():
            self.run_ragtime()

    # --- Analysis of one frame ---

    def _analyse(self, index, imin, imax):
        """Guinier + MW of one frame. Raises ValueError if the fit is not possible."""
        _, data = self.files_data[index]
        q, i, err = data.T
        fit = guinier_fit(q, i, err, imin, imax)
        return dict(q=q, i=i, err=err, fit=fit, q_limit=self.q_limit,
                    mw=mw_from_vc(q, i, fit.i0, fit.rg, self.q_limit))

    def _typed_range(self):
        """Guinier range typed by the user, or None (with a message) if it is not valid."""
        try:
            return int(self.qmin_entry.text()), int(self.qmax_entry.text())
        except ValueError:
            QMessageBox.warning(self, "Guinier range", "qmin and qmax must be integers.")
            return None

    def _auto_guinier(self):
        """Automatic Guinier range on the best frame, which becomes the reference."""
        data = self.files_data[self.best_index][1]
        region = find_guinier_region(data[:, 0], data[:, 1], qmax_rg_range=(0.8, 1.5))
        if region is None:
            self.current_index = self.best_index
            self._set_result(None, "No Guinier region found: type qmin and qmax")
            QMessageBox.warning(
                self, "Estimation Failed",
                "No valid Guinier region was found on the best frame.\n"
                "Check the q unit, or type qmin and qmax then click Update Ragtime.")
            return False
        self.qmin_entry.setText(str(region[0]))
        self.qmax_entry.setText(str(region[1]))
        return self._analyse_best(region[:2])

    def _analyse_best(self, guinier_range):
        try:
            self.reference = guinier_fit(*self.files_data[self.best_index][1].T, *guinier_range)
        except ValueError as e:
            QMessageBox.warning(self, "Guinier", str(e))
            return False
        self._update_limit()
        self.current_index = self.best_index
        self._set_result(self._analyse(self.best_index, *guinier_range))
        return True

    # --- Upper limit of the Vc integral ---

    def _on_limit_chosen(self):
        manual = self.limit_combo.currentText() == LIMIT_MANUAL
        self.limit_entry.setEnabled(manual)
        if manual:                    # starts from the limit used until now
            self.limit_entry.setFocus()
            self.limit_entry.selectAll()
        self._on_limit_changed()

    def _update_limit(self):
        """Sets self.q_limit from the menu, on the best frame."""
        q, i, _ = self.files_data[self.best_index][1].T
        choice = self.limit_combo.currentText()
        if choice != LIMIT_MANUAL:
            self.q_limit = mw_q_limit(choice, q, i, self.reference.i0, self.reference.rg)
        else:
            try:
                value = float(self.limit_entry.text().replace(',', '.'))
            except ValueError:
                value = self.q_limit
            # Not absurdly low, and not beyond the data
            self.q_limit = float(np.clip(value, 0.05, q[-1]))
        self.limit_entry.setText(f"{self.q_limit:.3f}")

    def _on_limit_changed(self):
        """Recalculates every MW. The Guinier fits, the frame shown and the selection do not change."""
        if self.reference is None:
            return
        self._update_limit()
        if self.result:
            r = self.result
            mw = mw_from_vc(r['q'], r['i'], r['fit'].i0, r['fit'].rg, self.q_limit)
            self._set_result(dict(r, q_limit=self.q_limit, mw=mw))
        if self.batch:
            b = self.batch
            for k in np.flatnonzero(b['rg'] > 0):
                q, i, _ = self.files_data[b['index'][k]][1].T
                b['mw'][k] = mw_from_vc(q, i, b['i0'][k], b['rg'][k], self.q_limit)
            self._show_ragtime()

    def update_reference(self):
        """Applies the typed Guinier range to the best frame, then to every frame."""
        guinier_range = self._typed_range()
        if guinier_range and self._analyse_best(guinier_range):
            self.run_ragtime()

    def show_best(self):
        """Back to the best frame, with the automatic Guinier range."""
        self._auto_guinier()

    def show_typed_frame(self):
        if not len(self.frames):
            return
        try:
            found = np.flatnonzero(self.frames == int(self.frame_entry.text()))
        except ValueError:
            found = []
        if not len(found):
            QMessageBox.warning(
                self, "Frame",
                f"Type a frame number between {self.frames[0]} and {self.frames[-1]}.")
            return
        self.show_index(int(found[0]))

    def show_index(self, index):
        if not 0 <= index < len(self.files_data):
            return
        guinier_range = self._typed_range()
        if guinier_range is None:
            return
        self.current_index = index
        try:
            self._set_result(self._analyse(index, *guinier_range))
        except ValueError as e:
            self._set_result(None, str(e))

    def _set_result(self, result, message=""):
        """Shows the analysis of the current frame everywhere."""
        self.result = result
        self._show_labels(message)
        self._enable_buttons(True)
        self.outdated = set(range(len(TABS)))
        self._draw_current_tab()
        self._draw_frame_marker()
        if result:
            self.save_timer.start()
        else:
            self.save_timer.stop()

    def _show_labels(self, message=""):
        if self.current_index is None:
            self.file_label.setText("No data")
        else:
            best = " (best)" if self.current_index == self.best_index else ""
            name = self.files_data[self.current_index][0]
            self.file_label.setText(_breakable(f"{self.frames[self.current_index]}{best}: {name}"))
        self.result_label.setWordWrap(bool(message))
        if self.result:
            fit = self.result['fit']
            self.result_label.setText(
                f"Rg: {fit.rg:.2f} ± {fit.rg_err:.2f} Å\n"
                f"I(0): {fit.i0:.3e}\n"
                f"q·Rg: {fit.qmin_rg:.2f} – {fit.qmax_rg:.2f}\n"
                f"MW: {self.result['mw'] / 1000:.1f} kDa")
        else:
            self.result_label.setText(message or "Rg:\nI(0):\nq·Rg:\nMW:")

    def _draw_tab(self, k):
        _, draw, font_size = TABS[k]
        canvas = self.canvases[k]
        with matplotlib.rc_context({'font.size': font_size}):
            canvas.figure.clear()
            if self.result:
                draw(canvas.figure, self.result)
            canvas.draw()
        self.outdated.discard(k)

    def _draw_current_tab(self, *_):
        k = self.tabs.currentIndex()
        if k in self.outdated:
            self._draw_tab(k)

    def _save_overview(self):
        self.save_timer.stop()
        if not (self.result and self.output_path):
            return
        if 0 in self.outdated:
            self._draw_tab(0)
        self.canvases[0].figure.savefig(
            os.path.join(self.output_path, "Guinier_Analysis.png"), dpi=200)

    # --- Analysis of the series ---

    def run_ragtime(self):
        """Applies the Guinier range to every frame of the analysis range."""
        guinier_range = self._typed_range()
        if guinier_range is None:
            return
        try:
            start = int(self.start_entry.text() or self.frames[0])
            end = int(self.end_entry.text() or self.frames[-1])
        except ValueError:
            QMessageBox.warning(self, "Analysis range", "Start and End must be integers.")
            return
        indices = np.flatnonzero((self.frames >= start) & (self.frames <= end))
        if not len(indices):
            QMessageBox.warning(
                self, "Analysis range",
                f"No frame between {start} and {end} "
                f"(data: {self.frames[0]}–{self.frames[-1]}).")
            return

        i0, rg, mw = np.zeros((3, len(indices)))      # 0 = no valid Guinier fit
        for k, index in enumerate(indices):
            try:
                r = self._analyse(index, *guinier_range)
            except ValueError:
                continue
            i0[k], rg[k], mw[k] = r['fit'].i0, r['fit'].rg, r['mw']
        if not i0.any():
            QMessageBox.warning(self, "Ragtime", "No Guinier fit was possible in this range.")
            return
        self.batch = dict(index=indices, frame=self.frames[indices], i0=i0, rg=rg, mw=mw)
        self._show_ragtime()

    def _show_ragtime(self):
        """Draws and saves the results of the series."""
        self._draw_ragtime()
        self._save_ragtime()
        # After saving: the fast-drawing mode of the selectors does not support SVG export
        self.spans = [self._new_span(ax) for ax in self.ragtime_axes]
        self._draw_selection()

    def _draw_ragtime(self):
        for span in self.spans:
            span.disconnect_events()
        self.spans, self.ragtime_axes, self.frame_markers = [], [], []

        b, fig = self.batch, self.ragtime_canvas.figure
        fig.clear()
        with matplotlib.rc_context({'font.size': 9}):
            axes = fig.subplots(2, 1, sharex=True)
            rg_ref = self.reference.rg
            q, i, _ = self.files_data[self.best_index][1].T
            mw_ref = mw_from_vc(q, i, self.reference.i0, rg_ref, self.q_limit)
            for ax, name, unit, values, reference in (
                    (axes[0], 'Rg', 'Å', b['rg'], rg_ref),
                    (axes[1], 'MW', 'kDa', b['mw'] / 1000, mw_ref / 1000)):
                ax.plot(b['frame'], b['i0'], c=DARK_RED)
                ax.set_title(f"I(0) and {name} vs frame")
                ax.set_ylabel('I(0)', color=DARK_RED)
                ax.tick_params(axis='y', labelcolor=DARK_RED)
                twin = ax.twinx()
                fitted = values > 0
                twin.plot(b['frame'][fitted], values[fitted], '.', ms=4, c=BLUE)
                twin.set_ylabel(f"{name} ({unit})", color=BLUE)
                twin.tick_params(axis='y', labelcolor=BLUE)
                if reference > 0:     # +/- 20 % around the best frame
                    twin.axhline(reference, c='grey', ls='--')
                    twin.set_ylim(0.8 * reference, 1.2 * reference)
                self.ragtime_axes.append(twin)
            axes[1].set_xlabel('Frame')
            axes[1].set_xlim(b['frame'][0] - 1, b['frame'][-1] + 1)
        self._draw_frame_marker()

    def _draw_frame_marker(self):
        """Vertical line on the frame shown on the left."""
        for line in self.frame_markers:
            line.remove()
        self.frame_markers = []
        if self.current_index is not None:
            x = self.frames[self.current_index]
            for ax in self.ragtime_axes:
                low, high = ax.get_xlim()
                if low <= x <= high:
                    self.frame_markers.append(ax.axvline(x, c='grey', ls=':', lw=1.5))
        self.ragtime_canvas.draw_idle()

    def _save_ragtime(self):
        if not self.output_path:
            return
        fig, b = self.ragtime_canvas.figure, self.batch
        fig.savefig(os.path.join(self.output_path, "Ragtime_Analysis.png"), dpi=200)
        fig.savefig(os.path.join(self.output_path, "Ragtime_Analysis.svg"))
        np.savetxt(os.path.join(self.output_path, "Ragtime_Results.txt"),
                   np.c_[b['frame'], b['i0'], b['rg'], b['mw']],
                   header=f"Frame\tI(0)\tRg\tMW(Da;q<{self.q_limit:.3f})", fmt="%.4e")

    # --- Selection of the frames to merge ---

    def _new_span(self, ax):
        span = SpanSelector(
            ax, self._on_drag_end, 'horizontal', useblit=True, interactive=True,
            drag_from_anywhere=True, onmove_callback=self._on_drag,
            props=dict(facecolor='#2e9e5b', alpha=0.2),
            handle_props=dict(color='#2e9e5b'))
        span.set_visible(False)
        return span

    def _on_drag(self, low, high):
        """While dragging: the frame numbers follow the mouse."""
        inside = self.frames[(self.frames >= low) & (self.frames <= high)]
        if len(inside):
            self.first_entry.setText(str(inside[0]))
            self.last_entry.setText(str(inside[-1]))
            self._describe_selection()

    def _on_drag_end(self, low, high):
        self._on_drag(low, high)
        self._draw_selection()        # snaps to whole frames, on both plots

    def _selection(self):
        """(first, last) from the two entries, or None."""
        try:
            first, last = int(self.first_entry.text()), int(self.last_entry.text())
        except ValueError:
            return None
        return (first, last) if first <= last else None

    def _draw_selection(self):
        selected = self._selection()
        for span in self.spans:
            if selected:
                span.extents = (selected[0] - 0.4, selected[1] + 0.4)
            span.set_visible(selected is not None)
        self._describe_selection()
        self.ragtime_canvas.draw_idle()

    def _describe_selection(self):
        """Number of selected frames, with their mean Rg and MW."""
        selected = self._selection()
        if not selected:
            self.selection_label.setText("Drag on a right-hand plot to select")
            return
        n = np.count_nonzero((self.frames >= selected[0]) & (self.frames <= selected[1]))
        text = f"{n} frame(s)"
        if self.batch:
            b = self.batch
            m = (b['frame'] >= selected[0]) & (b['frame'] <= selected[1]) & (b['rg'] > 0)
            if m.any():
                text += (f"\nRg {b['rg'][m].mean():.2f} ± {b['rg'][m].std():.2f} Å"
                         f"\nMW {b['mw'][m].mean() / 1000:.1f} ± {b['mw'][m].std() / 1000:.1f} kDa")
        self.selection_label.setText(text)

    def extract_and_average(self):
        """Copies the selected frames to a new Peak-N folder and writes their average."""
        selected = self._selection()
        if not selected:
            QMessageBox.warning(self, "Frames to merge",
                                "Select frames on a right-hand plot, or type First and Last.")
            return
        guinier_range = self._typed_range()
        if guinier_range is None:
            return
        first, last = selected
        indices = np.flatnonzero((self.frames >= first) & (self.frames <= last))

        # Every frame is divided by its own I(0); a frame without I(0) cannot be averaged
        curves, rejected = [], []
        for index in indices:
            data = self.files_data[index][1].copy()
            try:
                data[:, 1:] /= self._analyse(index, *guinier_range)['fit'].i0
                curves.append(data)
            except ValueError:
                rejected.append(str(self.frames[index]))
        if not curves:
            QMessageBox.warning(self, "Frames to merge",
                                f"No frame with a valid Guinier fit between {first} and {last}.")
            return

        try:
            average = average_normalized(curves)
            parent, n = os.path.dirname(self.directory_path), 1
            while os.path.exists(os.path.join(parent, f"Peak-{n}")):
                n += 1
            folder = os.path.join(parent, f"Peak-{n}")
            os.makedirs(folder)
            for index in indices:
                name = self.files_data[index][0]
                shutil.copy2(os.path.join(self.directory_path, name), os.path.join(folder, name))
            np.savetxt(os.path.join(folder, f"average-{first}-{last}.dat"), average, fmt="%.6e",
                       header="q(A^-1)\tI(q)/I(0)\tError", comments="# ")
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Extract & Average", str(e))
            return

        message = f"{len(curves)} frames averaged:\nPeak-{n}/average-{first}-{last}.dat"
        if rejected:
            message += f"\n\nCopied but not averaged (no valid Guinier fit): {', '.join(rejected)}"
        QMessageBox.information(self, "Extract & Average", message)

    # --- Reset and close ---

    def reset(self):
        if self.save_timer.isActive():
            self._save_overview()
        for span in self.spans:
            span.disconnect_events()
        self.spans = []
        self._clear_data()
        for entry in (self.qmin_entry, self.qmax_entry, self.start_entry, self.end_entry,
                      self.first_entry, self.last_entry, self.frame_entry):
            entry.clear()
        if self.limit_combo.currentText() != LIMIT_MANUAL:
            self.limit_entry.clear()
        self.folder_label.setText("No folder selected")
        self.unit_label.setText("")
        self._describe_selection()
        self._show_labels()
        self._enable_buttons(False)
        self.outdated = set(range(len(TABS)))
        self._draw_current_tab()
        self.ragtime_canvas.figure.clear()
        self.ragtime_canvas.draw_idle()

    def closeEvent(self, event):
        if self.save_timer.isActive():
            self._save_overview()
        super().closeEvent(event)


def _breakable(text):
    """Lets Qt wrap long file names after each underscore."""
    return text.replace('_', '_​')


if __name__ == "__main__":
    run_standalone(SAXSAnalysisApp)
