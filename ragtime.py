"""
Ragtime v6.2: analysis of SEC-SAXS series (part of the SAXSier suite).

WORKFLOW
1. Select the folder of .dat files. The frame with the highest integral ("best" frame)
   is analysed automatically and its Guinier range is applied to every frame.
2. Change qmin/qmax if needed, then "Update Ragtime".
3. The strip above the right-hand plots shows I(0) of the whole series. Its two grey bars set
   the frames shown below (zoom): drag them, or click on the strip to move the zoom there.
4. Drag the two green bars to choose the frames to merge, or type First/Last.
   A click on a plot, away from the bars, shows that frame on the left.
   The "Selection" tab shows these frames as SAXSting does (curves divided by I(0), Guinier,
   Kratky, Vc integral), coloured from the first frame (dark blue) to the last (orange): a drift
   along the peak shows as a gradient.
5. "Extract & Average Peak" writes the average of these frames, with a copy of the frames.
   "Open in Sexier" then opens this average in Sexier.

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

OUTPUT, in SAXSier/<subtraction>/2-Ragtime/ (see saxs_common, "Output folders"); data that do not
come from SubMe get SAXSier/<name of the data folder>/2-Ragtime/
- report/             : Guinier_Analysis.png, Ragtime_Analysis.png/.svg, Ragtime_Results.txt,
                        parameters.txt
- Peak-FIRST-LAST/    : average-FIRST-LAST.dat (q in A^-1, I(0) = 1), frames/ (copies of the
                        frames), report/: parameters.txt, Ragtime_Analysis.png (with the bars of
                        the selection), Selection.png/.svg. The same frames again replace this folder.
The plots of report/ are saved again each time the zoom or the selection changes.
"""
import os
import shutil

from saxs_common import (
    BLUE, DARK_RED, UNITS, set_role, run_standalone, convert_unit, FileLoadingThread,
    sort_frames, breakable, RAGTIME, step_folder, report_folder, write_parameters, open_window,
    guinier_fit, find_guinier_region, mw_from_vc, average_normalized,
)
from saxs_plots import PlotTabs, MwLimitRow, new_canvas, cursor_text, TABS
from saxsting import Curve, draw_overview as draw_comparison

import numpy as np
import matplotlib
from matplotlib.figure import Figure
from scipy.integrate import simpson

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)


###############################################
# Frames to merge, compared as in SAXSting
###############################################

class FrameCurve(Curve):
    """One frame, with the Guinier fit and MW limit of Ragtime, drawn by the SAXSting functions."""

    def __init__(self, name, data, fit, limit, color):
        self.path = self.name = name
        self.q, self.i, self.err = data.T
        self.fit, self.limit, self.color = fit, limit, color
        self.checked = True
        self.mw = mw_from_vc(self.q, self.i, fit.i0, fit.rg, limit)


def draw_selection(fig, r):
    """The frames to merge: curves / I(0), Guinier, Kratky and Vc integral, coloured by frame."""
    selection = r.get('selection')
    if not selection or not selection['curves']:
        ax = fig.subplots()
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Select the frames to merge with the green bars",
                ha='center', va='center', transform=ax.transAxes)
        return
    # The most intense frames are drawn last, above the noisy ones of the edges of the peak
    curves = sorted(selection['curves'], key=lambda c: c.fit.i0)
    draw_comparison(fig, dict(curves=curves, selected=None, normalized=True,
                              log_q=False, legend=False))
    first, last = selection['frames']
    title = f"Frames {first} (dark blue) to {last} (orange): {len(selection['curves'])} curves"
    if selection['rejected']:
        title += f" (without Guinier fit: {', '.join(selection['rejected'])})"
    fig.suptitle(title)


RAGTIME_TABS = TABS + [("Selection", draw_selection, 9)]

# Dark blue -> purple -> orange: no green nor pale yellow, readable by colour-blind people
FRAME_COLORS = matplotlib.colors.ListedColormap(matplotlib.colormaps['plasma'](np.linspace(0, 0.8, 256)))


###############################################
# Main window
###############################################

class SAXSAnalysisApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("JMB-Scripts: Ragtime v6.2, SEC-SAXS analysis")

        self.worker = None
        self._clear_data()
        self._build_ui()

        # The plots of the series are saved once the zoom stops changing
        self.series_save_timer = QTimer(self)
        self.series_save_timer.setSingleShot(True)
        self.series_save_timer.setInterval(800)
        self.series_save_timer.timeout.connect(self._save_ragtime)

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
        self.batch = None             # index, frame, i0, rg, mw arrays of the last Ragtime run
        self.average_path = None      # last average written, for "Open in Sexier"
        self.view = None              # (first, last) frames shown on the right-hand plots
        self.ragtime_axes = []        # Rg and MW axes, which share the frame axis
        self.main_axes = []           # I(0) axes behind them, where the bars are drawn
        self.strip_ax = None          # I(0) of the whole series, with the zoom bars
        self.frame_markers = []
        self.bars = {}                # vertical bars: 'first', 'last' (green), 'low', 'high' (grey)
        self.shades = []              # shaded areas drawn with the bars
        self.drag = None              # bar being dragged, or the position of a click
        self.compared = None          # frames to merge as curves, for the Selection tab

    @property
    def series_folder(self):
        """SAXSier/<subtraction>/2-Ragtime (SAXSier/<name of the data folder>/2-Ragtime outside SAXSier)."""
        if not self.directory_path:
            return None
        folder = os.path.normpath(self.directory_path)
        return step_folder(folder, RAGTIME, series=os.path.basename(folder))

    @property
    def output_path(self):
        """report/ of the series folder (created)."""
        return report_folder(self.series_folder) if self.directory_path else None

    # --- Interface ---

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)

        self.tabs = PlotTabs(self._show_cursor, RAGTIME_TABS)
        self.ragtime_canvas = new_canvas(self._on_motion)
        self.ragtime_canvas.mpl_connect('button_press_event', self._on_press)
        self.ragtime_canvas.mpl_connect('button_release_event', self._on_release)

        layout.addWidget(self.tabs, stretch=1)
        layout.addWidget(self._build_controls())
        layout.addWidget(self.ragtime_canvas, stretch=1)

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
        self.unit_combo.addItems(UNITS)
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

        self.limit = MwLimitRow()
        self.limit.setToolTip("8/Rg and log(I0/I(q)) are calculated on the best frame and used for all frames.")
        self.limit.changed.connect(self._on_limit_changed)
        box.addWidget(self.limit)

        section("Frames to merge")
        self.first_entry, self.last_entry = entries("First", "Last")
        self.first_entry.editingFinished.connect(self._draw_selection)
        self.last_entry.editingFinished.connect(self._draw_selection)
        self.selection_label = QLabel()
        box.addWidget(self.selection_label)
        help_label = set_role(QLabel("Drag the green bars to select. The grey bars of the strip "
                                     "above set the zoom. A click on a point shows its frame."), "hint")
        help_label.setWordWrap(True)
        box.addWidget(help_label)
        self.extract_button = button("Extract && Average Peak", self.extract_and_average)
        box.addWidget(self.extract_button)
        self.saved_label = set_role(QLabel(), "hint")
        self.saved_label.setWordWrap(True)
        box.addWidget(self.saved_label)
        self.sexier_button = button("Open in Sexier", self._open_in_sexier, "secondary")
        self.sexier_button.setToolTip("Opens the last average in Sexier")
        box.addWidget(self.sexier_button)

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
        for b in (self.update_button, self.extract_button,
                  self.best_button, self.goto_button):
            b.setEnabled(enabled)
        self.sexier_button.setEnabled(enabled and self.average_path is not None)
        i = self.current_index
        self.prev_button.setEnabled(enabled and i is not None and i > 0)
        self.next_button.setEnabled(enabled and i is not None and i < len(self.files_data) - 1)

    def _show_cursor(self, event):
        self.coord_label.setText(cursor_text(event))

    # --- Loading ---

    def browse_directory(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Directory")
        if folder:
            self.load_directory(folder)

    def load_directory(self, folder):
        self.reset()
        self.directory_path = folder
        self.folder_label.setText(breakable(f"Loading {os.path.basename(folder)}..."))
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

        self.raw_files, self.frames = sort_frames(files)
        self.folder_label.setText(breakable(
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
            data, converted = convert_unit(raw, choice)
            n_converted += converted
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
        return dict(q=q, i=i, err=err, fit=fit, q_limit=self.limit.value,
                    mw=mw_from_vc(q, i, fit.i0, fit.rg, self.limit.value))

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

    def _update_limit(self):
        q, i, _ = self.files_data[self.best_index][1].T
        self.limit.update_value(q, i, self.reference)

    def _on_limit_changed(self):
        """Recalculates every MW. The Guinier fits, the frame shown and the selection do not change."""
        if self.reference is None:
            return
        self._update_limit()
        if self.result:
            r = self.result
            mw = mw_from_vc(r['q'], r['i'], r['fit'].i0, r['fit'].rg, self.limit.value)
            self._set_result(dict(r, q_limit=self.limit.value, mw=mw))
        if self.batch:
            b = self.batch
            for k in np.flatnonzero(b['rg'] > 0):
                q, i, _ = self.files_data[b['index'][k]][1].T
                b['mw'][k] = mw_from_vc(q, i, b['i0'][k], b['rg'][k], self.limit.value)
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
        self.tabs.show_result(self._with_selection(result))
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
            self.file_label.setText(breakable(f"{self.frames[self.current_index]}{best}: {name}"))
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

    def _save_overview(self):
        self.save_timer.stop()
        if self.result and self.output_path:
            self.tabs.save_overview(os.path.join(self.output_path, "Guinier_Analysis.png"))

    # --- Analysis of the series ---

    def run_ragtime(self):
        """Applies the Guinier range to every frame."""
        guinier_range = self._typed_range()
        if guinier_range is None:
            return
        indices = np.arange(len(self.files_data))
        i0, rg, mw = np.zeros((3, len(indices)))      # 0 = no valid Guinier fit
        for k, index in enumerate(indices):
            try:
                r = self._analyse(index, *guinier_range)
            except ValueError:
                continue
            i0[k], rg[k], mw[k] = r['fit'].i0, r['fit'].rg, r['mw']
        if not i0.any():
            QMessageBox.warning(self, "Ragtime", "No Guinier fit was possible.")
            return
        self.batch = dict(index=indices, frame=self.frames[indices], i0=i0, rg=rg, mw=mw)
        if self.view is None:
            self.view = self._peak_view()
        if self._selection() is None:
            first, last = self._peak_top()
            self.first_entry.setText(str(first))
            self.last_entry.setText(str(last))
        self._show_ragtime()

    def _peak_frames(self, fraction):
        """First and last frames around the highest I(0) where I(0) stays above this fraction of it."""
        b = self.batch
        top = int(np.argmax(b['i0']))
        above = b['i0'] >= fraction * b['i0'][top]
        low = high = top
        while low > 0 and above[low - 1]:
            low -= 1
        while high < len(above) - 1 and above[high + 1]:
            high += 1
        return b['frame'][low], b['frame'][high]

    def _peak_view(self):
        """Zoom shown at first: the peak, with as much again on each side."""
        low, high = self._peak_frames(0.1)
        width = max(high - low, 10)
        frames = self.batch['frame']
        return max(low - width, frames[0]), min(high + width, frames[-1])

    def _peak_top(self):
        """Selection proposed at first: the top of the peak, where I(0) is above half its maximum."""
        return self._peak_frames(0.5)

    def _show_ragtime(self):
        """Draws and saves the results of the series."""
        self._draw_ragtime()
        self._describe_selection()
        self._show_selection_tab()
        self._save_ragtime()

    def _shown(self):
        """Mask of the frames inside the zoom."""
        frames = self.batch['frame']
        return (frames >= self.view[0]) & (frames <= self.view[1])

    def _draw_ragtime(self):
        self.ragtime_axes, self.frame_markers, self.bars, self.shades = [], [], {}, []
        self.main_axes = []
        b, fig = self.batch, self.ragtime_canvas.figure
        fig.clear()
        shown = self._shown()
        with matplotlib.rc_context({'font.size': 9}):
            grid = fig.add_gridspec(3, 1, height_ratios=[1.2, 4, 4])
            top = fig.add_subplot(grid[1])
            axes = self.main_axes = [top, fig.add_subplot(grid[2], sharex=top)]
            rg_ref = self.reference.rg
            q, i, _ = self.files_data[self.best_index][1].T
            mw_ref = mw_from_vc(q, i, self.reference.i0, rg_ref, self.limit.value)
            i0_max = b['i0'][shown].max() if shown.any() else b['i0'].max()
            for ax, name, unit, values, reference in (
                    (axes[0], 'Rg', 'Å', b['rg'], rg_ref),
                    (axes[1], 'MW', 'kDa', b['mw'] / 1000, mw_ref / 1000)):
                ax.plot(b['frame'], b['i0'], c=DARK_RED)
                ax.set_title(f"I(0) and {name} vs frame")
                ax.set_ylabel('I(0)', color=DARK_RED)
                ax.tick_params(axis='y', labelcolor=DARK_RED)
                ax.set_ylim(min(0, b['i0'][shown].min() if shown.any() else 0), 1.08 * i0_max)
                twin = ax.twinx()
                fitted = values > 0
                twin.plot(b['frame'][fitted], values[fitted], '.', ms=4, c=BLUE)
                twin.set_ylabel(f"{name} ({unit})", color=BLUE)
                twin.tick_params(axis='y', labelcolor=BLUE)
                if reference > 0:     # +/- 20 % around the best frame
                    twin.axhline(reference, c='grey', ls='--')
                    twin.set_ylim(0.8 * reference, 1.2 * reference)
                self.ragtime_axes.append(twin)
            top.tick_params(labelbottom=False)
            axes[1].set_xlabel('Frame')
            axes[1].set_xlim(self.view[0] - 0.5, self.view[1] + 0.5)

            # Whole series, with the zoom
            strip = self.strip_ax = fig.add_subplot(grid[0])
            strip.plot(b['frame'], b['i0'], c=DARK_RED, lw=0.8)
            strip.set_xlim(b['frame'][0] - 1, b['frame'][-1] + 1)
            strip.set_yticks([])
            strip.set_title('Whole series: the grey bars set the zoom', fontsize='medium')
        self._draw_bars()
        self._draw_frame_marker()

    # --- Bars: frames to merge (green) and zoom (grey) ---

    BAR_STYLE = {'first': dict(c='#2e9e5b', lw=2), 'last': dict(c='#2e9e5b', lw=2),
                 'low': dict(c='#555555', lw=2), 'high': dict(c='#555555', lw=2)}

    def _bar_positions(self):
        """x of each bar. The green bars are on the edges of the frames selected."""
        positions = {'low': self.view[0] - 0.5, 'high': self.view[1] + 0.5}
        selected = self._selection()
        if selected:
            positions.update(first=selected[0] - 0.5, last=selected[1] + 0.5)
        return positions

    def _draw_bars(self):
        """Draws the bars and the shaded areas again at their positions."""
        if self.strip_ax is None:
            return
        for artist in [line for lines in self.bars.values() for line in lines] + self.shades:
            artist.remove()
        self.bars, self.shades = {}, []
        positions = self._bar_positions()
        main_axes = self.main_axes
        for name, x in positions.items():
            places = [self.strip_ax] if name in ('low', 'high') else main_axes + [self.strip_ax]
            self.bars[name] = [ax.axvline(x, zorder=5, **self.BAR_STYLE[name],
                                          alpha=1 if ax is not self.strip_ax else 0.6)
                               for ax in places]
        if 'first' in positions:
            for ax in main_axes + [self.strip_ax]:
                self.shades.append(ax.axvspan(positions['first'], positions['last'],
                                              color='#2e9e5b', alpha=0.15, lw=0))
        # Outside the zoom, the strip is greyed
        frames = self.batch['frame']
        self.shades.append(self.strip_ax.axvspan(frames[0] - 1, positions['low'], color='grey', alpha=0.3, lw=0))
        self.shades.append(self.strip_ax.axvspan(positions['high'], frames[-1] + 1, color='grey', alpha=0.3, lw=0))
        self.ragtime_canvas.draw_idle()

    def _area(self, event):
        """'strip', 'main' or None: where the mouse is."""
        if event.inaxes is None or self.strip_ax is None:
            return None
        return 'strip' if event.inaxes is self.strip_ax else 'main'

    def _bar_near(self, event):
        """Name of the bar within a few pixels of the mouse, or None."""
        area = self._area(event)
        if area is None:
            return None
        names = ('low', 'high') if area == 'strip' else ('first', 'last')
        ax = event.inaxes
        best, distance = None, 8.0             # pixels
        for name in names:
            if name in self.bars:
                x = self.bars[name][0].get_xdata()[0]
                d = abs(ax.transData.transform((x, 0))[0] - event.x)
                if d < distance:
                    best, distance = name, d
        return best

    def _snap(self, x):
        """Frame of the series nearest to x."""
        frames = self.batch['frame']
        return int(frames[np.argmin(np.abs(frames - x))])

    def _on_press(self, event):
        if event.button != 1 or self._area(event) is None or self.batch is None:
            return
        self.drag = dict(bar=self._bar_near(event), x=event.x, y=event.y, moved=False)

    def _on_motion(self, event):
        self._show_cursor(event)
        if self.drag is None:
            near = self._bar_near(event) if self.batch is not None else None
            if near:
                self.ragtime_canvas.setCursor(Qt.SizeHorCursor)
            else:
                self.ragtime_canvas.unsetCursor()
            return
        if abs(event.x - self.drag['x']) + abs(event.y - self.drag['y']) > 3:
            self.drag['moved'] = True
        bar = self.drag['bar']
        if bar is None or event.xdata is None or not self.drag['moved']:
            return
        if self._area(event) is None:
            return
        frame = self._snap(event.xdata)
        if bar in ('first', 'last'):
            first, last = self._selection() or (frame, frame)
            first, last = (frame, last) if bar == 'first' else (first, frame)
            if first > last:                     # the bars crossed
                first, last = last, first
                self.drag['bar'] = 'last' if bar == 'first' else 'first'
            self.first_entry.setText(str(first))
            self.last_entry.setText(str(last))
            self._describe_selection()
        else:
            low, high = self.view
            low, high = (frame, high) if bar == 'low' else (low, frame)
            if low > high:
                low, high = high, low
                self.drag['bar'] = 'high' if bar == 'low' else 'low'
            self.view = (low, high)
        self._draw_bars()

    def _on_release(self, event):
        drag, self.drag = self.drag, None
        if drag is None:
            return
        if drag['bar'] in ('low', 'high') and drag['moved']:
            self._apply_zoom()
        elif drag['bar'] in ('first', 'last') and drag['moved']:
            self._show_selection_tab()
            self.series_save_timer.start()     # the saved plots show the new bars
        elif not drag['moved'] and event.xdata is not None:
            if self._area(event) == 'main':
                # A click away from the bars shows this frame
                found = np.flatnonzero(self.frames == self._snap(event.xdata))
                if len(found):
                    self.show_index(int(found[0]))
            elif self._area(event) == 'strip' and drag['bar'] is None:
                # A click on the strip moves the zoom there, with the same width
                half = (self.view[1] - self.view[0]) / 2
                frames = self.batch['frame']
                centre = min(max(event.xdata, frames[0] + half), frames[-1] - half)
                self.view = (self._snap(centre - half), self._snap(centre + half))
                self._apply_zoom()

    def _apply_zoom(self):
        """Draws the plots for the new zoom; they are saved when it stops changing."""
        self._draw_ragtime()
        self.series_save_timer.start()

    def _draw_frame_marker(self):
        """Vertical line on the frame shown on the left."""
        for line in self.frame_markers:
            line.remove()
        self.frame_markers = []
        if self.current_index is not None and self.strip_ax is not None:
            x = self.frames[self.current_index]
            for ax in self.ragtime_axes + [self.strip_ax]:
                low, high = ax.get_xlim()
                if low <= x <= high:
                    self.frame_markers.append(ax.axvline(x, c='grey', ls=':', lw=1.5))
        self.ragtime_canvas.draw_idle()

    def _save_ragtime(self):
        self.series_save_timer.stop()
        if not self.output_path or self.batch is None:
            return
        fig, b = self.ragtime_canvas.figure, self.batch
        fig.savefig(os.path.join(self.output_path, "Ragtime_Analysis.png"), dpi=200)
        fig.savefig(os.path.join(self.output_path, "Ragtime_Analysis.svg"))
        np.savetxt(os.path.join(self.output_path, "Ragtime_Results.txt"),
                   np.c_[b['frame'], b['i0'], b['rg'], b['mw']],
                   header=f"Frame\tI(0)\tRg\tMW(Da;q<{self.limit.value:.3f})", fmt="%.4e")
        write_parameters(self.series_folder, "Ragtime v6.2", self._parameters())

    def _parameters(self):
        ref = self.reference
        rows = [("Input", self.directory_path),
                ("Frames", f"{self.frames[0]}-{self.frames[-1]}"),
                ("Best frame", self.frames[self.best_index])]
        if ref:
            rows += [("Guinier range (indices)", f"{ref.imin}-{ref.imax}"),
                     ("Guinier q range (A^-1)", f"{ref.q[0]:.4f}-{ref.q[-1]:.4f}")]
        return rows + [("MW up to q", f"{self.limit.value:.3f} ({self.limit.combo.currentText()})")]

    # --- Selection of the frames to merge ---

    def _with_selection(self, result):
        """Result of the frame shown, with the frames to merge for the Selection tab."""
        return dict(result, selection=self._compared()) if result else None

    def _compared(self):
        """The frames to merge as curves, calculated again only when something changed."""
        selected, guinier_range = self._selection(), self._quiet_range()
        key = (selected, guinier_range, self.limit.value)
        if self.compared and self.compared['key'] == key:
            return self.compared
        self.compared = dict(key=key, curves=[], rejected=[], frames=selected,
                             cmap=FRAME_COLORS)
        if selected is None or guinier_range is None or not self.files_data:
            return self.compared
        indices = np.flatnonzero((self.frames >= selected[0]) & (self.frames <= selected[1]))
        cmap, span = self.compared['cmap'], max(selected[1] - selected[0], 1)
        for index in indices:
            frame = self.frames[index]
            name, data = self.files_data[index]
            try:
                fit = guinier_fit(*data.T, *guinier_range)
            except ValueError:
                self.compared['rejected'].append(str(frame))
                continue
            color = matplotlib.colors.to_hex(cmap((frame - selected[0]) / span))
            self.compared['curves'].append(FrameCurve(name, data, fit, self.limit.value, color))
        return self.compared

    def _quiet_range(self):
        """Typed Guinier range, or None without a message."""
        try:
            return int(self.qmin_entry.text()), int(self.qmax_entry.text())
        except ValueError:
            return None

    def _show_selection_tab(self):
        """Draws the Selection tab again (and the other tabs when they are shown)."""
        self.tabs.show_result(self._with_selection(self.result))

    def _selection(self):
        """(first, last) from the two entries, or None."""
        try:
            first, last = int(self.first_entry.text()), int(self.last_entry.text())
        except ValueError:
            return None
        return (first, last) if first <= last else None

    def _draw_selection(self):
        self._describe_selection()
        if self.batch is not None:
            self._draw_bars()
            self.series_save_timer.start()
        self._show_selection_tab()

    def _describe_selection(self):
        """Number of selected frames, with their mean Rg and MW."""
        selected = self._selection()
        if not selected:
            self.selection_label.setText("Type First and Last")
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
        """Writes the average of the selected frames in Peak-FIRST-LAST, with a copy of the frames."""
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
            folder = os.path.join(self.series_folder, f"Peak-{first}-{last}")
            frames_folder = os.path.join(folder, "frames")
            if os.path.isdir(frames_folder):      # the same frames again: the folder is replaced
                shutil.rmtree(frames_folder)
            os.makedirs(frames_folder)
            for index in indices:
                name = self.files_data[index][0]
                shutil.copy2(os.path.join(self.directory_path, name), os.path.join(frames_folder, name))
            path = os.path.join(folder, f"average-{first}-{last}.dat")
            np.savetxt(path, average, fmt="%.6e", header="q(A^-1)\tI(q)/I(0)\tError", comments="# ")
            write_parameters(folder, "Ragtime v6.2", self._parameters() + [
                ("Frames averaged", f"{first}-{last}"),
                ("Guinier range used to divide by I(0)", f"{guinier_range[0]}-{guinier_range[1]}"),
                ("Not averaged (no valid Guinier fit)", ", ".join(rejected) or "none")])
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Extract & Average", str(e))
            return

        # The plots of the series, with the bars of this selection, and the frames averaged
        self._save_ragtime()
        try:
            report = report_folder(folder)
            self.ragtime_canvas.figure.savefig(os.path.join(report, "Ragtime_Analysis.png"), dpi=200)
            fig = Figure(figsize=(10, 8), layout='constrained')
            with matplotlib.rc_context({'font.size': 9}):
                draw_selection(fig, dict(selection=self._compared()))
                fig.savefig(os.path.join(report, "Selection.png"), dpi=200)
                fig.savefig(os.path.join(report, "Selection.svg"))
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Extract & Average", str(e))

        self.average_path = path
        self.sexier_button.setEnabled(True)
        relative = os.path.relpath(path, os.path.dirname(os.path.dirname(self.series_folder)))
        self.saved_label.setText(breakable(f"{len(curves)} frames averaged: SAXSier/{relative}"))
        if rejected:
            QMessageBox.information(self, "Extract & Average",
                                    f"Copied but not averaged (no valid Guinier fit): {', '.join(rejected)}")

    def _open_in_sexier(self):
        from sexier import MainWindow
        open_window(MainWindow).load_file(self.average_path)

    # --- Reset and close ---

    def reset(self):
        if self.save_timer.isActive():
            self._save_overview()
        if self.series_save_timer.isActive():
            self._save_ragtime()
        self._clear_data()
        for entry in (self.qmin_entry, self.qmax_entry,
                      self.first_entry, self.last_entry, self.frame_entry):
            entry.clear()
        self.limit.clear()
        self.folder_label.setText("No folder selected")
        self.unit_label.setText("")
        self.saved_label.setText("")
        self._describe_selection()
        self._show_labels()
        self._enable_buttons(False)
        self.tabs.show_result(None)
        self.ragtime_canvas.figure.clear()
        self.ragtime_canvas.draw_idle()

    def closeEvent(self, event):
        if self.save_timer.isActive():
            self._save_overview()
        if self.series_save_timer.isActive():
            self._save_ragtime()
        super().closeEvent(event)


if __name__ == "__main__":
    run_standalone(SAXSAnalysisApp)
