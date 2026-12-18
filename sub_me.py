"""
SubMe v5.0: buffer subtraction for a SEC-SAXS series (part of the SAXSier suite).

WORKFLOW
1. Select the folder of .dat files. The peak is detected and the buffer zones are placed
   automatically; the result of the subtraction is shown immediately. Nothing is saved yet.
2. Choose the method with the tabs:
   - "Average"  : the mean of one buffer zone is subtracted from all the frames.
   - "Auto BL"  : linear baseline between two zones found automatically around the peak.
   - "Manual BL": linear baseline between two zones that you choose.
3. In "Average" and "Manual BL", change a zone on the upper plot: drag one of its edges, or
   drag its middle to move it. The frame numbers can also be typed, or changed with the arrows.
   Each tab keeps its own zones, which are first those of "Auto BL".
4. "Subtract & Save" writes the subtracted files. "Open in Ragtime" then opens them in Ragtime.

PLOTS, laid out as in Ragtime
- Left: the mean of the top of the peak after subtraction, as in Ragtime and Sexier: form factor,
  automatic Guinier fit, normalized Kratky plot and Vc. In the Vc plot, the Vc integral (running
  integral of q.I(q)) nearly reaches a plateau for a folded protein. If it keeps rising, the
  buffer is probably under-subtracted; if it goes down, it is over-subtracted. A baseline that is
  slightly too high also gives a flatter curve: the flattest one is not always the best, the
  signal must also be zero on both sides of the peak. A flexible protein has no real plateau.
  The grey curve is the integral given by "Auto BL", for comparison.
  "Buffer" tab: the buffer of each zone, and the top of the peak after subtraction.
- Middle: the settings, and the key values (Rg, I(0), MW of the top of the peak, drift of the
  buffer, rise of the Vc integral). They are a guide to compare baselines.
- Right: integral of each raw frame, zoomed on the buffer, with the zones and the baseline
  (the baseline must follow the buffer under the peak); below, the integral after subtraction.
  It must be zero on both sides of the peak.

CONVENTIONS
- Frame numbers are those of the file names, as in Ragtime.
- q is in A^-1. Files in nm^-1 are converted: see "q unit in files".

METHODS
- The buffer of a zone is the mean of its frames; error = sqrt(sum(sigma^2)) / n.
- Linear baseline: at each q, straight line between the buffers of the two zones, placed at the
  centre of each zone. Before the first centre and after the last one, the buffer is constant.
- The errors of the frame and of the buffer are added in quadrature.
- Automatic zones: the 50 frames closest to the peak, on each side, that are as stable as the
  noise (a bubble or a small peak is avoided).

OUTPUT, in SAXSier/ next to the data folder (see saxs_common, "Output folders")
- one folder per subtraction: Avg/, Auto-BL/, Man-BL/. Other zones give a new one (Man-BL-v2,
  -v3...); the same zones replace the files. The next steps (Ragtime, Sexier, Dammif) write in it.
- <subtraction>/1-SubMe/: the subtracted files (SUB_..., SUB_bl_...) and, for "Average", the
  buffer: buffer-av-<zone>.dat
- <subtraction>/1-SubMe/report/: SubMe_Overview.png (plots of the top of the peak),
  SubMe_Integrals.png, SubMe_Integrals.txt (frame, raw integral, baseline, subtracted integral),
  SubMe_Top_of_peak.txt (q, I, error), parameters.txt (data, zones, key values)
"""
import os
import re
import threading

from saxs_common import (
    BLUE, DARK_RED, UNITS, set_role, run_standalone, convert_unit, FileLoadingThread,
    sort_frames, breakable, SUBME, saxsier_root, versioned, report_folder, write_parameters,
    read_parameters, open_window, vc_integral, find_guinier_region, guinier_fit, mw_from_vc, porod,
)
from saxs_plots import PlotTabs, TABS, new_canvas, cursor_text, log_limits

import numpy as np
import matplotlib
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.widgets import SpanSelector
from scipy.integrate import simpson
from scipy.ndimage import median_filter
from scipy.stats import theilslopes

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

# Tabs, in this order: name, output folder, names of the zones, explanation
AVERAGE, AUTO, MANUAL = range(3)
METHODS = [
    ("Average", "Avg", ("Buffer",),
     "Subtracts the mean of one buffer zone. Drag the edges or the middle of the zone on the plot."),
    ("Auto BL", "Auto-BL", ("Start", "End"),
     "Linear baseline between two stable zones found around the peak."),
    ("Manual BL", "Man-BL", ("Start", "End"),
     "Linear baseline between two zones. Drag their edges or their middle on the plot."),
]
ZONE_COLORS = ('#2e9e5b', '#e08e0b')      # Start, End


###############################################
# Calculation
###############################################

class Series:
    """All the frames as arrays (frame, q): intensities i and errors err."""

    def __init__(self, files, frames):
        self.names = [name for name, _ in files]
        self.frames = frames
        curves = [data for _, data in files]
        q = curves[0][:, 0]
        self.same_q = all(len(c) == len(q) and np.allclose(c[:, 0], q, rtol=1e-6, atol=0) for c in curves)
        if not self.same_q:
            # Keep the q range common to all frames, with the q values of the first one
            q = q[(q >= max(c[0, 0] for c in curves)) & (q <= min(c[-1, 0] for c in curves))]
            if len(q) < 10:
                raise ValueError("The files have no common q range.")
            curves = [np.c_[q, np.interp(q, c[:, 0], c[:, 1]), np.interp(q, c[:, 0], c[:, 2])] for c in curves]
        self.q = q
        self.i = np.array([c[:, 1] for c in curves])
        self.err = np.array([c[:, 2] for c in curves])
        self.trace = simpson(self.i, x=q, axis=1)

    def inside(self, zone):
        return (self.frames >= zone[0]) & (self.frames <= zone[1])

    def buffer(self, zone):
        """Mean intensity and error of the frames of a zone, and centre of the zone."""
        m = self.inside(zone)
        n = np.count_nonzero(m)
        return self.i[m].mean(axis=0), np.sqrt(np.sum(self.err[m]**2, axis=0)) / n, self.frames[m].mean()


class Subtraction:
    """Buffer of every frame, from one zone (average) or two zones (linear baseline)."""

    def __init__(self, series, zones):
        self.series, self.zones = series, zones
        self.buffers = [series.buffer(z) for z in zones]
        if len(zones) == 2:
            first, last = self.buffers[0][2], self.buffers[1][2]
            self.weight = np.clip((series.frames - first) / (last - first), 0, 1)
        else:
            self.weight = np.zeros(len(series.frames))
        levels = [simpson(b[0], x=series.q) for b in self.buffers]
        self.baseline = (1 - self.weight) * levels[0] + self.weight * levels[-1]
        self.trace = series.trace - self.baseline

    def frame(self, k):
        """Subtracted intensity and error of frame k."""
        buffer_i, variance = self._buffer(self.weight[k])
        return self.series.i[k] - buffer_i, np.sqrt(self.series.err[k]**2 + variance)

    def _buffer(self, w):
        """Buffer (intensity, variance) for a weight w of the second zone."""
        (i1, e1, _), (i2, e2, _) = self.buffers[0], self.buffers[-1]
        variance = e1**2 if len(self.buffers) == 1 else ((1 - w) * e1)**2 + (w * e2)**2
        return (1 - w) * i1 + w * i2, variance


    def top(self):
        """Indices of the frames at the top of the highest peak (above 90 % of its height)."""
        best = int(np.argmax(self.trace))
        low = self.trace < 0.9 * self.trace[best]
        before, after = np.where(low[:best])[0], np.where(low[best:])[0]
        first = before[-1] + 1 if len(before) else 0
        last = best + after[0] - 1 if len(after) else len(low) - 1
        return np.arange(first, last + 1)

    def mean(self, indices):
        """Mean subtracted intensity of these frames, and its error."""
        w = self.weight[indices].mean()
        buffer_i, variance = self._buffer(w)
        variance = variance + np.sum(self.series.err[indices]**2, axis=0) / len(indices)**2
        return self.series.i[indices].mean(axis=0) - buffer_i, np.sqrt(variance)


def analyse_peak(q, i, err):
    """Analysis of a curve for the plots of the top of the peak (see saxs_plots). None without Guinier region."""
    region = find_guinier_region(q, i)
    if region is None:
        return None
    try:
        fit = guinier_fit(q, i, err, *region[:2])
    except ValueError:
        return None
    return dict(q=q, i=i, err=err, fit=fit, q_limit=0.3, mw=mw_from_vc(q, i, fit.i0, fit.rg),
                mw_porod=porod(q, i, fit.i0, fit.rg)[2])


def draw_buffer(fig, r):
    """Buffer of each zone, and the top of the peak after subtraction."""
    ax = fig.subplots()
    for i, name, color in r['buffers']:
        ax.plot(r['q'], i, color=color, lw=1.2, ls='--' if name == "end" else '-',
                label=name if name == "buffer" else f"buffer {name}")
    ok = r['i'] > 0
    ax.plot(r['q'][ok], r['i'][ok], color=BLUE, lw=1, label=f"{r['top_name']}, subtracted")
    ax.set_yscale('log')
    ax.set_ylim(log_limits(r['i'])[0], 2 * max(b[0].max() for b in r['buffers']))
    ax.set(title='Buffer and top of the peak', xlabel='q (Å⁻¹)', ylabel='I(q)')
    ax.grid(True, alpha=0.5)
    ax.legend()


SUBME_TABS = TABS + [("Buffer", draw_buffer, 11)]


def integral_rise(q, integral, low=0.3, high=0.5):
    """Rise of the Vc integral between two q values, in %. None if the data stop too early."""
    high = min(high, q[-1])
    if high < low + 0.05:
        return None
    start, end = np.interp((low, high), q, integral)
    return (100 * (end / start - 1), low, high) if start > 0 else None


def find_zones(frames, trace, size=50):
    """
    Automatic buffer zones [(first, last), (first, last)] before and after the peaks.
    Without any peak, or without room next to it, a zone is at the end of the series.
    """
    n = len(trace)
    size = min(size, max(n // 10, 1))
    ends = [(0, size - 1), (n - size, n - 1)]

    def as_frames(zones):
        return [(int(frames[a]), int(frames[b])) for a, b in zones]

    if n < 30:
        return as_frames(ends)

    # Straight line through the buffer: the points well above it (the peaks) are removed
    x, smooth = np.arange(n), median_filter(trace, 5, mode='nearest')
    part = slice(None, None, max(n // 200, 1))
    slope, level = theilslopes(smooth[part], x[part])[:2]     # not affected by narrow peaks
    residual = smooth - (slope * x + level)
    keep = residual <= np.percentile(residual, 80)
    for _ in range(20):
        line = np.polyval(np.polyfit(x[keep], smooth[keep], 1), x)
        residual = smooth - line
        sd = 1.4826 * np.median(np.abs(residual[keep])) + 1e-12 * abs(line).max()
        new = np.abs(residual) < 4 * sd
        if np.array_equal(new, keep) or np.count_nonzero(new) < n // 5:
            break
        keep = new
    above = np.where(residual > max(6 * sd, 0.02 * residual.max()))[0]
    if not len(above):
        return as_frames(ends)

    # Noise between neighbouring frames: not affected by the drift
    noise = 1.4826 * np.median(np.abs(np.diff(trace))) / np.sqrt(2)
    first, last = above[0], above[-1]
    top = int(np.argmax(residual))
    # The foot of the peak is wider than it looks: one width at half height is left out
    below = np.where(residual < residual[top] / 2)[0]
    left, right = below[below < top], below[below > top]
    margin = max((right[0] if len(right) else n) - (left[-1] if len(left) else 0), 3)

    def stable(a, b):
        return np.std((trace - line)[a:b + 1]) < 1.6 * noise

    before = after = None
    for b in range(first - margin, size - 2, -1):
        if stable(b - size + 1, b):
            before = (b - size + 1, b)
            break
    for a in range(last + margin, n - size + 1):
        if stable(a, a + size - 1):
            after = (a, a + size - 1)
            break
    return as_frames([before or ends[0], after or ends[1]])


class SaveThread(QThread):
    """Writes the subtracted files in the background."""
    progress = Signal(int)
    finished_ok = Signal()
    failed = Signal(str)

    def __init__(self, subtraction, folder, prefix):
        super().__init__()
        self.subtraction, self.folder, self.prefix = subtraction, folder, prefix
        self.abort = threading.Event()

    def run(self):
        series = self.subtraction.series
        try:
            for k, name in enumerate(series.names):
                if self.abort.is_set():
                    return
                np.savetxt(os.path.join(self.folder, self.prefix + name),
                           np.c_[(series.q, *self.subtraction.frame(k))],
                           fmt="%.6e", header="q\tI(q) (Subtracted)\tError")
                if k % 20 == 0:
                    self.progress.emit(100 * k // len(series.names))
            self.finished_ok.emit()
        except OSError as e:
            self.failed.emit(str(e))


###############################################
# Main window
###############################################

class SubMeApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("JMB-Scripts: SubMe v5.0, buffer subtraction")
        self.worker = None
        self.save_worker = None
        self._clear_data()
        self._build_ui()
        screen = self.screen().availableGeometry()
        self.resize(min(1400, int(screen.width() * 0.95)), min(850, int(screen.height() * 0.92)))
        self.reset()

    def _clear_data(self):
        self.directory_path = None
        self.raw_files = []           # (name, data as read)
        self.frames = np.array([])
        self.series = None
        self.auto_zones = None        # [(first, last), (first, last)] in frame numbers
        self.subtraction = None
        self.result = None            # analysis of the top of the peak, for the plots on the left
        self.top_name = ""
        self.saved_folder = None      # last folder saved, for "Open in Ragtime"
        self.spans = []               # movable zones of the upper plot

    # --- Interface ---

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        self.plots = PlotTabs(self._show_cursor, SUBME_TABS)
        self.canvas = new_canvas(self._show_cursor)
        layout.addWidget(self.plots, stretch=1)
        layout.addWidget(self._build_controls())
        layout.addWidget(self.canvas, stretch=1)

    def _build_controls(self):
        panel = QFrame()
        panel.setFixedWidth(290)
        box = QVBoxLayout(panel)
        box.setContentsMargins(4, 0, 4, 0)
        box.setSpacing(5)

        def button(text, slot, role=None):
            b = QPushButton(text)
            b.clicked.connect(lambda: slot())
            return set_role(b, role) if role else b

        def label(role=None):
            w = QLabel()
            w.setWordWrap(True)
            box.addWidget(w)
            return set_role(w, role) if role else w

        self.browse_button = button("Select Data Folder", self.browse_directory)
        box.addWidget(self.browse_button)
        self.folder_label = label("hint")
        row = QHBoxLayout()
        row.addWidget(QLabel("q unit in files:"))
        self.unit_combo = QComboBox()
        self.unit_combo.addItems(UNITS)
        self.unit_combo.activated.connect(self._on_unit_changed)
        row.addWidget(self.unit_combo, stretch=1)
        box.addLayout(row)
        self.unit_label = label("hint")

        box.addSpacing(8)
        self.tabs = QTabWidget()
        self.zone_entries = {AVERAGE: [], MANUAL: []}    # method -> [(first, last), ...]
        self.zone_buttons = []
        for method, (name, _, zone_names, text) in enumerate(METHODS):
            page = QWidget()
            column = QVBoxLayout(page)
            column.setContentsMargins(0, 8, 0, 4)
            column.setSpacing(4)
            hint = set_role(QLabel(text), "hint")
            hint.setWordWrap(True)
            column.addWidget(hint)
            if method == AUTO:
                self.auto_label = QLabel()
                column.addWidget(self.auto_label)
            else:
                for z, zone_name in enumerate(zone_names):
                    title = QLabel(f"{zone_name} zone (frames)")
                    title.setStyleSheet(f"color: {ZONE_COLORS[z]}; font-weight: bold;")
                    column.addWidget(title)
                    column.addLayout(self._build_zone_row(method, z, button))
                auto = button("Back to the Auto zones", self._set_auto_zones, "secondary")
                self.zone_buttons.append(auto)
                column.addSpacing(4)
                column.addWidget(auto)
            column.addStretch()
            self.tabs.addTab(page, name)
        self.tabs.setCurrentIndex(AUTO)
        self.tabs.currentChanged.connect(self._update)
        box.addWidget(self.tabs)
        self.info_label = label()

        box.addSpacing(8)
        self.save_button = button("Subtract && Save", self.subtract_and_save)
        box.addWidget(self.save_button)
        self.saved_label = label("hint")
        self.ragtime_button = button("Open in Ragtime", self._open_in_ragtime, "secondary")
        self.ragtime_button.setToolTip("Opens the subtracted files in Ragtime")
        box.addWidget(self.ragtime_button)

        box.addStretch()
        self.zoom_checkbox = QCheckBox("Zoom on the buffer and the plateau")
        self.zoom_checkbox.setChecked(True)
        self.zoom_checkbox.toggled.connect(self._update)
        box.addWidget(self.zoom_checkbox)
        row = QHBoxLayout()
        row.addWidget(button("Reset", self.reset, "secondary"))
        row.addWidget(button("Quit", self.close, "danger"))
        box.addLayout(row)
        self.coord_label = set_role(QLabel(), "hint")
        self.coord_label.setAlignment(Qt.AlignCenter)
        box.addWidget(self.coord_label)
        return panel

    def _build_zone_row(self, method, z, button):
        row = QHBoxLayout()
        row.setSpacing(3)
        entries = QLineEdit(), QLineEdit()
        for entry in entries:
            entry.setAlignment(Qt.AlignCenter)
            entry.editingFinished.connect(self._update)
        arrows = [button(text, lambda step=step: self._shift_zone(z, step), "secondary")
                  for text, step in (("<<", -10), ("<", -1), (">", 1), (">>", 10))]
        for b in arrows:
            b.setFixedWidth(28)
            b.setToolTip("Moves the whole zone by 1 or 10 frames")
        for w in (*arrows[:2], *entries, *arrows[2:]):
            row.addWidget(w)
        self.zone_entries[method].append(entries)
        self.zone_buttons += arrows
        return row

    def _show_cursor(self, event):
        self.coord_label.setText(cursor_text(event))

    def _enable_buttons(self, enabled):
        for b in self.zone_buttons:
            b.setEnabled(enabled)
        self.save_button.setEnabled(enabled and self.subtraction is not None)
        self.ragtime_button.setEnabled(enabled and self.saved_folder is not None)

    # --- Loading ---

    def browse_directory(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Directory")
        if folder:
            self.load_directory(folder)

    def load_directory(self, folder):
        self.reset()
        self.directory_path = os.path.normpath(folder)
        self.folder_label.setText(breakable(f"Loading {os.path.basename(self.directory_path)}..."))
        self.browse_button.setEnabled(False)
        self.worker = FileLoadingThread(folder)
        self.worker.loading_finished.connect(self._on_files_loaded)
        self.worker.start()

    def _on_files_loaded(self, files):
        self.browse_button.setEnabled(True)
        if not self.directory_path:   # Reset was clicked while loading
            return
        if len(files) < 3:
            self.reset()
            QMessageBox.warning(self, "No Data", "At least 3 valid .dat files are needed.")
            return
        self.raw_files, self.frames = sort_frames(files)
        self.folder_label.setText(breakable(
            f"{os.path.basename(self.directory_path)}: {len(files)} frames "
            f"({self.frames[0]}–{self.frames[-1]})"))
        self._convert()

    def _on_unit_changed(self):
        if self.raw_files:
            self._convert()

    def _convert(self):
        """Puts q in A^-1 according to the chosen unit, then finds the buffer zones."""
        choice = self.unit_combo.currentText()
        files, converted = [], False
        for name, raw in self.raw_files:
            data, converted = convert_unit(raw, choice)
            files.append((name, data))
        try:
            self.series = Series(files, self.frames)
        except ValueError as e:
            self.reset()
            QMessageBox.critical(self, "Error", str(e))
            return
        text = f"qmax = {self.series.q[-1]:.3f} Å⁻¹ ({'from nm⁻¹' if converted else 'not converted'})"
        if not self.series.same_q:
            text += "\nDifferent q values: frames interpolated"
        self.unit_label.setText(text)
        self.auto_zones = find_zones(self.frames, self.series.trace)
        self.auto_label.setText("<br>".join(
            f"<font color='{color}'><b>{name} zone:</b></font> {first} – {last}"
            for name, color, (first, last) in zip(METHODS[AUTO][2], ZONE_COLORS, self.auto_zones)))
        for method in self.zone_entries:
            self._write_auto_zones(method)
        self._update()

    # --- Zones ---

    def _method(self):
        return self.tabs.currentIndex()

    def _write_auto_zones(self, method):
        for entries, zone in zip(self.zone_entries[method], self.auto_zones):
            self._write_zone(entries, zone)

    def _set_auto_zones(self):
        self._write_auto_zones(self._method())
        self._update()

    @staticmethod
    def _write_zone(entries, zone):
        for entry, value in zip(entries, zone):
            entry.setText(str(value))

    def _zones(self):
        """The zones of the current tab. Raises ValueError with an explanation if they cannot be used."""
        if self._method() == AUTO:
            return self.auto_zones
        zones = []
        for first, last in self.zone_entries[self._method()]:
            try:
                zone = int(first.text()), int(last.text())
            except ValueError:
                raise ValueError("Type the frame numbers of the zones.")
            if zone[0] > zone[1] or not self.series.inside(zone).any():
                raise ValueError(f"No frame between {zone[0]} and {zone[1]}.")
            zones.append(zone)
        if len(zones) == 2 and zones[0][1] >= zones[1][0]:
            raise ValueError("The start zone must be before the end zone.")
        return zones

    def _shift_zone(self, z, step):
        entries = self.zone_entries[self._method()][z]
        try:
            zone = [int(e.text()) for e in entries]
        except ValueError:
            return
        step = max(step, self.frames[0] - zone[0]) if step < 0 else min(step, self.frames[-1] - zone[1])
        if step:
            self._write_zone(entries, [v + step for v in zone])
            self._update()

    def _on_drag(self, z, low, high):
        """While a zone is dragged, its frame numbers follow the mouse."""
        inside = self.frames[(self.frames >= low) & (self.frames <= high)]
        if len(inside):
            self._write_zone(self.zone_entries[self._method()][z], (inside[0], inside[-1]))

    def _on_drag_end(self, z, low, high):
        self._on_drag(z, low, high)
        # The zones are drawn again: not while matplotlib is still using the dragged one
        QTimer.singleShot(0, self._update)

    # --- Calculation and plots ---

    def _update(self):
        """The zones or the method changed: calculates the subtraction again."""
        if self.series is None:
            return
        self.saved_label.setText("")
        try:
            self.subtraction = Subtraction(self.series, self._zones())
        except ValueError as e:
            self.subtraction = self.result = None
            self.info_label.setText(f"<font color='{DARK_RED}'>{e}</font>")
        else:
            self._analyse_top()
            self._show_info()
        self._enable_buttons(not self._saving())
        self._draw()

    def _analyse_top(self):
        """Analysis of the mean of the top of the peak, for the plots on the left (None without Guinier region)."""
        s, series = self.subtraction, self.series
        top = s.top()
        i, err = s.mean(top)
        self.top_name = f"frames {series.frames[top[0]]}–{series.frames[top[-1]]}"
        self.result = analyse_peak(series.q, i, err)
        if self.result is None:
            return
        names = ("start", "end") if len(s.zones) == 2 else ("buffer",)
        self.result.update(
            top_name=self.top_name, vc_zoom=self.zoom_checkbox.isChecked(),
            buffers=[(b[0], name, color) for b, name, color in zip(s.buffers, names, ZONE_COLORS)],
            mw_text=f"{self.top_name}\nMW (q<0.3): {self.result['mw'] / 1000:,.1f} kDa")
        if self._method() != AUTO:
            reference = Subtraction(series, self.auto_zones).mean(top)[0]
            self.result.update(vc_reference=vc_integral(series.q, reference), vc_reference_label='Auto BL')

    def _show_info(self):
        """Key values, to choose the method and to check the zones."""
        s, r = self.subtraction, self.result
        top = int(np.argmax(s.trace))
        height = s.trace[top]
        lines = [f"<b>Peak</b>: frame {self.frames[top]}"]
        if len(s.zones) == 2 and height > 0:
            drift = 100 * (s.baseline[-1] - s.baseline[0]) / height
            lines.append(f"Buffer drift: {drift:+.2f} % of the peak")
        i = s.mean(s.top())[0]
        rise = integral_rise(self.series.q, vc_integral(self.series.q, i))
        if rise:
            lines.append("Vc integral, q {1:.1f} to {2:.1f}: {0:+.1f} %".format(*rise))
        lines += ["", f"<b>Top of the peak</b> ({self.top_name}):"]
        if r is None:
            lines.append(f"<font color='{DARK_RED}'>No Guinier region found</font>")
        else:
            fit = r['fit']
            lines += [f"Rg: {fit.rg:.2f} ± {fit.rg_err:.2f} Å", f"I(0): {fit.i0:.3e}",
                      f"q·Rg: {fit.qmin_rg:.2f} – {fit.qmax_rg:.2f}",
                      f"MW (Vc, q &lt; 0.3): {r['mw'] / 1000:.1f} kDa"]
            if r['mw_porod'] > 0:
                lines.append(f"MW (Porod): {r['mw_porod'] / 1000:.1f} kDa")
        self.info_label.setText("<br>".join(lines))

    def _info_text(self):
        """The key values as plain text, for parameters.txt."""
        text = self.info_label.text().replace("<br>", "\n").replace("&lt;", "<")
        return re.sub(r"</?(b|font)[^>]*>", "", text)

    def _draw(self):
        for span in self.spans:
            span.disconnect_events()
        self.spans = []
        fig = self.canvas.figure
        fig.clear()
        if self.series is not None:
            with matplotlib.rc_context({'font.size': 9}):
                ax = self._draw_figure(fig)
                self._draw_zones(ax)
        self.canvas.draw_idle()
        self.plots.show_result(self.result)

    def _draw_zones(self, ax):
        """The zones on the screen: they can be moved, except the automatic ones."""
        if self._method() == AUTO:
            for zone, color in zip(self.auto_zones, ZONE_COLORS):
                ax.axvspan(zone[0] - 0.5, zone[1] + 0.5, color=color, alpha=0.3)
            return
        # SpanSelector draws the whole figure when its limits are set, unless ax is hidden
        ax.set_visible(False)
        for z, (entries, color) in enumerate(zip(self.zone_entries[self._method()], ZONE_COLORS)):
            try:
                zone = [int(e.text()) for e in entries]
            except ValueError:
                continue
            span = SpanSelector(
                ax, lambda low, high, z=z: self._on_drag_end(z, low, high), 'horizontal',
                onmove_callback=lambda low, high, z=z: self._on_drag(z, low, high),
                useblit=True, interactive=True, drag_from_anywhere=True, ignore_event_outside=True,
                grab_range=6, props=dict(facecolor=color, alpha=0.3), handle_props=dict(color=color))
            span.extents = (zone[0] - 0.5, zone[1] + 0.5)
            self.spans.append(span)
        ax.set_visible(True)

    def _draw_figure(self, fig, fixed_zones=False):
        """Integrals of the series: raw (returned, the zones are drawn on it) and subtracted.
        fixed_zones: for a saved figure."""
        series, s = self.series, self.subtraction
        ax, ax_sub = fig.subplots(2, 1, sharex=True)
        ax.plot(series.frames, series.trace, color=BLUE, lw=1, label='raw')
        ax.set(title='Raw integral', ylabel='Integral of I(q)')
        ax_sub.set(title='After subtraction: zero on both sides of the peak?', xlabel='Frame',
                   ylabel='Integral of I(q)')
        for a in (ax, ax_sub):
            a.grid(True, alpha=0.5)
        if not s:
            return ax

        names = ("start", "end") if len(s.zones) == 2 else ("buffer",)
        patches = []
        for zone, name, color in zip(s.zones, names, ZONE_COLORS):
            patches.append(Patch(color=color, alpha=0.3, label=f"{name} {zone[0]}–{zone[1]}"))
            if fixed_zones:
                ax.axvspan(zone[0] - 0.5, zone[1] + 0.5, color=color, alpha=0.3)
        ax.plot(series.frames, s.baseline, color=DARK_RED, label='baseline')
        if self.zoom_checkbox.isChecked():
            # The buffer fills the plot and the peak is cut
            low, high = np.percentile(series.trace, (1, 75))
            low, high = min(low, s.baseline.min()), max(high, s.baseline.max())
            room = 0.6 * (high - low) + 1e-9 * abs(high)
            ax.set_ylim(low - room, high + room)
        ax.legend(handles=[*ax.get_lines(), *patches], loc='upper left', ncols=2, fontsize=8)

        ax_sub.plot(series.frames, s.trace, color=BLUE, lw=1)
        ax_sub.axhline(0, color=DARK_RED, lw=1)
        top = s.top()
        ax_sub.axvspan(series.frames[top[0]] - 0.5, series.frames[top[-1]] + 0.5, color='grey', alpha=0.2,
                       label=f"top of the peak: {self.top_name}")
        ax_sub.legend(loc='upper left', fontsize=8)
        return ax

    # --- Saving ---

    def _saving(self):
        return self.save_worker is not None and self.save_worker.isRunning()

    def _parameters(self):
        """Input and settings: a folder made with the same ones is replaced, not versioned."""
        s, (name, _, zone_names, _) = self.subtraction, METHODS[self._method()]
        rows = [("Input", self.directory_path), ("Frames", f"{self.frames[0]}-{self.frames[-1]}"),
                ("Method", name)]
        return rows + [(f"{z} zone", f"{zone[0]}-{zone[1]}") for z, zone in zip(zone_names, s.zones)]

    def _output_folder(self):
        """SAXSier/<method>/1-SubMe, in a new version of <method> if the zones are not the same."""
        rows = self._parameters()
        series = versioned(os.path.join(saxsier_root(self.directory_path), METHODS[self._method()][1]),
                           reuse=lambda folder: read_parameters(os.path.join(folder, SUBME)) == rows)
        return os.path.join(series, SUBME)

    def subtract_and_save(self):
        if self.subtraction is None or self._saving():
            return
        s, folder = self.subtraction, self._output_folder()
        try:
            os.makedirs(folder, exist_ok=True)
            self._save_report(folder)
            if len(s.zones) == 1:
                first, last = s.zones[0]
                np.savetxt(os.path.join(folder, f"buffer-av-{first}-{last}.dat"),
                           np.c_[self.series.q, s.buffers[0][0], s.buffers[0][1]],
                           fmt="%.6e", header="q\tI(q) (Average)\tError")
        except OSError as e:
            QMessageBox.critical(self, "Save Error", str(e))
            return
        self.save_worker = SaveThread(s, folder, "SUB_" if len(s.zones) == 1 else "SUB_bl_")
        self.save_worker.progress.connect(self._on_save_progress)
        self.save_worker.finished_ok.connect(self._on_saved)
        self.save_worker.failed.connect(self._on_save_failed)
        self.save_button.setText("Saving: 0 %")
        self.save_worker.start()
        self._enable_buttons(False)

    def _save_report(self, folder):
        """The plots and the parameters, to know later how the files were made."""
        report = report_folder(folder)
        s, series = self.subtraction, self.series
        with matplotlib.rc_context({'font.size': 9}):
            fig = Figure(figsize=(9, 8), layout='constrained')
            self._draw_figure(fig, fixed_zones=True)
            fig.savefig(os.path.join(report, "SubMe_Integrals.png"), dpi=150)
        self.plots.save_overview(os.path.join(report, "SubMe_Overview.png"))
        np.savetxt(os.path.join(report, "SubMe_Integrals.txt"),
                   np.c_[series.frames, series.trace, s.baseline, s.trace], fmt="%.6e",
                   header="Frame\tRaw integral\tBaseline\tSubtracted integral")
        np.savetxt(os.path.join(report, "SubMe_Top_of_peak.txt"), np.c_[(series.q, *s.mean(s.top()))],
                   fmt="%.6e", header=f"Mean of the {self.top_name}, subtracted\nq\tI(q)\tError")
        write_parameters(folder, "SubMe v5.0", self._parameters())
        with open(os.path.join(report, "parameters.txt"), 'a', encoding='utf-8') as f:
            f.write(f"\n{self._info_text()}\n")

    def _is_current(self):
        """False for a late signal of a cancelled saving."""
        return self.sender() is self.save_worker and not self.save_worker.abort.is_set()

    def _on_save_progress(self, percent):
        if self._is_current():
            self.save_button.setText(f"Saving: {percent} %")

    def _on_saved(self):
        if self._is_current():
            self.save_worker.wait()
            self._save_button_ready()
            self.saved_folder = self.save_worker.folder
            self.saved_label.setText(breakable(
                f"{len(self.frames)} files saved in SAXSier/{os.path.basename(os.path.dirname(self.saved_folder))}/{SUBME}"))
            self.ragtime_button.setEnabled(True)

    def _on_save_failed(self, message):
        if self._is_current():
            self.save_worker.wait()
            self._save_button_ready()
            QMessageBox.critical(self, "Save Error", message)

    def _save_button_ready(self):
        self.save_button.setText("Subtract && Save")
        self._enable_buttons(self.series is not None)

    def _open_in_ragtime(self):
        from ragtime import SAXSAnalysisApp
        open_window(SAXSAnalysisApp).load_directory(self.saved_folder)

    # --- Reset and close ---

    def _cancel_saving(self):
        if self._saving():
            self.save_worker.abort.set()
            self.save_worker.wait()

    def reset(self):
        self._cancel_saving()
        self._draw_nothing()
        self._clear_data()
        for rows in self.zone_entries.values():
            for first, last in rows:
                first.clear()
                last.clear()
        self.folder_label.setText("No folder selected")
        for w in (self.unit_label, self.auto_label, self.info_label, self.saved_label):
            w.setText("")
        self._save_button_ready()

    def _draw_nothing(self):
        self.series = self.result = None
        self._draw()

    def closeEvent(self, event):
        self._cancel_saving()
        if self.worker and self.worker.isRunning():
            self.worker.wait()
        super().closeEvent(event)


if __name__ == "__main__":
    run_standalone(SubMeApp)
