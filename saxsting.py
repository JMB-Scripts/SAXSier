"""
SAXSting v6.0: comparison of several SAXS curves (part of the SAXSier suite).

WORKFLOW
1. "Add .dat Files", or drag and drop them on the window. Each file is analysed at once, with
   the same automatic Guinier region as Sexier.
2. The table is the list of files. Its check boxes choose the curves to plot and to average.
   Click on a row to highlight its curve.
3. To change the Guinier region of the selected file: qmin/qmax, then "Refine Selected".
4. "Raw" shows the intensities as they are, "Superimpose" divides them by I(0).
5. "Average Checked Files" saves the mean of the checked curves.
   "Save Full Report" saves the plots, the table and the curves.

CONVENTIONS
- q is in A^-1. Files in nm^-1 are converted: see "q unit in files".
- qmin/qmax are indices in the data, both included, as in Ragtime and Sexier.

METHODS
- Guinier: ln I(q) = ln I(0) - (Rg^2 / 3) q^2 ; residuals are divided by sigma(I) / I
- MW (proteins): Vc = I(0) / integral(q.I(q) dq) ; MW = Vc^2 / Rg / 0.1231
  The automatic limits of "MW up to q" are calculated for each file.
- Porod: corrected volume, as in Sexier ; MW = V / 1.2
- Vc integral: divided by I(0), so that curves of different concentrations can be compared.
  A curve that keeps rising often means that the buffer is badly subtracted.
- Average: each curve is divided by its I(0), then weighted by 1/sigma^2.

OUTPUT of "Save Full Report": a new folder SAXSting-NN with
- 00_Results_Summary.txt and the plots (PNG and SVG)
- source_data_txt/: curve, Guinier fit, Kratky and Vc integral of each file
"""
import os

from saxs_common import (
    BLUE, UNITS, set_role, run_standalone, read_dat, convert_unit, breakable,
    guinier_fit, find_guinier_region, mw_from_vc, mw_q_limit, porod, vc_integral,
    average_normalized,
)
from saxs_plots import PlotTabs, MwLimitRow, cursor_text, log_limits

import numpy as np
import matplotlib
from matplotlib.figure import Figure
from scipy.ndimage import median_filter

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)


###############################################
# One file
###############################################

class Curve:
    """A file with its analysis. fit is None when there is no Guinier region."""

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path)      # made unique by SAXStingApp._name_curves
        self.raw = read_dat(path)
        self.checked = True
        self.color = BLUE
        self.fit = None
        self.limit = self.mw = self.mw_porod = 0.0

    def set_unit(self, unit):
        """Puts q in A^-1 and finds the Guinier region. Returns True if q was converted."""
        data, converted = convert_unit(self.raw, unit)
        self.q, self.i, self.err = data.T
        self.find_region()
        return converted

    def find_region(self):
        region = find_guinier_region(self.q, self.i)
        self.fit = None
        if region:
            self.refine(*region[:2])

    def refine(self, imin, imax):
        """Guinier fit on this range. Raises ValueError if it is not possible."""
        self.fit = guinier_fit(self.q, self.i, self.err, imin, imax)
        self.mw_porod = porod(self.q, self.i, self.fit.i0, self.fit.rg)[2]

    def update_mw(self, choice, manual_limit=None):
        if self.fit:
            f = self.fit
            self.limit = (min(manual_limit, self.q[-1]) if manual_limit
                          else mw_q_limit(choice, self.q, self.i, f.i0, f.rg))
            self.mw = mw_from_vc(self.q, self.i, f.i0, f.rg, self.limit)

    def kratky(self):
        x = self.q * self.fit.rg
        return x, x**2 * self.i / self.fit.i0

    def integral(self):
        return vc_integral(self.q, self.i / self.fit.i0)


def oligomer_state(mw, monomer):
    """Ratio to the monomer and probable state. Empty if the monomer MW is not given."""
    if not monomer:
        return ""
    ratio = mw / monomer
    n = round(ratio)
    return f"{ratio:.2f} ({n}-mer)" if n >= 1 and abs(ratio - n) < 0.2 else f"{ratio:.2f} (unclear)"


###############################################
# Plots. view: dict with curves (list), selected (Curve or None), normalized, log_q, legend
###############################################

def _style(view, curve):
    """The selected curve is thicker and above the others."""
    if curve is view['selected']:
        return dict(color=curve.color, lw=2.2, zorder=5)
    return dict(color=curve.color, lw=1, alpha=0.45 if view['selected'] else 0.9)


def _legend(ax, view, **options):
    if view['legend'] and 0 < len(ax.get_legend_handles_labels()[0]) <= 15:
        ax.legend(fontsize=8, **options)


def _short(name):
    return name if len(name) <= 40 else "..." + name[-37:]     # the frame number is near the end


def draw_curves(fig, view):
    ax = fig.subplots()
    limits = []
    for c in view['curves']:
        if view['normalized'] and not c.fit:
            continue
        i = c.i / c.fit.i0 if view['normalized'] else c.i
        ax.plot(c.q, i, label=_short(c.name), **_style(view, c))
        if np.any(i > 0):
            limits.append(log_limits(i))
    ax.set_yscale('log')
    if view['log_q']:
        ax.set_xscale('log')
    if limits:
        ax.set_ylim(min(low for low, _ in limits), max(high for _, high in limits))
    ax.grid(True, alpha=0.5)
    ax.set(title='Curves divided by I(0)' if view['normalized'] else 'Curves',
           xlabel='q (Å⁻¹)', ylabel='I(q) / I(0)' if view['normalized'] else 'I(q)')
    _legend(ax, view)


def draw_guinier(fig, view):
    ax, ax_res = fig.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    for c in view['curves']:
        if c.fit:
            f = c.fit
            shift = np.log(f.i0) if view['normalized'] else 0
            style = _style(view, c)
            alpha = style.get('alpha', 1)
            ax.plot(f.q**2, f.ln_i - shift, 'o', ms=3, color=c.color, alpha=alpha, label=_short(c.name))
            ax.plot(f.q**2, f.ln_fit - shift, **style)
            ax_res.plot(f.q**2, f.residuals, 'o', ms=2, color=c.color, alpha=alpha)
    ax_res.axhline(0, color='grey', lw=1)
    ax.set(title='Guinier', ylabel='ln I(q)/I(0)' if view['normalized'] else 'ln I(q)')
    ax_res.set(xlabel='q² (Å⁻²)', ylabel='Res/σ')
    for a in (ax, ax_res):
        a.grid(True, alpha=0.5)
    _legend(ax, view)


def draw_kratky(fig, view):
    ax = fig.subplots()
    top = 1.5
    for c in view['curves']:
        if c.fit:
            x, y = c.kratky()
            ax.plot(x, y, label=_short(c.name), **_style(view, c))
            visible = y[x <= 8]
            if len(visible):      # smoothed: a few noisy points must not squash the curves
                top = max(top, 1.15 * median_filter(visible, 15, mode='nearest').max())
    # Maximum expected for a globular protein
    ax.axvline(np.sqrt(3), color='grey', ls='--')
    ax.axhline(3 / np.e, color='grey', ls='--')
    ax.set_xlim(0, 8)
    ax.set_ylim(0, min(top, 5))
    ax.grid(True, alpha=0.5)
    ax.set(title='Normalised Kratky', xlabel='q·Rg', ylabel='(q·Rg)²·I(q)/I(0)')
    _legend(ax, view)


def draw_integral(fig, view):
    ax = fig.subplots()
    for c in view['curves']:
        if c.fit:
            ax.plot(c.q, c.integral(), label=_short(c.name), **_style(view, c))
            ax.plot(c.limit, np.interp(c.limit, c.q, c.integral()), 'o', ms=5, color=c.color)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.5)
    ax.set(title='Vc integral (dot: limit used for the MW)', xlabel='q (Å⁻¹)', ylabel='Integral of q·I(q)/I(0)')
    _legend(ax, view, loc='lower right')


def draw_overview(fig, view):
    # No legend here: the colours are in the table
    view = dict(view, legend=False)
    parts = fig.subfigures(2, 2)
    for part, draw in zip(parts.flat, (draw_curves, draw_guinier, draw_kratky, draw_integral)):
        draw(part, view)


TABS = [
    ("Overview", draw_overview, 9),
    ("Curves", draw_curves, 12),
    ("Guinier", draw_guinier, 12),
    ("Kratky", draw_kratky, 12),
    ("Vc integral", draw_integral, 12),
]


###############################################
# Main window
###############################################

COLUMNS = ["File", "Rg (Å)", "I(0)", "MW Vc (kDa)", "MW Porod (kDa)", "State",
           "qmin", "qmax", "qmin·Rg", "qmax·Rg", "R²"]


class NumberItem(QTableWidgetItem):
    """Cell sorted by its value, not by its text."""

    def __init__(self, text, value):
        super().__init__(text)
        self.value = value
        self.setTextAlignment(Qt.AlignCenter)

    def __lt__(self, other):
        return bool(self.value < other.value)


class SAXStingApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("JMB-Scripts: SAXSting v6.0, comparison of curves")
        self.setAcceptDrops(True)
        self.curves = []
        self._build_ui()
        screen = self.screen().availableGeometry()
        self.resize(min(1500, int(screen.width() * 0.95)), min(920, int(screen.height() * 0.92)))
        self._update()

    # --- Interface ---

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)

        self.tabs = PlotTabs(self._show_cursor, TABS)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSortIndicator(-1, Qt.AscendingOrder)      # order of loading until a title is clicked
        self.table.setTextElideMode(Qt.ElideLeft)
        self.table.itemChanged.connect(self._on_check)
        self.table.itemSelectionChanged.connect(self._on_selection)

        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(self.tabs)
        splitter.addWidget(self.table)
        splitter.setSizes([650, 210])
        splitter.setCollapsible(0, False)
        layout.addWidget(self._build_controls())
        layout.addWidget(splitter, stretch=1)

    def _build_controls(self):
        panel = QFrame()
        panel.setFixedWidth(270)
        box = QVBoxLayout(panel)
        box.setContentsMargins(4, 0, 4, 0)
        box.setSpacing(5)

        def button(text, slot, role=None):
            b = QPushButton(text)
            b.clicked.connect(lambda: slot())
            return set_role(b, role) if role else b

        def add_row(*widgets):
            row = QHBoxLayout()
            for w in widgets:
                row.addWidget(QLabel(w) if isinstance(w, str) else w)
            box.addLayout(row)

        def section(text):
            box.addSpacing(8)
            box.addWidget(QLabel(f"<b>{text}</b>"))

        box.addWidget(button("Add .dat Files", self._browse_files))
        self.unit_combo = QComboBox()
        self.unit_combo.addItems(UNITS)
        self.unit_combo.activated.connect(self._on_unit_changed)
        add_row("q unit in files:", self.unit_combo)
        self.files_label = set_role(QLabel(), "hint")
        self.files_label.setWordWrap(True)
        box.addWidget(self.files_label)
        add_row(button("Check All", lambda: self._check_all(True), "secondary"),
                button("None", lambda: self._check_all(False), "secondary"))
        self.remove_button = button("Remove Selected", self._remove_selected, "secondary")
        box.addWidget(self.remove_button)

        section("View")
        self.raw_button, self.super_button = QPushButton("Raw"), QPushButton("Superimpose")
        for b in (self.raw_button, self.super_button):
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.clicked.connect(lambda: self._draw())
        self.raw_button.setChecked(True)
        add_row(self.raw_button, self.super_button)
        self.log_q_checkbox = QCheckBox("Curves: log(I) vs log(q)")
        self.log_q_checkbox.toggled.connect(lambda: self._draw())
        box.addWidget(self.log_q_checkbox)

        section("Guinier range (index)")
        self.selected_label = set_role(QLabel(), "hint")
        self.selected_label.setWordWrap(True)
        box.addWidget(self.selected_label)
        self.qmin_entry, self.qmax_entry = QLineEdit(), QLineEdit()
        for entry in (self.qmin_entry, self.qmax_entry):
            entry.returnPressed.connect(lambda: self._refine_selected())
        add_row("qmin", self.qmin_entry, "qmax", self.qmax_entry)
        self.refine_button = button("Refine Selected", self._refine_selected)
        self.auto_button = button("Auto", self._auto_selected, "secondary")
        add_row(self.refine_button, self.auto_button)

        section("Molecular weight")
        self.limit = MwLimitRow()
        self.limit.setToolTip("8/Rg and log(I0/I(q)) are calculated for each file. "
                              "The value shown is the one of the selected file.")
        self.limit.changed.connect(self._update)
        box.addWidget(self.limit)
        self.monomer_entry = QLineEdit()
        self.monomer_entry.editingFinished.connect(self._update)
        add_row("MW from sequence (kDa)", self.monomer_entry)

        section("Output")
        self.average_button = button("Average Checked Files", self._average)
        self.save_button = button("Save Full Report", self._save_report)
        box.addWidget(self.average_button)
        box.addWidget(self.save_button)
        self.saved_label = set_role(QLabel(), "hint")
        self.saved_label.setWordWrap(True)
        box.addWidget(self.saved_label)

        box.addStretch()
        add_row(button("Reset", self._reset, "secondary"), button("Quit", self.close, "danger"))
        self.coord_label = set_role(QLabel(), "hint")
        self.coord_label.setAlignment(Qt.AlignCenter)
        box.addWidget(self.coord_label)
        return panel

    def _show_cursor(self, event):
        self.coord_label.setText(cursor_text(event))

    # --- Files ---

    def dragEnterEvent(self, event):
        if self._dropped_files(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        event.acceptProposedAction()
        self.add_files(self._dropped_files(event))

    @staticmethod
    def _dropped_files(event):
        paths = [u.toLocalFile() for u in event.mimeData().urls()]
        return [p for p in paths if p.lower().endswith(".dat")]

    def _browse_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select Data Files", "", "Data Files (*.dat)")
        if paths:
            self.add_files(paths)

    def add_files(self, paths):
        known, problems = {c.path for c in self.curves}, []
        for path in map(os.path.abspath, paths):
            if path in known:
                continue
            try:
                curve = Curve(path)
            except (OSError, ValueError) as e:
                problems.append(str(e))
                continue
            curve.set_unit(self.unit_combo.currentText())
            known.add(path)
            self.curves.append(curve)
        self._name_curves()
        self._update()
        if problems:
            QMessageBox.warning(self, "Some files could not be read", "\n".join(problems[:15]))

    def _name_curves(self):
        """Names of the curves, with the folder when two files have the same name, and colours."""
        names = [os.path.basename(c.path) for c in self.curves]
        n = len(self.curves)
        colors = matplotlib.colormaps['tab10'].colors if n <= 10 else matplotlib.colormaps['turbo'](
            np.linspace(0.03, 0.97, n))
        for k, c in enumerate(self.curves):
            c.color = matplotlib.colors.to_hex(colors[k])
            c.name = names[k]
            if names.count(c.name) > 1:
                same = [os.path.dirname(o.path) for o, name in zip(self.curves, names) if name == c.name]
                c.name = os.path.join(self._distinct_folder(os.path.dirname(c.path), same), c.name)

    @staticmethod
    def _distinct_folder(folder, folders):
        """Shortest end of this folder that is different from the other ones."""
        parts = folder.split(os.sep)
        for k in range(1, len(parts) + 1):
            end = parts[-k:]
            if sum(f.split(os.sep)[-k:] == end for f in folders) == 1:
                return os.sep.join(end)
        return folder

    def _on_unit_changed(self):
        for c in self.curves:
            c.set_unit(self.unit_combo.currentText())
        self._update()

    def _selected(self):
        """The selected curves."""
        rows = {item.row() for item in self.table.selectedItems()}
        return [self.table.item(r, 0).data(Qt.UserRole) for r in sorted(rows)]

    def _remove_selected(self):
        removed = self._selected()
        self.curves = [c for c in self.curves if c not in removed]
        self._name_curves()
        self._update()

    def _check_all(self, checked):
        for c in self.curves:
            c.checked = checked
        self._update()

    def _on_check(self, item):
        if item.column() == 0:
            item.data(Qt.UserRole).checked = item.checkState() == Qt.Checked
            self._enable_buttons()
            self._draw()

    def _on_selection(self):
        self._show_selected()
        self._draw()

    # --- Guinier ---

    def _refine_selected(self):
        selected = self._selected()
        if not selected:
            return
        try:
            imin, imax = int(self.qmin_entry.text()), int(self.qmax_entry.text())
        except ValueError:
            QMessageBox.warning(self, "Guinier range", "qmin and qmax must be integers.")
            return
        problems = []
        for c in selected:
            try:
                c.refine(imin, imax)
            except ValueError as e:
                problems.append(f"{c.name}: {e}")
        self._update()
        if problems:
            QMessageBox.warning(self, "Guinier", "\n".join(problems))

    def _auto_selected(self):
        for c in self._selected():
            c.find_region()
        self._update()

    # --- Display ---

    def _monomer(self):
        """MW of the sequence in Da, or None."""
        try:
            return max(float(self.monomer_entry.text().replace(',', '.')) * 1000, 0) or None
        except ValueError:
            return None

    def _update(self):
        """Calculates the MW again, then updates the table, the labels and the plots."""
        fitted = [c for c in self.curves if c.fit]
        manual = None
        if self.limit.is_manual() and fitted:
            longest = max(fitted, key=lambda c: c.q[-1])
            manual = self.limit.update_value(longest.q, longest.i, longest.fit)
        for c in fitted:
            c.update_mw(self.limit.combo.currentText(), manual)
        self._fill_table()
        self._show_selected()
        self.saved_label.setText("")
        converted = sum(c.q[-1] < 0.5 * c.raw[-1, 0] for c in self.curves)
        text = f"{len(self.curves)} file(s)"
        if converted:
            text += f", {converted} converted from nm⁻¹"
        failed = len(self.curves) - len(fitted)
        if failed:
            text += f"\nNo Guinier region for {failed} file(s)"
        self.files_label.setText(text if self.curves else "Drag and drop files here")
        self._draw()

    def _fill_table(self):
        selected, monomer = self._selected(), self._monomer()
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self.curves))
        for row, c in enumerate(self.curves):
            item = QTableWidgetItem(c.name)
            swatch = QPixmap(12, 12)
            swatch.fill(QColor(c.color))
            icon = QIcon(swatch)
            icon.addPixmap(swatch, QIcon.Selected)      # same colour when the row is selected
            item.setIcon(icon)
            item.setData(Qt.UserRole, c)
            item.setToolTip(c.path)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if c.checked else Qt.Unchecked)
            self.table.setItem(row, 0, item)
            for column, (text, value) in enumerate(self._cells(c, monomer), start=1):
                self.table.setItem(row, column, NumberItem(text, value))
        self.table.setSortingEnabled(True)
        self.table.clearSelection()
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).data(Qt.UserRole) in selected:
                for column in range(len(COLUMNS)):
                    self.table.item(row, column).setSelected(True)
        self.table.blockSignals(False)
        self._enable_buttons()

    @staticmethod
    def _cells(c, monomer):
        """(text, value for sorting) of the columns after the name."""
        f = c.fit
        if not f:
            return [("no Guinier", -1)] + [("", -1)] * (len(COLUMNS) - 2)
        return [
            (f"{f.rg:.2f} ± {f.rg_err:.2f}", f.rg), (f"{f.i0:.3e}", f.i0),
            (f"{c.mw / 1000:.1f}", c.mw), (f"{c.mw_porod / 1000:.1f}" if c.mw_porod else "-", c.mw_porod),
            (oligomer_state(c.mw, monomer), c.mw), (str(f.imin), f.imin), (str(f.imax), f.imax),
            (f"{f.qmin_rg:.2f}", f.qmin_rg), (f"{f.qmax_rg:.2f}", f.qmax_rg), (f"{f.r2:.4f}", f.r2)]

    def _show_selected(self):
        """Guinier range and MW limit of the selected file."""
        selected = self._selected()
        self._enable_buttons()
        if not selected:
            self.selected_label.setText("Click on a file in the table")
            self.qmin_entry.clear()
            self.qmax_entry.clear()
            self.limit.clear()
            return
        self.selected_label.setText(breakable(selected[0].name) if len(selected) == 1
                                    else f"{len(selected)} files")
        fit = selected[0].fit
        self.qmin_entry.setText(str(fit.imin) if fit else "")
        self.qmax_entry.setText(str(fit.imax) if fit else "")
        if fit and not self.limit.is_manual():
            self.limit.update_value(selected[0].q, selected[0].i, fit)

    def _enable_buttons(self):
        selected = bool(self._selected())
        for b in (self.remove_button, self.refine_button, self.auto_button):
            b.setEnabled(selected)
        self.average_button.setEnabled(sum(c.checked and c.fit is not None for c in self.curves) > 1)
        self.save_button.setEnabled(any(c.fit for c in self.curves))

    def _view(self, **changes):
        selected = self._selected()
        return dict(dict(
            curves=[c for c in self.curves if c.checked],
            selected=selected[0] if len(selected) == 1 and selected[0].checked else None,
            normalized=self.super_button.isChecked(), log_q=self.log_q_checkbox.isChecked(),
            legend=True), **changes)

    def _draw(self):
        self.tabs.show_result(self._view() if any(c.checked for c in self.curves) else None)

    # --- Output ---

    def _average(self):
        used = [c for c in self.curves if c.checked and c.fit]
        folder = os.path.dirname(used[0].path)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Averaged Data", os.path.join(folder, "Averaged_Normalized_Curves.dat"),
            "Data Files (*.dat)")
        if not path:
            return
        try:
            mean = average_normalized([np.c_[c.q, c.i / c.fit.i0, c.err / c.fit.i0] for c in used])
            files = "\n".join(c.path for c in used)
            np.savetxt(path, mean, fmt="%.6e",
                       header=f"Average of {len(used)} files, each divided by its I(0):\n{files}\n"
                              "q (A^-1)\tI(q)/I(0)\tError")
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Error", str(e))
            return
        self.saved_label.setText(breakable(f"Average of {len(used)} files saved in {os.path.basename(path)}"))

    def _save_report(self):
        parent = QFileDialog.getExistingDirectory(
            self, "Select Parent Directory for Output", os.path.dirname(self.curves[0].path))
        if not parent:
            return
        n = 1
        while os.path.exists(os.path.join(parent, f"SAXSting-{n:02d}")):
            n += 1
        folder = os.path.join(parent, f"SAXSting-{n:02d}")
        try:
            os.makedirs(os.path.join(folder, "source_data_txt"))
            self._save_plots(folder)
            self._save_table(folder)
            self._save_curves(os.path.join(folder, "source_data_txt"))
        except OSError as e:
            QMessageBox.critical(self, "Save Error", str(e))
            return
        self.saved_label.setText(breakable(f"Report saved in {os.path.basename(folder)}"))

    def _save_plots(self, folder):
        view = self._view(selected=None)
        if not view['curves']:
            return
        for name, draw, size in (
                ("01_Comparison_Curves", draw_curves, (8, 6)), ("02_Guinier_Fits", draw_guinier, (8, 6)),
                ("03_Kratky_Plots", draw_kratky, (8, 6)), ("04_Vc_Integral", draw_integral, (8, 6)),
                ("05_Overview", draw_overview, (13, 9))):
            fig = Figure(figsize=size, layout='constrained')
            with matplotlib.rc_context({'font.size': 10}):
                draw(fig, view)
                fig.savefig(os.path.join(folder, name + ".png"), dpi=200)
                fig.savefig(os.path.join(folder, name + ".svg"))

    def _save_table(self, folder):
        monomer = self._monomer()
        with open(os.path.join(folder, "00_Results_Summary.txt"), 'w', encoding='utf-8') as f:
            f.write("\t".join(COLUMNS + ["q limit for MW", "Path"]) + "\n")
            for c in self.curves:
                cells = [text for text, _ in self._cells(c, monomer)]
                f.write("\t".join([c.name, *cells, f"{c.limit:.3f}" if c.fit else "", c.path]) + "\n")

    def _save_curves(self, folder):
        for c in self.curves:
            if not c.fit:
                continue
            # The name of the folder is part of the name when two files have the same name
            base = os.path.join(folder, os.path.splitext(c.name.replace(os.sep, "_"))[0])
            f = c.fit
            np.savetxt(base + "_Curve.txt", np.c_[c.q, c.i, c.err, c.i / f.i0, c.err / f.i0],
                       header="q(A-1)\tI(q)\tError\tI(q)/I0\tError/I0", fmt="%.6e", delimiter="\t")
            np.savetxt(base + "_Guinier.txt", np.c_[f.q**2, f.ln_i, f.ln_fit, f.residuals],
                       header="q^2\tln(I_exp)\tln(I_fit)\tnormalized_residuals", fmt="%.6e", delimiter="\t")
            np.savetxt(base + "_Kratky.txt", np.c_[c.kratky()],
                       header="q*Rg\t(qRg)^2*I/I0", fmt="%.6e", delimiter="\t")
            np.savetxt(base + "_Vc_integral.txt", np.c_[c.q, c.integral()],
                       header="q(A-1)\tintegral(q*I/I0)", fmt="%.6e", delimiter="\t")

    def _reset(self):
        self.curves = []
        self.monomer_entry.clear()
        self._update()


if __name__ == "__main__":
    run_standalone(SAXStingApp)
