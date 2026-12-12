"""
SAXSpectations v2.0: fits of models to SAXS data (part of the SAXSier suite).

WORKFLOW
1. "Add Fit Files", or drag and drop them on the window. The residuals appear at once.
2. The check boxes of the table choose the fits to plot. Several models can be compared:
   each fit has its own residuals. Click on a row to highlight its fit.
3. "Save Residuals" writes a copy of each checked file with one more column, the residuals.
   "Save Graph" saves the plots.

FILES
- 4 columns (q, I, error, fit): .fit of CRYSOL, PDB2SAS and MONSA, .fir of DAMMIF, and the
  _06_BIFT_fit / _06_GNOM_fit files of Sexier.
- 3 columns (q, I, fit): .fit of DAMMIF and of the old versions of CRYSOL. They have no error,
  so the residuals cannot be calculated. For DAMMIF, use the .fir file.
- q is shown in A^-1: see "q unit in files". It is not changed in the saved files.

METHODS
- Normalised residual = (I_exp - I_fit) / error. A good fit gives values spread around zero,
  mostly between -3 and +3, without any wave.
- chi2 = mean of the squared residuals. It is 1 for a perfect fit, but only if the errors are
  right. "chi2 (file)" is the value written by the program that made the file.
- Longest run = largest number of neighbouring points on the same side of the fit, and
  p = probability of such a run if the fit is right (test used by CorMap, Franke 2015).
  p < 0.01: the fit and the data differ systematically, whatever the errors are.
"""
import os
import re

from saxs_common import (
    BLUE, DARK_RED, UNITS, set_role, run_standalone, convert_unit, breakable, unique_names,
)
from saxs_plots import new_canvas, cursor_text, log_limits, NumberItem, color_icon, curve_colors

import numpy as np
import matplotlib
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.figure import Figure

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView,
    QLabel, QMainWindow, QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

EXTENSIONS = (".fit", ".fir", ".txt", ".dat")
MAX_RESIDUALS = 6            # plots of residuals that remain readable


###############################################
# One file
###############################################

class FitFile:
    """A fit file. err and residuals are None if the file has no error column."""

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path)
        self.checked = True
        self.color = 'black'
        self.header, rows = [], []
        with open(path, encoding='utf-8', errors='replace') as f:
            for line in f:
                try:
                    values = [float(x) for x in line.split()]
                except ValueError:
                    self.header.append(line)
                    continue
                if values:
                    rows.append(values)
        widths = [len(r) for r in rows]
        width = max(set(widths), key=widths.count) if widths else 0
        if width < 3:
            raise ValueError(f"{self.name}: 3 or 4 columns are needed (q, I, error, fit)")
        self.columns = np.array([r for r in rows if len(r) == width])

        self.i = self.columns[:, 1]
        self.err = self.columns[:, 2] if width > 3 else None
        self.fit = self.columns[:, 3 if width > 3 else 2]
        match = re.search(r"chi\^?2\s*[:=]\s*(\d[\d.eE+-]*)", "".join(self.header), re.IGNORECASE)
        self.file_chi2 = float(match.group(1)) if match else None
        self.residuals = self.chi2 = None
        self.run = self.p = None
        if self.err is not None:
            self.run, self.p = longest_run(self.i - self.fit)
            # A point without a positive error has no residual
            self.residuals = (self.i - self.fit) / np.where(self.err > 0, self.err, np.nan)
            if np.isfinite(self.residuals).any():
                self.chi2 = float(np.nanmean(self.residuals**2))

    def set_unit(self, unit):
        """Returns True if q was converted."""
        data, converted = convert_unit(self.columns, unit)
        self.q = data[:, 0]
        return converted

    def save_residuals(self):
        """Writes the file with the residuals as 5th column. Returns the new path."""
        base, extension = os.path.splitext(self.path)
        path = f"{base}-residuals{extension}"
        with open(path, 'w', encoding='utf-8') as f:
            f.writelines(self.header)
            np.savetxt(f, np.c_[self.columns[:, :4], self.residuals], fmt='%14.6e')
        return path


def longest_run(differences):
    """
    (n, p): longest run of points with the same sign, and probability of a run at least
    as long if the signs were random.
    """
    signs = np.sign(differences[differences != 0])
    if len(signs) < 2:
        return len(signs), 1.0
    changes = np.flatnonzero(np.diff(signs)) + 1
    run = int(np.diff(np.concatenate(([0], changes, [len(signs)]))).max())
    # Same problem as a run of k = run - 1 heads in n - 1 tosses of a coin
    k, n = run - 1, len(signs) - 1
    if k == 0:
        return run, 1.0
    none = np.ones(n + 1)            # none[j]: probability of no such run in j tosses
    none[k] = 1 - 0.5**k
    for j in range(k + 1, n + 1):
        none[j] = none[j - 1] - none[j - k - 1] * 0.5**(k + 1)
    return run, float(np.clip(1 - none[n], 0, 1))


###############################################
# Plot
###############################################

def _same_data(a, b):
    return len(a.i) == len(b.i) and np.allclose(a.q, b.q, rtol=1e-3) and np.allclose(a.i, b.i, rtol=1e-3)


def draw_fits(fig, fits, selected=None, shifted=False, log_q=False):
    """Data and fits, with one plot of residuals for each fit."""
    with_residuals = [f for f in fits if f.residuals is not None]
    shown = with_residuals[:MAX_RESIDUALS]
    if selected in with_residuals and selected not in shown:
        shown[-1] = selected
    n = len(shown)
    if n:
        axes = fig.subplots(n + 1, 1, sharex=True, height_ratios=[max(3, 1.2 * n)] + [1] * n)
        ax, res_axes = axes[0], axes[1:]
    else:
        ax, res_axes = fig.subplots(), []

    drawn, limits = [], []
    for k, f in enumerate(fits):
        # Shifted: each curve starts 10 times lower than the previous one
        factor = 10.0**(-k) / np.median(np.abs(f.fit[:20])) if shifted else 1
        color = f.color if len(fits) > 1 else DARK_RED
        # The same data are drawn only once, in grey if several models are compared
        if shifted or not any(_same_data(f, other) for other in drawn):
            ax.plot(f.q, f.i * factor, 'o', ms=3, alpha=0.5, color='grey' if len(fits) > 1 else BLUE,
                    label='exp.' if not drawn else None)
            drawn.append(f)
        chosen = f is selected
        chi2 = f" (χ² = {f.chi2:.2f})" if f.chi2 is not None else ""
        name = f.name if len(f.name) <= 45 else f.name[:42] + "..."     # the model is named first
        ax.plot(f.q, f.fit * factor, color=color, lw=2.8 if chosen else 1.5, zorder=6 if chosen else 5,
                alpha=0.5 if selected and not chosen else 1, label=name + chi2)
        if np.any(f.i > 0):
            limits.append(np.array(log_limits(f.i)) * factor)
    ax.set_yscale('log')
    if log_q:
        ax.set_xscale('log')
    if limits:
        ax.set_ylim(min(low for low, _ in limits), max(high for _, high in limits))
    ax.set(title='Fit to the data', ylabel='I(q), shifted' if shifted else 'I(q)')
    ax.grid(True, alpha=0.5)
    if len(fits) <= 12:
        ax.legend(fontsize=8)

    if n:
        # Same scale for all the residuals, so that they can be compared
        values = np.abs(np.concatenate([f.residuals[np.isfinite(f.residuals)] for f in shown]))
        top = max(4.0, 1.1 * np.percentile(values, 99.5)) if len(values) else 4.0
    for res_ax, f in zip(res_axes, shown):
        res_ax.axhspan(-3, 3, color='grey', alpha=0.12)
        res_ax.axhline(0, color='grey', lw=1)
        res_ax.plot(f.q, f.residuals, '.', ms=3, color=f.color)
        res_ax.set_ylim(-top, top)
        res_ax.set_ylabel('Res/σ')
        res_ax.grid(True, alpha=0.5)
    (res_axes[-1] if n else ax).set_xlabel('q (Å⁻¹)')


###############################################
# Main window
###############################################

class Toolbar(NavigationToolbar2QT):
    """Only the tools to move and zoom: "Save Graph" saves the figure."""
    toolitems = [item for item in NavigationToolbar2QT.toolitems
                 if item[0] in ("Home", "Back", "Forward", "Pan", "Zoom")]


COLUMNS = ["File", "χ²", "χ² (file)", "Longest run", "p", "Points"]


class SAXSpectationApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("JMB-Scripts: SAXSpectations v2.0, fits and residuals")
        self.setAcceptDrops(True)
        self.fits = []
        self._build_ui()
        screen = self.screen().availableGeometry()
        self.resize(min(1250, int(screen.width() * 0.95)), min(900, int(screen.height() * 0.92)))
        self._update()

    # --- Interface ---

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)

        self.canvas = new_canvas(self._show_cursor)
        self.toolbar = Toolbar(self.canvas, self, coordinates=False)
        self.toolbar.setIconSize(QSize(18, 18))
        plots = QWidget()
        column = QVBoxLayout(plots)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.toolbar)
        column.addWidget(self.canvas, stretch=1)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSortIndicator(-1, Qt.AscendingOrder)      # order of loading until a title is clicked
        self.table.itemChanged.connect(self._on_check)
        self.table.itemSelectionChanged.connect(self._on_selection)

        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(plots)
        splitter.addWidget(self.table)
        splitter.setSizes([680, 170])
        splitter.setCollapsible(0, False)
        layout.addWidget(self._build_controls())
        layout.addWidget(splitter, stretch=1)

    def _build_controls(self):
        panel = QFrame()
        panel.setFixedWidth(250)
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
                row.addWidget(w)
            box.addLayout(row)

        def hint():
            w = set_role(QLabel(), "hint")
            w.setWordWrap(True)
            box.addWidget(w)
            return w

        box.addWidget(button("Add Fit Files", self._browse_files))
        self.unit_combo = QComboBox()
        self.unit_combo.addItems(UNITS)
        self.unit_combo.activated.connect(self._on_unit_changed)
        add_row(QLabel("q unit in files:"), self.unit_combo)
        self.files_label = hint()
        add_row(button("Check All", lambda: self._check_all(True), "secondary"),
                button("None", lambda: self._check_all(False), "secondary"))
        self.remove_button = button("Remove Selected", self._remove_selected, "secondary")
        box.addWidget(self.remove_button)

        box.addSpacing(8)
        box.addWidget(QLabel("<b>View</b>"))
        self.shift_checkbox = QCheckBox("Shift the curves")
        self.log_q_checkbox = QCheckBox("log(I) vs log(q)")
        for checkbox in (self.shift_checkbox, self.log_q_checkbox):
            checkbox.toggled.connect(lambda: self._draw())
            box.addWidget(checkbox)

        box.addSpacing(8)
        box.addWidget(QLabel("<b>Output (checked files)</b>"))
        self.residuals_button = button("Save Residuals", self._save_residuals)
        self.graph_button = button("Save Graph", self._save_graph)
        box.addWidget(self.residuals_button)
        box.addWidget(self.graph_button)
        self.saved_label = hint()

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
        return [p for p in paths if p.lower().endswith(EXTENSIONS)]

    def _browse_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Fit Files", "", "Fit Files (*.fit *.fir);;All Files (*.*)")
        if paths:
            self.add_files(paths)

    def add_files(self, paths):
        known, problems = {f.path for f in self.fits}, []
        for path in map(os.path.abspath, paths):
            if path in known:
                continue
            try:
                fit = FitFile(path)
            except (OSError, ValueError) as e:
                problems.append(str(e))
                continue
            fit.set_unit(self.unit_combo.currentText())
            known.add(path)
            self.fits.append(fit)
        self._name_fits()
        self._update()
        if problems:
            QMessageBox.warning(self, "Some files could not be read", "\n".join(problems[:15]))

    def _name_fits(self):
        names = unique_names([f.path for f in self.fits])
        for f, name, color in zip(self.fits, names, curve_colors(len(self.fits))):
            f.name, f.color = name, color

    def _on_unit_changed(self):
        for f in self.fits:
            f.set_unit(self.unit_combo.currentText())
        self._update()

    def _selected(self):
        rows = {item.row() for item in self.table.selectedItems()}
        return [self.table.item(r, 0).data(Qt.UserRole) for r in sorted(rows)]

    def _remove_selected(self):
        removed = self._selected()
        self.fits = [f for f in self.fits if f not in removed]
        self._name_fits()
        self._update()

    def _check_all(self, checked):
        for f in self.fits:
            f.checked = checked
        self._update()

    def _on_check(self, item):
        if item.column() == 0:
            item.data(Qt.UserRole).checked = item.checkState() == Qt.Checked
            self._enable_buttons()
            self._draw()

    def _on_selection(self):
        self._enable_buttons()
        self._draw()

    # --- Display ---

    def _checked(self):
        return [f for f in self.fits if f.checked]

    def _update(self):
        self._fill_table()
        self.saved_label.setText("")
        lines = [f"{len(self.fits)} file(s)" if self.fits else "Drag and drop files here"]
        without = sum(f.err is None for f in self.fits)
        if without:
            lines.append(f"{without} without errors: no residuals")
        if sum(f.residuals is not None for f in self.fits) > MAX_RESIDUALS:
            lines.append(f"At most {MAX_RESIDUALS} plots of residuals are shown")
        self.files_label.setText("\n".join(lines))
        self._draw()

    def _fill_table(self):
        selected = self._selected()
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self.fits))
        for row, f in enumerate(self.fits):
            item = QTableWidgetItem(f.name)
            item.setIcon(color_icon(f.color))
            item.setData(Qt.UserRole, f)
            item.setToolTip(f.path)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if f.checked else Qt.Unchecked)
            self.table.setItem(row, 0, item)
            cells = [(f"{v:.3f}", v) if v is not None else ("-", np.inf) for v in (f.chi2, f.file_chi2)]
            if f.p is None:
                cells += [("-", np.inf), ("-", np.inf)]
            else:
                cells += [(str(f.run), f.run), (f"{f.p:.2g}" if f.p > 1e-10 else "< 1e-10", f.p)]
            cells.append((str(len(f.i)), len(f.i)))
            for column, (text, value) in enumerate(cells, start=1):
                cell = NumberItem(text, value)
                if column == 4 and value < 0.01:
                    cell.setForeground(Qt.red)
                    cell.setToolTip("The fit and the data differ systematically")
                self.table.setItem(row, column, cell)
        self.table.setSortingEnabled(True)
        self.table.clearSelection()
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).data(Qt.UserRole) in selected:
                for column in range(len(COLUMNS)):
                    self.table.item(row, column).setSelected(True)
        self.table.blockSignals(False)
        self._enable_buttons()

    def _enable_buttons(self):
        self.remove_button.setEnabled(bool(self._selected()))
        self.graph_button.setEnabled(bool(self._checked()))
        self.residuals_button.setEnabled(any(f.residuals is not None for f in self._checked()))

    def _draw_in(self, fig, font_size, selected=None):
        with matplotlib.rc_context({'font.size': font_size}):
            draw_fits(fig, self._checked(), selected,
                      self.shift_checkbox.isChecked(), self.log_q_checkbox.isChecked())

    def _draw(self):
        fig = self.canvas.figure
        fig.clear()
        if self._checked():
            selected = [f for f in self._selected() if f.checked]
            self._draw_in(fig, 10, selected[0] if len(selected) == 1 else None)
        self.toolbar.update()             # forgets the zoom of the previous plot
        self.canvas.draw_idle()

    # --- Output ---

    def _save_residuals(self):
        saved, skipped = [], 0
        try:
            for f in self._checked():
                # Files that already hold the residuals are not copied again
                if f.residuals is None or f.columns.shape[1] > 4:
                    skipped += 1
                else:
                    saved.append(f.save_residuals())
        except OSError as e:
            QMessageBox.critical(self, "Save Error", str(e))
            return
        text = f"{len(saved)} file(s) saved, next to the originals"
        if len(saved) == 1:
            text = f"Saved: {os.path.basename(saved[0])}"
        if skipped:
            text += f"\n{skipped} skipped (no errors, or residuals already there)"
        self.saved_label.setText(breakable(text))

    def _save_graph(self):
        first = self._checked()[0]
        base = os.path.splitext(first.path)[0]
        default = f"{base}-residuals" if len(self._checked()) == 1 else os.path.join(
            os.path.dirname(first.path), "Fits_Comparison")
        path, _ = QFileDialog.getSaveFileName(self, "Save Graph (PNG and SVG)", default + ".png", "PNG (*.png)")
        if not path:
            return
        base = os.path.splitext(path)[0]
        rows = min(sum(f.residuals is not None for f in self._checked()), MAX_RESIDUALS)
        fig = Figure(figsize=(8, 5 + 1.1 * rows), layout='constrained')
        try:
            self._draw_in(fig, 10)
            fig.savefig(base + ".png", dpi=200)
            fig.savefig(base + ".svg")
        except OSError as e:
            QMessageBox.critical(self, "Save Error", str(e))
            return
        self.saved_label.setText(breakable(f"Saved: {os.path.basename(base)}.png and .svg"))

    def _reset(self):
        self.fits = []
        self._update()


if __name__ == "__main__":
    run_standalone(SAXSpectationApp)
