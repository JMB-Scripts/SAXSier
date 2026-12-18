"""
saxs_plots: plots and widgets shared by the tools that analyse one profile (Ragtime, Sexier).

- PlotTabs   : tabs with the overview and each plot in large size
- MwLimitRow : menu for the upper limit of the Vc integral
- NumberItem, color_icon, curve_colors : for the tables of SAXSting and SAXSpectations

The analysis of a profile is a dictionary:
    q, i, err : the data (q in A^-1)
    fit       : GuinierFit (see saxs_common)
    q_limit   : upper limit of the Vc integral, in A^-1
    mw        : MW in Da
    mw_text   : (optional) text of the box in the Vc plot
    vc_reference, vc_reference_label : (optional) another Vc integral, drawn in grey
    vc_zoom   : (optional) True to zoom on the plateau of the Vc integral
    log_q     : (optional) True for a logarithmic q axis in the form factor
"""
from saxs_common import (
    BLUE, LIGHT_BLUE, RED, DARK_RED, NOTE_BG,
    MW_LIMITS, LIMIT_MANUAL, mw_q_limit, vc_integral,
)

import numpy as np
import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QLineEdit, QSizePolicy, QTableWidgetItem, QTabWidget, QVBoxLayout,
    QWidget,
)

NOTE_BOX = dict(boxstyle='round', fc=NOTE_BG, alpha=0.7)


###############################################
# Plots. Each function draws in the given figure (or part of a figure).
###############################################

def log_limits(i):
    """Limits of a logarithmic I axis: a few points close to zero must not squash the curve."""
    positive = i[i > 0]
    return np.percentile(positive, 2) / 3, positive.max() * 2


def draw_form_factor(fig, r):
    ax = fig.subplots()
    ax.plot(r['q'], r['i'], c=BLUE, lw=1)
    ax.set_yscale('log')
    if r.get('log_q'):
        ax.set_xscale('log')
    ax.set_ylim(*log_limits(r['i']))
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
            transform=ax.transAxes, ha='left', va='bottom', bbox=NOTE_BOX)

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
    level = np.interp(0.2, q, vc_integral(q, i))
    if r.get('vc_zoom') and level > 0:
        ax_int.set_ylim(0.8 * level, 1.4 * level)      # zoom on the plateau of the integral
    ax.grid(True, alpha=0.5)
    ax.set(title='Volume of Correlation', xlabel='q (Å⁻¹)', ylabel='q·I(q)')
    ax.tick_params(axis='y', labelcolor=BLUE)
    ax_int.tick_params(axis='y', labelcolor=RED)
    for a in (ax, ax_int):
        a.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
    handles = [line1, line2]
    if r.get('vc_reference') is not None:
        # Another integral to compare with (SubMe: the automatic baseline)
        line3, = ax_int.plot(q, r['vc_reference'], c='grey', ls='--', lw=1, label=r['vc_reference_label'])
        handles.append(line3)
    ax_int.legend(handles=handles, loc='center right')
    text = r.get('mw_text') or f"MW (q<{r['q_limit']:.2f}): {r['mw'] / 1000:,.1f} kDa"
    ax_int.text(0.96, 0.05, text, transform=ax_int.transAxes, ha='right', va='bottom', bbox=NOTE_BOX)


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
# Widgets
###############################################

def new_canvas(on_motion=None):
    """Canvas whose layout is computed again each time the window is resized."""
    canvas = FigureCanvasQTAgg(Figure(layout='constrained'))
    canvas.setMinimumSize(250, 250)
    canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
    if on_motion:
        canvas.mpl_connect('motion_notify_event', on_motion)
    return canvas


def cursor_text(event):
    """Text for the cursor position."""
    return f"x = {event.xdata:.4g}   y = {event.ydata:.4g}" if event.inaxes else ""


class Toolbar(NavigationToolbar2QT):
    """Only the tools to move and zoom. The saved images always show the whole plot."""
    toolitems = [item for item in NavigationToolbar2QT.toolitems
                 if item[0] in ("Home", "Back", "Forward", "Pan", "Zoom")]

    def __init__(self, canvas, parent):
        super().__init__(canvas, parent, coordinates=False)
        self.setIconSize(QSize(18, 18))


class PlotTabs(QTabWidget):
    """Overview + one tab per plot. Only the visible tab is drawn."""

    def __init__(self, on_motion=None, tabs=None):
        """tabs: list of (name, drawing function, font size); by default those of one profile."""
        super().__init__()
        self.plots = tabs or TABS
        self.result = None
        self.outdated = set()         # tabs to redraw when they are shown
        self.canvases, self.toolbars = [], []
        for name, _, _ in self.plots:
            canvas = new_canvas(on_motion)
            page = QWidget()
            column = QVBoxLayout(page)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(0)
            toolbar = Toolbar(canvas, page)
            column.addWidget(toolbar)
            column.addWidget(canvas, stretch=1)
            self.canvases.append(canvas)
            self.toolbars.append(toolbar)
            self.addTab(page, name)
        self.currentChanged.connect(self._draw_current)

    def show_result(self, result):
        """Plots an analysis; None clears the plots."""
        self.result = result
        self.outdated = set(range(len(self.plots)))
        self._draw_current()

    def _draw_current(self, *_):
        k = self.currentIndex()
        if k not in self.outdated:
            return
        _, draw, font_size = self.plots[k]
        canvas = self.canvases[k]
        with matplotlib.rc_context({'font.size': font_size}):
            canvas.figure.clear()
            if self.result:
                draw(canvas.figure, self.result)
            canvas.draw()
        self.toolbars[k].update()        # the zoom history of the old plot is forgotten
        self.outdated.discard(k)

    def save_overview(self, *paths):
        """Saves the overview. Its size does not depend on the window."""
        if not self.result:
            return
        fig = Figure(figsize=(10, 8), layout='constrained')
        with matplotlib.rc_context({'font.size': 9}):
            draw_overview(fig, self.result)
            for path in paths:
                fig.savefig(path, dpi=200)


class MwLimitRow(QWidget):
    """
    Menu for the upper limit of the Vc integral, with its value in A^-1.
    'changed' is emitted when the user changes the choice or the value;
    the window then calls update_value() and recalculates its MW.
    """
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.value = 0.3
        self.combo = QComboBox()
        self.combo.addItems(MW_LIMITS)
        self.combo.activated.connect(self._on_choice)
        self.entry = QLineEdit()
        self.entry.setFixedWidth(54)
        self.entry.setEnabled(False)
        self.entry.editingFinished.connect(self.changed)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("MW up to q"))
        row.addWidget(self.combo, stretch=1)
        row.addWidget(self.entry)

    def is_manual(self):
        return self.combo.currentText() == LIMIT_MANUAL

    def _on_choice(self):
        self.entry.setEnabled(self.is_manual())
        if self.is_manual():          # starts from the limit used until now
            self.entry.setFocus()
            self.entry.selectAll()
        self.changed.emit()

    def update_value(self, q, i, fit):
        """Calculates the limit for this profile, shows it and returns it."""
        if self.is_manual():
            try:
                value = float(self.entry.text().replace(',', '.'))
            except ValueError:
                value = self.value
            # Not absurdly low, and not beyond the data
            self.value = float(np.clip(value, 0.05, q[-1]))
        else:
            self.value = mw_q_limit(self.combo.currentText(), q, i, fit.i0, fit.rg)
        self.entry.setText(f"{self.value:.3f}")
        return self.value

    def clear(self):
        """Forgets the last profile; a manual limit is kept."""
        if not self.is_manual():
            self.entry.clear()


class NumberItem(QTableWidgetItem):
    """Cell sorted by its value, not by its text."""

    def __init__(self, text, value):
        super().__init__(text)
        self.value = value
        self.setTextAlignment(Qt.AlignCenter)

    def __lt__(self, other):
        return bool(self.value < other.value)


def color_icon(color):
    """Small square with the colour of a curve."""
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(color))
    icon = QIcon(pixmap)
    icon.addPixmap(pixmap, QIcon.Selected)      # same colour when the row is selected
    return icon


def curve_colors(n):
    """n different colours."""
    if n <= 10:
        colors = matplotlib.colormaps['tab10'].colors[:n]
    else:
        colors = matplotlib.colormaps['turbo'](np.linspace(0.03, 0.97, n))
    return [matplotlib.colors.to_hex(c) for c in colors]
