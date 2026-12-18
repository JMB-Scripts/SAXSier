"""
saxs_common: code shared by every tool of the SAXSier suite.

1. Style    : one flat look for all windows (apply_style, set_role, run_standalone)
2. Files    : reading .dat files, q units, frame numbers, output folders (SAXSier/),
               windows opened from another tool
3. Analysis : Guinier fit, automatic Guinier region, MW from Vc, Porod volume

Conventions used everywhere:
- q is in A^-1
- Guinier ranges are given as (imin, imax), indices in the full data array,
  with BOTH ends included.
"""
import os
import re
import sys
from dataclasses import dataclass

# matplotlib must use PySide6 even when PyQt is also installed
os.environ['QT_API'] = 'pyside6'

import numpy as np
from scipy.integrate import cumulative_trapezoid, simpson
from scipy.ndimage import median_filter
from scipy.stats import linregress

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QApplication

###############################################
# 1. Style
###############################################

# Curve colours, the same in every plot
BLUE, LIGHT_BLUE = '#0D92F4', '#77CDFF'
RED, DARK_RED = '#F95454', '#C62E2E'
NOTE_BG = '#F3F3E0'

STYLE_SHEET = """
QMainWindow, QDialog { background-color: #f4f5f7; }
QLabel { color: #1f2933; font-size: 12px; }
QLabel[role="title"] { font-size: 18px; font-weight: bold; }
QLabel[role="hint"] { color: #616e7c; }
QFrame[role="card"] { background-color: #ffffff; border: none; border-radius: 6px; }

QPushButton {
    background-color: #0078d7; color: #ffffff;
    border: none; border-radius: 4px;
    padding: 7px 10px; font-size: 13px;
}
QPushButton:hover { background-color: #1a88e0; }
QPushButton:pressed { background-color: #005a9e; }

QPushButton[role="secondary"], QPushButton[checkable="true"] { background-color: #e1e5ea; color: #1f2933; }
QPushButton[role="secondary"]:hover, QPushButton[checkable="true"]:hover { background-color: #d2d8df; }
QPushButton[role="secondary"]:pressed { background-color: #c0c8d1; }
QPushButton:checked, QPushButton:checked:hover { background-color: #0078d7; color: #ffffff; }

QPushButton[role="danger"] { background-color: #d64545; }
QPushButton[role="danger"]:hover { background-color: #e05a5a; }
QPushButton[role="danger"]:pressed { background-color: #ab2b2b; }

QPushButton:disabled { background-color: #e9ecef; color: #9aa5b1; }

/* Small arrow buttons */
QPushButton[text="<"], QPushButton[text=">"],
QPushButton[text="<<"], QPushButton[text=">>"] { padding: 7px 2px; font-weight: bold; }

QTabWidget::pane { border: none; }
QTabBar::tab {
    background-color: #e1e5ea; color: #1f2933; border: none;
    padding: 6px 12px; margin-right: 2px; font-size: 12px;
    border-top-left-radius: 4px; border-top-right-radius: 4px;
}
QTabBar::tab:selected { background-color: #ffffff; color: #0078d7; font-weight: bold; }

QLineEdit {
    background-color: #ffffff; color: #1f2933;
    border: 1px solid #cbd2d9; border-radius: 4px; padding: 4px;
}
QLineEdit:focus { border-color: #0078d7; }

QGroupBox {
    background-color: #ffffff; border: none; border-radius: 6px;
    margin-top: 20px; padding-top: 4px;
}
QGroupBox::title {
    subcontrol-origin: margin; subcontrol-position: top left;
    padding: 2px; color: #1f2933;
}
"""


def apply_style(app):
    """Gives the application the flat look of the suite (always light, even in macOS dark mode)."""
    app.setStyle("Fusion")
    hints = app.styleHints()
    if hasattr(hints, 'setColorScheme'):  # Qt >= 6.8
        hints.setColorScheme(Qt.ColorScheme.Light)
    app.setStyleSheet(STYLE_SHEET)


def set_role(widget, role):
    """
    Chooses the look of a widget and returns it.
    Buttons: 'secondary' (reset, navigation) or 'danger' (quit); no role = main action (blue).
    Labels : 'title' or 'hint'.   Frames: 'card'.
    """
    widget.setProperty('role', role)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    return widget


def run_standalone(window_class):
    """Runs one tool on its own, with the same look as from the launcher."""
    app = QApplication(sys.argv)
    apply_style(app)
    window = window_class()
    window.show()
    sys.exit(app.exec())


###############################################
# 2. Files
###############################################

def read_dat(path):
    """
    Reads q, I, error from a .dat file and returns an (n, 3) array.
    Headers, footers and NaN/inf lines are skipped. q is NOT converted.
    Raises ValueError if the file holds no usable line.
    """
    rows = []
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3 or parts[0].startswith('#'):
                continue
            try:
                row = [float(x) for x in parts[:3]]
            except ValueError:
                continue
            if np.all(np.isfinite(row)):
                rows.append(row)
    if not rows:
        raise ValueError(f"No usable data in {os.path.basename(path)}")
    return np.array(rows)


def is_nm(q):
    """True if q looks like nm^-1 (maximum above 2)."""
    return np.max(q) > 2.0


UNIT_AUTO, UNIT_A, UNIT_NM = "Auto", "Å⁻¹", "nm⁻¹"
UNITS = [UNIT_AUTO, UNIT_A, UNIT_NM]


def convert_unit(data, unit):
    """Returns (copy of data with q in A^-1, True if q was converted). unit: one of UNITS."""
    data = data.copy()
    convert = unit == UNIT_NM or (unit == UNIT_AUTO and is_nm(data[:, 0]))
    if convert:
        data[:, 0] /= 10.0
    return data, convert


def parse_frame_number(filename):
    """Frame number of a file: the number in {braces}, otherwise the last number of the name."""
    match = re.search(r'\{(\d+)\}', filename)
    if match:
        return int(match.group(1))
    numbers = re.findall(r'\d+', filename)
    return int(numbers[-1]) if numbers else None


def sort_frames(files):
    """
    Sorts a list of (name, data) by frame number. Returns (files, numbers).
    If the numbers are missing or not unique, the frames are numbered 1, 2, 3...
    """
    numbers = [parse_frame_number(name) for name, _ in files]
    if None in numbers or len(set(numbers)) < len(numbers):
        numbers = list(range(1, len(files) + 1))
    order = np.argsort(numbers)
    return [files[k] for k in order], np.array(numbers)[order]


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
        # An average written by Ragtime, or the buffer written by SubMe, is not a frame of the series
        names = [n for n in names if not n.startswith(("average-", "buffer-av-"))]
        for name in names:
            try:
                files.append((name, read_dat(os.path.join(self.directory, name))))
            except (OSError, ValueError) as e:
                print(f"Skipped: {e}")
        self.loading_finished.emit(files)


def unique_names(paths):
    """Names of the files, with the end of the folder when several files have the same name."""
    names = [os.path.basename(p) for p in paths]
    result = []
    for path, name in zip(paths, names):
        same = [p.split(os.sep) for p, other in zip(paths, names) if other == name]
        parts, k = path.split(os.sep), 1
        while k < len(parts) and sum(p[-k:] == parts[-k:] for p in same) > 1:
            k += 1
        result.append(os.sep.join(parts[-k:]))
    return result


def breakable(text):
    """Lets Qt wrap long file names after each underscore."""
    return text.replace('_', '_\u200b')


###############################################
# Output folders
###############################################
# Every tool writes in one SAXSier/ folder, next to the first data opened, with one folder per
# subtraction (or per comparison of SAXSting), and in it one folder per step:
#   SAXSier/Man-BL/1-SubMe/                              subtracted frames
#   SAXSier/Man-BL/2-Ragtime/Peak-756-767/               average-756-767.dat, frames/
#   SAXSier/Man-BL/3-Sexier/average-756-767/             average-756-767_GNOM.out
#   SAXSier/Man-BL/4-Dammif/average-756-767_GNOM/        01/ 02/ ... Damaver-4models/
#   SAXSier/Man-BL-v2/...                                another baseline
#   SAXSier/SAXSting-01/                                 Averaged_Normalized_Curves.dat
# The files used by the next step (.dat, .out) are at the top of each folder; the plots, the
# summary and the text files of the plots are in its report/ subfolder.
# Data that do not come from SAXSier/ get a folder of their own, named after them.

ROOT_NAME = "SAXSier"
SUBME, RAGTIME, SEXIER, DAMMIF = "1-SubMe", "2-Ragtime", "3-Sexier", "4-Dammif"


def saxsier_root(path):
    """The SAXSier/ folder that holds this file or folder, otherwise a new one next to it."""
    path = os.path.abspath(path)
    folder = path
    while True:
        if os.path.basename(folder) == ROOT_NAME and os.path.isdir(folder):
            return folder
        parent = os.path.dirname(folder)
        if parent == folder:
            return os.path.join(os.path.dirname(path), ROOT_NAME)
        folder = parent


def series_name(path):
    """
    Name of the subtraction (or comparison) a file or folder comes from:
    Man-BL-v2 for SAXSier/Man-BL-v2/2-Ragtime/Peak-756-767/average-756-767.dat,
    SAXSting-01 for SAXSier/SAXSting-01/Averaged_Normalized_Curves.dat. None outside SAXSier/.
    """
    path = os.path.abspath(path)
    relative = os.path.relpath(path, saxsier_root(path))
    if relative == os.curdir or relative.startswith(os.pardir):
        return None
    parts = relative.split(os.sep)
    return parts[0] if len(parts) > 1 or os.path.isdir(path) else None


def step_folder(path, step, *names, series):
    """
    SAXSier/<subtraction>/<step>/<names...> for this input; it is not created.
    series: name of the subtraction folder for data that do not come from SAXSier/.
    """
    return os.path.join(saxsier_root(path), series_name(path) or series, step, *names)


def versioned(folder, reuse=None):
    """
    folder, or folder-v2, folder-v3... : the first one that does not exist yet,
    or that reuse(candidate) accepts (same input and settings: it is replaced).
    """
    k = 1
    while True:
        candidate = folder + (f"-v{k}" if k > 1 else "")
        if not os.path.exists(candidate) or (reuse and reuse(candidate)):
            return candidate
        k += 1


def report_folder(folder):
    """The report/ subfolder (created): plots, summary and text files of the plots."""
    path = os.path.join(folder, "report")
    os.makedirs(path, exist_ok=True)
    return path


def write_parameters(folder, tool, rows):
    """
    report/parameters.txt: how the files of this folder were made.
    rows: (name, value) pairs; the input should be the first one.
    """
    from datetime import datetime
    with open(os.path.join(report_folder(folder), "parameters.txt"), 'w', encoding='utf-8') as f:
        f.write(f"Tool\t{tool}\nDate\t{datetime.now():%Y-%m-%d %H:%M}\n")
        for name, value in rows:
            f.write(f"{name}\t{value}\n")


def read_parameters(folder):
    """The (name, value) pairs of report/parameters.txt, without the tool and the date."""
    try:
        with open(os.path.join(folder, "report", "parameters.txt"), encoding='utf-8') as f:
            rows = [line.rstrip("\n").split("\t", 1) for line in f]
    except OSError:
        return None
    return [tuple(r) for r in rows if len(r) == 2 and r[0] not in ("Tool", "Date")]


###############################################
# Windows opened from another tool
###############################################

OPEN_WINDOWS = []     # tool windows opened by the launcher or by an "Open in" button


def open_window(window_class):
    """Opens a tool window and keeps it alive (a window without a reference is deleted)."""
    forget_closed_windows()
    window = window_class()
    OPEN_WINDOWS.append(window)
    window.show()
    window.raise_()
    window.activateWindow()
    return window


def forget_closed_windows():
    """Frees closed windows, except those whose calculation is still running."""
    still_used = []
    for window in OPEN_WINDOWS:
        busy = any(isinstance(v, QThread) and v.isRunning() for v in vars(window).values())
        if window.isVisible() or busy:
            still_used.append(window)
        else:
            window.deleteLater()
    OPEN_WINDOWS[:] = still_used


###############################################
# 3. Analysis
###############################################

@dataclass
class GuinierFit:
    imin: int            # first and last index of the range, both included
    imax: int
    rg: float
    rg_err: float
    i0: float
    i0_err: float
    r2: float
    slope: float
    intercept: float
    qmin_rg: float
    qmax_rg: float
    q: np.ndarray          # points used in the fit (I > 0 only)
    ln_i: np.ndarray
    ln_fit: np.ndarray
    residuals: np.ndarray  # (ln I - fit) / sigma(ln I); NaN where the error is not > 0


def guinier_fit(q, i, err, imin, imax):
    """
    Fits ln I = ln I0 - (Rg^2/3) q^2 between indices imin and imax (both included).
    Raises ValueError with a readable message if the fit is not possible.
    """
    if not 0 <= imin < imax < len(q):
        raise ValueError(f"Guinier range {imin}-{imax} is outside the data (0-{len(q) - 1}).")
    part = slice(imin, imax + 1)
    ok = i[part] > 0
    if np.count_nonzero(ok) < 3:
        raise ValueError("Not enough points with I > 0 in the Guinier range.")
    qf, yf, ef = q[part][ok], i[part][ok], err[part][ok]
    ln_i = np.log(yf)
    res = linregress(qf**2, ln_i)
    if not res.slope < 0:
        raise ValueError("Guinier fit failed: the slope is not negative.")

    rg, i0 = np.sqrt(-3 * res.slope), np.exp(res.intercept)
    ln_fit = res.slope * qf**2 + res.intercept
    # sigma(ln I) = sigma(I) / I
    sigma = np.where(ef > 0, ef, np.nan) / yf
    return GuinierFit(
        imin=imin, imax=imax,
        rg=rg, rg_err=1.5 * res.stderr / rg,      # Rg = sqrt(-3 s)  ->  dRg = 3 ds / (2 Rg)
        i0=i0, i0_err=i0 * res.intercept_stderr,
        r2=res.rvalue**2, slope=res.slope, intercept=res.intercept,
        qmin_rg=q[imin] * rg, qmax_rg=q[imax] * rg,
        q=qf, ln_i=ln_i, ln_fit=ln_fit, residuals=(ln_i - ln_fit) / sigma,
    )


def find_guinier_region(q, i, min_pts=5, max_pts=160, max_start=40,
                        qmax_rg_range=(1.1, 1.5), qmin_rg_max=0.8):
    """
    Sexier's automatic search: tries every window and keeps the best score,
    r^8 + (1 - |qmax.Rg - 1.3|).
    Returns (imin, imax, score), or None if no window is acceptable.
    """
    index = np.flatnonzero(i > 0)
    if len(index) <= min_pts:
        return None
    qs = q[index]
    x, y = qs**2, np.log(i[index])
    # Centred values keep the running sums accurate
    xc, yc = x - x.mean(), y - y.mean()
    sx, sy, sxx, syy, sxy = (np.concatenate(([0.0], np.cumsum(v)))
                             for v in (xc, yc, xc * xc, yc * yc, xc * yc))
    best = None
    for size in range(min_pts, min(max_pts, len(qs))):
        start = np.arange(min(max_start, len(qs) - size))
        end = start + size
        dx, dy = sx[end] - sx[start], sy[end] - sy[start]
        vxx = sxx[end] - sxx[start] - dx * dx / size
        vyy = syy[end] - syy[start] - dy * dy / size
        vxy = sxy[end] - sxy[start] - dx * dy / size
        with np.errstate(invalid='ignore', divide='ignore'):
            rg = np.sqrt(-3 * vxy / vxx)
            r2 = vxy**2 / (vxx * vyy)
            qmax_rg = qs[end - 1] * rg
            score = r2**4 + 1 - np.abs(qmax_rg - 1.3)
            ok = ((qmax_rg >= qmax_rg_range[0]) & (qmax_rg <= qmax_rg_range[1])
                  & (qs[start] * rg <= qmin_rg_max) & np.isfinite(score))
        if not ok.any():
            continue
        k = int(np.argmax(np.where(ok, score, -np.inf)))
        if best is None or score[k] > best[2]:
            best = (int(index[k]), int(index[k + size - 1]), float(score[k]))
    return best


def mw_from_vc(q, i, i0, rg, q_limit=0.3):
    """MW (Da) of a protein from the volume of correlation, integrated up to q_limit. 0 if impossible."""
    m = q <= q_limit
    if np.count_nonzero(m) < 2 or rg <= 0 or i0 <= 0:
        return 0.0
    integral = simpson(i[m] * q[m], x=q[m])
    if integral <= 0:
        return 0.0
    return (i0 / integral)**2 / rg / 0.1231


# Choices for the upper limit of the Vc integral
LIMIT_DEFAULT, LIMIT_8RG, LIMIT_LOG, LIMIT_MANUAL = "Default (0.3)", "8/Rg", "log(I0/I(q))", "Manual"
MW_LIMITS = [LIMIT_DEFAULT, LIMIT_8RG, LIMIT_LOG, LIMIT_MANUAL]


def mw_q_limit(choice, q, i, i0, rg):
    """
    Upper q limit (A^-1) of the Vc integral for one of the automatic choices:
    - Default      : 0.3
    - 8/Rg         : kept between 0.1 and 0.5, as in BioXTAS RAW
    - log(I0/I(q)) : q where log10(I0/I) reaches 2.25, kept between 0.1 and 0.5, as in RAW.
                     Here the curve is smoothed and the FIRST crossing is used, otherwise
                     a noisy point at high q can be picked.
    The result never exceeds the last q of the data.
    """
    if choice == LIMIT_DEFAULT:
        limit = 0.3
    elif choice == LIMIT_8RG:
        limit = np.clip(8 / rg, 0.1, 0.5)
    elif choice == LIMIT_LOG:
        below = np.flatnonzero(median_filter(i, size=21, mode='nearest') <= i0 / 10**2.25)
        limit = np.clip(q[below[0]] if len(below) else 0.5, 0.1, 0.5)
    else:
        raise ValueError(f"No automatic q limit for '{choice}'")
    return float(min(limit, q[-1]))


def vc_integral(q, i):
    """Running integral of q.I(q), for the Vc plot."""
    return cumulative_trapezoid(i * q, q, initial=0)


# Volume of a dry protein (A^3) per Dalton, i.e. a density of 0.83 kDa/nm^3
PROTEIN_A3_PER_DA = 1.2


def porod(q, i, i0, rg):
    """
    Returns (apparent Porod volume, corrected volume, MW in Da), volumes in A^3.

    The invariant is integrated up to q = 8/Rg (between 0.1 and 0.5 A^-1). The volume
    obtained this way is much larger than the dry volume of the protein, so it cannot be
    divided directly by 1.2. It is first corrected with the empirical relation of SAXSMoW
    (Fischer et al. 2010), with the coefficients used in BioXTAS RAW.
    Valid for folded proteins only. (0, 0, 0) if impossible.
    """
    limit = mw_q_limit(LIMIT_8RG, q, i, i0, rg)
    m = q <= limit
    if limit < 0.1 or np.count_nonzero(m) < 2:
        return 0.0, 0.0, 0.0
    invariant = simpson(q[m]**2 * i[m], x=q[m])
    if invariant <= 0:
        return 0.0, 0.0, 0.0
    apparent = 2 * np.pi**2 * i0 / invariant
    x = q[m][-1]
    a = -2.114e6 * x**4 + 2.920e6 * x**3 - 1.472e6 * x**2 + 3.349e5 * x - 3.577e4
    b = 12.09 * x**3 - 9.39 * x**2 + 3.03 * x + 0.29
    corrected = max(a + b * apparent, 0.0)
    return apparent, corrected, corrected / PROTEIN_A3_PER_DA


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
