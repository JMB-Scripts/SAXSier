"""
Dammif v1.0: ab initio models with DAMMIF, DAMAVER and DAMMIN (part of the SAXSier suite).
It replaces the scripts 01-Dammif-Start, 02-Dammif-Analysis and 03-Dammif-Damaver.

WORKFLOW
1. "Choose P(r) File", or drag and drop it: a GNOM .out file (Sexier writes one when its P(r)
   method is GNOM). The models already calculated from this file are shown again.
2. "Start DAMMIF" adds models. Several are calculated at the same time; the others wait.
   10 models are a minimum, 20 are better.
3. "Average (DAMAVER)" superimposes and averages the checked models. With "Then refine with
   DAMMIN", the average is the starting point of a last model, which fits the data
   (an average does not fit them).
4. Click on a row to see its fit and its shape. "Open in ..." shows it in PyMOL or ChimeraX.

FILES, in <name>_Dammif next to the .out file
- <name>.out      : copy of the P(r) file
- 01, 02...       : one folder per model (01-1.cif = model, 01.fir = fit to the data)
- Damaver-1-10    : average of models 1 to 10. damaver-global-damaver.cif = volume occupied by
                    all the models, damaver-global-damfilt.cif = most occupied part,
                    man-1.cif = model refined by DAMMIN, man.fir = its fit
The folders made by the old scripts are recognised: new models are added to them.

METHODS
- chi2 compares the model with the experimental data (.fir file). Good models all have nearly the
  same chi2: it cannot be used to choose between them. Their similarity is the useful criterion.
- Similarity: distance between two superimposed models, as given by DAMAVER. 0 = identical.
  ICP is the default method of DAMAVER; NSD is the older one, about 1 or less for similar models.
  Values of the two methods cannot be compared.
- Cluster: group of similar models found by DAMAVER. Several clusters mean that several different
  shapes explain the data.
- The star marks the most representative model, the closest to all the others.
- A SAXS curve does not distinguish a shape from its mirror image. DAMAVER tries both.
"""
import glob
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import count

from saxs_common import BLUE, DARK_RED, set_role, run_standalone, breakable, UNIT_AUTO
from saxs_plots import PlotTabs, NumberItem, color_icon, cursor_text, curve_colors, log_limits
from saxs_atsas import AtsasError, external_env, find_atsas, read_gnom
from SAXSpectation import FitFile

import numpy as np
import matplotlib
from matplotlib.collections import EllipseCollection
from matplotlib.figure import Figure

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView,
    QLabel, QMainWindow, QMessageBox, QPushButton, QSpinBox, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

SYMMETRIES = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8",
              "P22", "P32", "P42", "P52", "P62", "P222"]
ANISOMETRIES = {"Unknown": None, "Prolate": "P", "Oblate": "O"}
METHODS = ["ICP", "NSD"]
WAITING, RUNNING, DONE, FAILED, UNFINISHED = "waiting", "running", "done", "failed", "unfinished"


###############################################
# Files
###############################################

class BeadModel:
    """Positions and radius of the beads of a .cif file, and the values in its header."""

    def __init__(self, path):
        self.info, columns, beads = {}, [], []
        with open(path, encoding='utf-8', errors='replace') as f:
            for line in f:
                if line.startswith("ATOM"):
                    beads.append(line.split())
                elif line.startswith("_atom_site."):
                    columns.append(line.split()[0].split(".")[1])
                elif not beads:
                    match = re.match(r"'([^']+)'\s+('[^']*'|\S+)\s*$", line)
                    if match:
                        self.info[match.group(1)] = match.group(2).strip("' ")
                    elif "_atom_model.value" in line and len(line.split()) == 2:
                        self.info['Dummy atom radius'] = line.split()[1]
        try:
            use = [columns.index(f"Cartn_{axis}") for axis in "xyz"]
            self.xyz = np.array([[b[k] for k in use] for b in beads], dtype=float)
            self.radius = float(self.info.get('Dummy atom radius', 2.0))
        except (ValueError, IndexError):
            self.xyz = np.empty((0, 3))
        if not len(self.xyz):
            raise ValueError(f"{os.path.basename(path)}: no model in this file")

    def value(self, name):
        try:
            return float(self.info[name])
        except (KeyError, ValueError):
            return None


class Entry:
    """One row of the table: a DAMMIF model, or the average made by DAMAVER."""

    def __init__(self, folder, name, state):
        self.name, self.state = name, state
        self.path = os.path.join(folder, name)
        self.is_average = name.startswith("Damaver")
        self.checked = not self.is_average
        self.color = 'black'
        self.message = ""                     # reason of a failure
        self.fit = self.model = self.envelope = self.similarity = None
        self.symmetry = self.mode = ""

    def file(self, name):
        return os.path.join(self.path, name)

    def load(self):
        """Reads the files. Raises OSError or ValueError if the model is not complete."""
        if self.is_average:
            self.similarity = Similarity(self.path)
            self.envelope = BeadModel(self.file("damaver-global-damaver.cif"))
            refined = os.path.exists(self.file("man-1.cif"))
            self.model = BeadModel(self.file("man-1.cif" if refined else "damaver-global-damfilt.cif"))
            self.message = "refined" if refined else "average"
            fit_file = self.file("man.fir")
        else:
            self.model = BeadModel(self.file(f"{self.name}-1.cif"))
            self.symmetry = self.model.info.get('Particle symmetry', "").upper()
            with open(self.file(f"{self.name}.log"), encoding='utf-8', errors='replace') as f:
                match = re.search(r"Configuration mode \.+ : (\w+)", f.read())
            self.mode = match.group(1) if match else ""
            fit_file = self.file(f"{self.name}.fir")
        if os.path.exists(fit_file):
            self.fit = FitFile(fit_file)
            self.fit.set_unit(UNIT_AUTO)
        self.state = DONE

    def steps(self):
        """R factor after each step, read in the log of DAMMIF: progress of the calculation."""
        try:
            with open(self.file(f"{self.name}.log"), encoding='utf-8', errors='replace') as f:
                return [float(x) for x in re.findall(r"^ Rf:\s*([\d.]+)", f.read(), re.MULTILINE)]
        except (OSError, ValueError):
            return []


class Similarity:
    """Results of DAMAVER: distances between the models, clusters, most representative model."""

    def __init__(self, folder):
        with open(os.path.join(folder, "damaver-distances.txt"), encoding='utf-8', errors='replace') as f:
            text = f.read()
        # Names such as 01-1.cif, in the order of the matrix
        self.names = [n.removesuffix("-1.cif") for n in re.findall(r"^\s*\d+\s+(\S+\.cif)\s*$", text, re.M)]
        n = len(self.names)
        rows = [line.split() for line in text.partition("Mean value")[0].splitlines()]
        self.matrix = np.array([r[2:] for r in rows if len(r) == n + 2 and r[0].isdigit()], dtype=float)
        match = re.search(r"Mean value of (\w+):\s+([\d.]+)", text)
        if not match or self.matrix.shape != (n, n) or n < 2:
            raise ValueError(f"{os.path.basename(folder)}: damaver-distances.txt could not be read")
        self.method, self.mean = match.group(1).upper(), float(match.group(2))
        self.model_means = dict(zip(self.names, self.matrix.sum(axis=1) / (n - 1)))
        self.clusters = {}
        for path in sorted(glob.glob(os.path.join(glob.escape(folder), "damaver-cluster*-summary.txt"))):
            number = int(re.search(r"cluster(\d+)-summary", path).group(1))
            for name in self._included(path)[0]:
                self.clusters[name] = number
        self.representative = self._included(os.path.join(folder, "damaver-global-summary.txt"))[1]

    @staticmethod
    def _included(path):
        with open(path, encoding='utf-8', errors='replace') as f:
            text = f.read()
        best = re.search(r"Most representative:\s+(\S+)", text)
        names = re.findall(r"^\s*\d+\s+Included\s+(\S+)", text, re.M)
        return [n.removesuffix("-1.cif") for n in names], best.group(1).removesuffix("-1.cif") if best else None

    def order(self):
        """Order of the models in the plot: the clusters are grouped."""
        return sorted(range(len(self.names)),
                      key=lambda k: (self.clusters.get(self.names[k], 999), self.names[k]))


def _run_folders(folder):
    """Names of the folders 01, 02... in the order of the numbers."""
    try:
        names = [n for n in os.listdir(folder)
                 if re.fullmatch(r"\d{2,}", n) and os.path.isdir(os.path.join(folder, n))]
    except OSError:
        return []
    return sorted(names, key=int)


def _same_content(a, b):
    with open(a, 'rb') as fa, open(b, 'rb') as fb:
        return fa.read() == fb.read()


def work_folder(out):
    """
    Folder of the models of this P(r) file: <name>_Dammif, which may not exist yet.
    A file changed since the last calculation gets a new folder: models made from different
    P(r) must not be averaged together.
    """
    folder, name = os.path.split(out)
    stem = os.path.splitext(name)[0]
    if re.fullmatch(re.escape(stem) + r"_Dammif(-v\d+)?", os.path.basename(folder)):
        return folder
    # Folder made by the old scripts, with the models next to the P(r) file
    for run in _run_folders(folder):
        try:
            source = BeadModel(os.path.join(folder, run, f"{run}-1.cif")).info.get('Experimental data', "")
        except (OSError, ValueError):
            continue
        if re.split(r"[\\/]", source)[-1] == name:
            return folder
    for k in count(1):
        candidate = os.path.join(folder, f"{stem}_Dammif" + (f"-v{k}" if k > 1 else ""))
        copy = os.path.join(candidate, name)
        if not os.path.exists(candidate) or (os.path.exists(copy) and _same_content(out, copy)):
            return candidate


def list_entries(folder):
    """Models and averages already in the folder."""
    averages = [p for p in glob.glob(os.path.join(glob.escape(folder), "Damaver-*")) if os.path.isdir(p)]
    names = [os.path.basename(p) for p in sorted(averages, key=os.path.getmtime)] + _run_folders(folder)
    entries = [Entry(folder, name, UNFINISHED) for name in names]
    for entry in entries:
        try:
            entry.load()
        except (OSError, ValueError) as e:
            entry.checked = False
            entry.message = str(e)
    return entries


###############################################
# Calculations
###############################################

def _last_line(error):
    lines = str(error).strip().splitlines()
    return lines[-1].strip() if lines else "unknown error"


class DammifThread(QThread):
    """Calculates the models, a few at a time. 'changed' gives the name of the model and its state."""
    changed = Signal(str, str, str)

    def __init__(self, folder, out_name, names, options, parallel):
        super().__init__()
        self.folder, self.out_name, self.names = folder, out_name, names
        self.options, self.parallel = options, parallel
        self.abort = threading.Event()

    def run(self):
        with ThreadPoolExecutor(self.parallel) as pool:
            list(pool.map(self._one_model, self.names))

    def _one_model(self, name):
        if self.abort.is_set():
            return
        path = os.path.join(self.folder, name)
        try:
            os.mkdir(path)
        except OSError as e:                  # never touches a folder that already exists
            self.changed.emit(name, FAILED, str(e))
            return
        try:
            self.changed.emit(name, RUNNING, "")
            # DAMAVER requires the same path to the data in all the models: always ../<name>.out
            find_atsas().run("dammif", f"--prefix={name}", *self.options, f"../{self.out_name}",
                             cwd=path, abort=self.abort)
        except (AtsasError, OSError) as e:
            shutil.rmtree(path, ignore_errors=True)          # incomplete model
            if not self.abort.is_set():
                self.changed.emit(name, FAILED, _last_line(e))
            return
        self.changed.emit(name, DONE, "")


class DamaverThread(QThread):
    """DAMAVER on the chosen models, then DAMMIN if a symmetry is given."""
    phase = Signal(str)

    def __init__(self, folder, out_name, name, models, method, symmetry):
        super().__init__()
        self.folder, self.out_name, self.name, self.models = folder, out_name, name, models
        self.method, self.symmetry = method, symmetry
        self.abort = threading.Event()
        self.error = ""

    def run(self):
        path = os.path.join(self.folder, self.name)
        averaged = False
        try:
            os.mkdir(path)
        except OSError as e:
            self.error = str(e)
            return
        try:
            files = [f"{m}-1.cif" for m in self.models]
            for model, file in zip(self.models, files):
                shutil.copyfile(os.path.join(self.folder, model, file), os.path.join(path, file))
            atsas = find_atsas()
            self.phase.emit("DAMAVER: superimposing the models...")
            atsas.run("damaver", f"--method={self.method}", *files, cwd=path, abort=self.abort)
            averaged = True
            if self.symmetry:
                self.phase.emit("DAMMIN: refining the average...")
                atsas.run("dammin", f"../{self.out_name}", "--mo=S", f"--sy={self.symmetry}", "--lo=man",
                          "--svfile=damaver-global-damstart.cif", cwd=path, abort=self.abort)
        except (AtsasError, OSError) as e:
            if not self.abort.is_set():
                self.error = ("DAMMIN: " if averaged else "DAMAVER: ") + _last_line(e)
            if not averaged:
                shutil.rmtree(path, ignore_errors=True)


###############################################
# Plots. r: dictionary with gnom, models, shown (entry) and average (entry)
###############################################

def draw_fit(fig, r):
    """Fits of all the models to the data, and residuals of the model shown."""
    fits = [e for e in r['models'] if e.fit]
    shown = r['shown'] if r['shown'] and r['shown'].fit else None
    ax, ax_res = fig.subplots(2, 1, sharex=True, height_ratios=[3, 1])
    ax.set(title='Fit to the data', ylabel='I(q)')
    ax_res.set(xlabel='q (Å⁻¹)', ylabel='Res/σ')
    reference = shown or (fits[0] if fits else None)
    if reference:
        f = reference.fit
        ax.plot(f.q, f.i, 'o', ms=2, alpha=0.5, color=BLUE, label='exp.')
        ax.set_ylim(*log_limits(f.i))
        for e in fits:
            ax.plot(e.fit.q, e.fit.fit, color='grey', lw=0.8, alpha=0.6)
    elif r['gnom']:
        g = r['gnom']
        ax.plot(g['q'], g['i'], 'o', ms=2, alpha=0.5, color=BLUE, label='exp.')
        ax.plot(g['q'], g['fit'], color=DARK_RED, label='P(r) fit')
        ax.set_ylim(*log_limits(g['i']))
        ax_res.plot(g['q'], (g['i'] - g['fit']) / g['err'], '.', ms=2, color=BLUE)
    if shown:
        chi2 = shown.fit.chi2 if shown.fit.chi2 is not None else shown.fit.file_chi2
        text = f" (χ² = {chi2:.2f})" if chi2 is not None else ""
        ax.plot(shown.fit.q, shown.fit.fit, color=DARK_RED, label=shown.name + text, zorder=5)
        if shown.fit.residuals is not None:
            ax_res.plot(shown.fit.q, shown.fit.residuals, '.', ms=2, color=BLUE)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.5)
    if reference or r['gnom']:
        ax.legend(loc='upper right')
    ax_res.axhspan(-3, 3, color='grey', alpha=0.12)
    ax_res.axhline(0, color='grey', lw=1)


def draw_pr(fig, r):
    ax = fig.subplots()
    ax.set(title='P(r)', xlabel='r (Å)', ylabel='P(r)')
    g = r['gnom']
    if not g:
        return
    d = g['details']
    ax.fill_between(g['r'], g['pr'] - g['pr_err'], g['pr'] + g['pr_err'], color=BLUE, alpha=0.25, lw=0)
    ax.plot(g['r'], g['pr'], color=BLUE)
    ax.axhline(0, color='grey', lw=1)
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
    ax.grid(True, alpha=0.5)
    ax.text(0.97, 0.95, f"Dmax = {d['dmax']:.0f} Å\nRg = {d['rg']:.1f} Å\nχ² = {d['chisq']:.2f}\n"
                        f"GNOM: {d['score']:.2f} ({d['quality'].lower()})",
            transform=ax.transAxes, ha='right', va='top', linespacing=1.5)


def _draw_beads(ax, xyz, radius, color=None):
    """Beads seen along the third coordinate. With a colour: pale silhouette."""
    xyz = xyz[np.argsort(xyz[:, 2])]               # the closest beads are drawn last
    if color:
        colors = color
    else:
        depth = (xyz[:, 2] - xyz[0, 2]) / max(np.ptp(xyz[:, 2]), 1e-6)
        colors = matplotlib.colormaps['Blues'](0.95 - 0.6 * depth)
    size = np.full(len(xyz), 2 * radius)
    ax.add_collection(EllipseCollection(
        size, size, 0, units='xy', offsets=xyz[:, :2], transOffset=ax.transData, facecolors=colors,
        edgecolors='none' if color else (1, 1, 1, 0.5), linewidths=0.2))


def draw_shape(fig, r):
    """Three views of the model shown, at right angles, all at the same scale."""
    entry = r['shown']
    axes = fig.subplots(1, 3)
    for ax in axes:
        ax.set_aspect('equal')
        ax.set_axis_off()
    if not entry or not entry.model:
        fig.suptitle('Shape')
        return
    # The longest direction of the model is vertical
    center = entry.model.xyz.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((entry.model.xyz - center).T))
    vectors[:, 0] = np.cross(vectors[:, 1], vectors[:, 2])       # never a mirror image
    model = (entry.model.xyz - center) @ vectors                 # thin, middle, long axes
    envelope = (entry.envelope.xyz - center) @ vectors if entry.envelope else None
    everything = model if envelope is None else np.vstack((model, envelope))
    margin = 3 * entry.model.radius
    half = np.abs(everything[:, 2]).max() + margin
    width = np.abs(everything[:, :2]).max() + margin
    # Coordinates used as horizontal, vertical and towards the reader. The sign of the last one
    # keeps each view right-handed.
    views = [("Front", (1, 2, 0), 1), ("Side (90°)", (0, 2, 1), -1), ("Top", (1, 0, 2), -1)]
    for ax, (name, axis, sign) in zip(axes, views):
        def view(points):
            seen = points[:, list(axis)].copy()
            seen[:, 2] *= sign
            return seen
        if envelope is not None:
            _draw_beads(ax, view(envelope), entry.envelope.radius, '#DDE3EA')
        _draw_beads(ax, view(model), entry.model.radius)
        ax.set(xlim=(-width, width), ylim=(-half, half))
        ax.set_title(name, fontsize='medium')
    axes[2].plot([-10, 10], [-0.97 * half] * 2, color='black', lw=2)
    axes[2].text(0, -0.93 * half, '20 Å', ha='center', va='bottom', fontsize='small')
    text = {"refined": "refined by DAMMIN, all the models in grey",
            "average": "most occupied part, all the models in grey"}.get(entry.message, "DAMMIF model")
    fig.suptitle(f'Shape: {entry.name} ({text})')


def draw_similarity(fig, r):
    """Distances between the models if DAMAVER was used, otherwise progress of the calculations."""
    ax = fig.subplots()
    s = r['average'].similarity if r['average'] else None
    if not s:
        ax.set(title='Progress of DAMMIF', xlabel='Step', ylabel='R factor')
        ax.grid(True, alpha=0.5)
        for e in r['models']:
            steps = [x for x in e.steps() if x > 0]
            if steps:
                ax.plot(range(1, len(steps) + 1), steps, lw=1, color=e.color,
                        label=e.name if e.state == RUNNING else None)
                ax.set_yscale('log')
        if ax.get_legend_handles_labels()[1]:
            ax.legend(title='running', fontsize='small')
        return
    order = s.order()
    matrix = s.matrix[np.ix_(order, order)]
    n = len(order)
    image = ax.imshow(np.where(np.eye(n, dtype=bool), np.nan, matrix), cmap='viridis')
    fig.colorbar(image, ax=ax, label=f'{s.method} (low = similar)')
    names = [("★ " if s.names[k] == s.representative else "") + s.names[k] for k in order]
    ax.set_xticks(range(n), [s.names[k] for k in order], rotation=90)
    ax.set_yticks(range(n), names)
    if n <= 12:
        middle = (np.nanmin(matrix[~np.eye(n, dtype=bool)]) + matrix.max()) / 2
        for y in range(n):
            for x in range(n):
                if x != y:
                    ax.text(x, y, f"{matrix[y, x]:.1f}", ha='center', va='center', fontsize='x-small',
                            color='white' if matrix[y, x] < middle else 'black')
    clusters = [s.clusters.get(s.names[k]) for k in order]
    for k in range(1, n):
        if clusters[k] != clusters[k - 1]:
            ax.axhline(k - 0.5, color='white', lw=2)
            ax.axvline(k - 0.5, color='white', lw=2)
    found = len(set(s.clusters.values()))
    ax.set_title(f"Similarity, {r['average'].name}: mean {s.method} {s.mean:.2f}, {found} cluster(s)")


def draw_overview(fig, r):
    top, bottom = fig.subfigures(2, 1)
    parts = top.subfigures(1, 2, width_ratios=[1.3, 1])
    draw_fit(parts[0], r)
    draw_pr(parts[1], r)
    parts = bottom.subfigures(1, 2, width_ratios=[1.3, 1])
    draw_shape(parts[0], r)
    draw_similarity(parts[1], r)


TABS = [
    ("Overview", draw_overview, 8),
    ("Fit", draw_fit, 11),
    ("P(r)", draw_pr, 11),
    ("Shape", draw_shape, 11),
    ("Similarity", draw_similarity, 11),
]


###############################################
# PyMOL and ChimeraX
###############################################

def find_viewers():
    """{name: program}, with the most recent version of each."""
    places = {
        "PyMOL": ("pymol", ["/Applications/PyMOL*.app/Contents/bin/pymol",
                            "~/Applications/PyMOL*.app/Contents/bin/pymol",
                            "~/programs/P[yY]M[oO]L/*/PyMOL.app/Contents/bin/pymol",
                            "C:/Program Files*/PyMOL*/PyMOLWin.exe",
                            "~/AppData/Local/Schrodinger/PyMOL*/PyMOLWin.exe"]),
        "ChimeraX": ("chimerax", ["/Applications/ChimeraX*.app/Contents/bin/ChimeraX",
                                  "C:/Program Files/ChimeraX*/bin/ChimeraX.exe"]),
    }
    viewers = {}
    for name, (command, patterns) in places.items():
        found = [p for pattern in patterns for p in glob.glob(os.path.expanduser(pattern))]
        program = shutil.which(command) or (max(found, key=os.path.getmtime) if found else None)
        if program:
            viewers[name] = program
    return viewers


def _viewer_files(entry):
    """[(name, path, look, radius of the beads)] of the models to open for a row of the table."""
    radius = entry.model.radius
    if not entry.is_average:
        return [(f"model_{entry.name}", entry.file(f"{entry.name}-1.cif"), "beads", radius)]
    files = [("all_models", entry.file("damaver-global-damaver.cif"), "surface", radius),
             ("most_occupied", entry.file("damaver-global-damfilt.cif"), "beads", radius)]
    if entry.message == "refined":
        files[1] = (*files[1][:2], "hidden", radius)
        files.append(("refined", entry.file("man-1.cif"), "beads", radius))
    for n in entry.similarity.names:
        path = entry.file(f"damaver-global-{n}-1r.cif")
        if os.path.exists(path):
            # The radius written in the superimposed file is not the one of the model
            files.append((f"model_{n}", path, "hidden", BeadModel(entry.file(f"{n}-1.cif")).radius))
    return files


def viewer_script(viewer, entry):
    """Commands that open a row of the table in the viewer. Hidden models can be shown there."""
    lines = []
    for k, (name, path, look, radius) in enumerate(_viewer_files(entry), start=1):
        path = path.replace(os.sep, "/")
        if viewer == "PyMOL":
            # The PyMOL commands split their arguments at the commas: python form for the path
            lines += [f"cmd.load({path!r}, {name!r})", f"hide everything, {name}",
                      f"alter {name}, vdw={radius}"]
            lines += [f"show surface, {name}", f"set transparency, 0.6, {name}", f"color grey80, {name}"] \
                if look == "surface" else [f"show spheres, {name}"]
            lines += [f"disable {name}"] if look == "hidden" else []
        else:
            lines += [f'open "{path}" name {name}', f"hide #{k} cartoons", f"size #{k} atomRadius {radius}"]
            lines += [f"hide #{k} atoms", f"surface #{k}", f"color #{k} light gray",
                      f"transparency #{k} 60 target s"] \
                if look == "surface" else [f"show #{k} atoms", f"style #{k} sphere"]
            lines += [f"hide #{k} models"] if look == "hidden" else []
    lines += ["rebuild", "orient"] if viewer == "PyMOL" else ["view"]
    return "\n".join(lines) + "\n"


###############################################
# Main window
###############################################

COLUMNS = ["Model", "State", "χ²", "Dmax (Å)", "Rg (Å)", "Volume (Å³)", "Symmetry", "Distance", "Cluster"]


class DammifApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("JMB-Scripts: Dammif v1.0, ab initio models")
        self.setAcceptDrops(True)
        self.out = self.folder = self.gnom = None
        self.entries = []
        self.thread_run = None              # DammifThread or DamaverThread at work
        self.phase = ""
        self.started = 0.0
        self.last_draw = 0.0
        self.viewers = find_viewers()
        self._build_ui()
        self.timer = QTimer(self)           # follows the calculations
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._on_timer)
        screen = self.screen().availableGeometry()
        self.resize(min(1300, int(screen.width() * 0.95)), min(920, int(screen.height() * 0.92)))
        self._update()

    # --- Interface ---

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)

        self.plots = PlotTabs(lambda event: self.coord_label.setText(cursor_text(event)), TABS)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.horizontalHeaderItem(7).setToolTip("Mean distance to the other models (DAMAVER)")
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSortIndicator(-1, Qt.AscendingOrder)
        self.table.itemChanged.connect(self._on_check)
        self.table.itemSelectionChanged.connect(self._draw)

        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(self.plots)
        splitter.addWidget(self.table)
        splitter.setSizes([660, 220])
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

        def menu(label, items):
            combo = QComboBox()
            combo.addItems(items)
            add_row(QLabel(label), combo)
            return combo

        def number(label, value, highest):
            spin = QSpinBox()
            spin.setRange(1, highest)
            spin.setValue(value)
            add_row(QLabel(label), spin)
            return spin

        self.open_button = button("Choose P(r) File", self._browse)
        box.addWidget(self.open_button)
        self.file_label = hint()

        box.addSpacing(8)
        box.addWidget(QLabel("<b>1. Models (DAMMIF)</b>"))
        cores = os.cpu_count() or 2
        self.number_spin = number("Models to add:", 10, 100)
        self.mode_combo = menu("Mode:", ["Slow", "Fast"])
        self.mode_combo.setToolTip("Slow: small beads, for the final result. Fast: a quick first look.")
        self.symmetry_combo = menu("Symmetry:", SYMMETRIES)
        self.anisometry_combo = menu("Anisometry:", list(ANISOMETRIES))
        self.parallel_spin = number("At the same time:", max(1, cores // 2), cores)
        self.start_button = button("Start DAMMIF", self._start_dammif)
        box.addWidget(self.start_button)

        box.addSpacing(8)
        box.addWidget(QLabel("<b>2. Average (checked models)</b>"))
        self.method_combo = menu("Compare with:", METHODS)
        self.refine_checkbox = QCheckBox("Then refine with DAMMIN")
        self.refine_checkbox.setChecked(True)
        box.addWidget(self.refine_checkbox)
        self.average_button = button("Average (DAMAVER)", self._start_damaver)
        box.addWidget(self.average_button)

        box.addSpacing(8)
        self.status_label = hint()
        self.stop_button = button("Stop", self._stop, "danger")
        box.addWidget(self.stop_button)

        box.addSpacing(8)
        box.addWidget(QLabel("<b>3. Output (selected row)</b>"))
        self.viewer_buttons = {v: button(f"Open in {v}", lambda v=v: self._open_viewer(v)) for v in self.viewers}
        for b in self.viewer_buttons.values():
            box.addWidget(b)
        if not self.viewers:
            hint().setText("PyMOL and ChimeraX were not found")
        self.report_button = button("Save Report", self._save_report)
        box.addWidget(self.report_button)
        self.saved_label = hint()

        box.addStretch()
        add_row(button("Reset", self._reset, "secondary"), button("Quit", self.close, "danger"))
        self.coord_label = set_role(QLabel(), "hint")
        self.coord_label.setAlignment(Qt.AlignCenter)
        box.addWidget(self.coord_label)
        return panel

    # --- P(r) file ---

    def dragEnterEvent(self, event):
        if self._dropped(event) and not self._busy():
            event.acceptProposedAction()

    def dropEvent(self, event):
        event.acceptProposedAction()
        self.open_out(self._dropped(event))

    @staticmethod
    def _dropped(event):
        paths = [u.toLocalFile() for u in event.mimeData().urls()]
        return next((p for p in paths if p.lower().endswith(".out")), None)

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select P(r) File", "", "GNOM Files (*.out);;All Files (*.*)")
        if path:
            self.open_out(path)

    def open_out(self, path):
        path = os.path.abspath(path)
        try:
            with open(path, encoding='utf-8', errors='replace') as f:
                gnom = read_gnom(f.read())
            folder = work_folder(path)
        except (OSError, AtsasError) as e:
            QMessageBox.warning(self, "P(r) file", f"{os.path.basename(path)}: {e}.\n\n"
                                "A GNOM .out file is needed. In Sexier, choose GNOM for the P(r), then save.")
            return
        self.out, self.gnom, self.folder = path, gnom, folder
        self.entries = list_entries(folder)
        self._color_models()
        self.phase = ""
        self.saved_label.setText("")
        self._update()

    def _models(self):
        return [e for e in self.entries if not e.is_average]

    def _averages(self):
        return [e for e in self.entries if e.is_average and e.state == DONE]

    def _checked(self):
        return [e for e in self._models() if e.checked and e.state == DONE]

    def _color_models(self):
        models = self._models()
        for e, color in zip(models, curve_colors(len(models))):
            e.color = color

    # --- Calculations ---

    def _busy(self):
        return self.thread_run is not None

    def _atsas_ready(self):
        try:
            find_atsas()
            return True
        except AtsasError as e:
            QMessageBox.critical(self, "ATSAS", str(e))
            return False

    def _start(self, thread, finished):
        self.thread_run = thread
        thread.finished.connect(finished)
        self.started = time.monotonic()
        self.saved_label.setText("")
        thread.start()
        self.timer.start()
        self._update()

    def _start_dammif(self):
        if not self._atsas_ready():
            return
        out_name = os.path.basename(self.out)
        try:
            os.makedirs(self.folder, exist_ok=True)
            if not os.path.exists(os.path.join(self.folder, out_name)):
                shutil.copyfile(self.out, os.path.join(self.folder, out_name))
        except OSError as e:
            QMessageBox.critical(self, "Dammif", str(e))
            return
        first = max([int(n) for n in _run_folders(self.folder)], default=0) + 1
        names = [f"{k:02d}" for k in range(first, first + self.number_spin.value())]
        options = [f"--mode={self.mode_combo.currentText().upper()}",
                   f"--symmetry={self.symmetry_combo.currentText()}"]
        anisometry = ANISOMETRIES[self.anisometry_combo.currentText()]
        if anisometry:
            options.append(f"--anisometry={anisometry}")
        # The folder of a failed model was deleted: its number is used again
        self.entries = [e for e in self.entries if e.state != FAILED]
        self.entries += [Entry(self.folder, n, WAITING) for n in names]
        self._color_models()
        thread = DammifThread(self.folder, out_name, names, options, self.parallel_spin.value())
        thread.changed.connect(self._on_model_changed)
        self._start(thread, self._on_finished)

    def _on_model_changed(self, name, state, message):
        entry = next((e for e in self._models() if e.name == name), None)
        if entry is None:
            return
        entry.state, entry.message = state, message
        if state == DONE:
            try:
                entry.load()
            except (OSError, ValueError) as e:
                entry.state, entry.message = FAILED, str(e)
        self._update()

    def _start_damaver(self):
        models = self._checked()
        symmetries = {e.symmetry for e in models}
        if len(symmetries) > 1:
            QMessageBox.warning(self, "Average", "The checked models have different symmetries "
                                f"({', '.join(sorted(symmetries))}). Check models of one symmetry only.")
            return
        if not self._atsas_ready():
            return
        names = [e.name for e in models]
        base = f"Damaver-{int(names[0])}-{int(names[-1])}"
        name = next(n for n in (base if k == 1 else f"{base}-v{k}" for k in count(1))
                    if not os.path.exists(os.path.join(self.folder, n)))
        thread = DamaverThread(self.folder, os.path.basename(self.out), name, names,
                               self.method_combo.currentText(),
                               symmetries.pop() if self.refine_checkbox.isChecked() else None)
        thread.phase.connect(self._on_phase)
        self._start(thread, self._on_damaver_finished)

    def _on_phase(self, text):
        self.phase = text
        self._show_status()

    def _on_damaver_finished(self):
        thread = self.thread_run
        if thread is None:
            return
        entry = Entry(self.folder, thread.name, UNFINISHED)
        if os.path.isdir(entry.path):
            try:
                entry.load()
                self.entries.insert(len(self.entries) - len(self._models()), entry)    # averages first
            except (OSError, ValueError) as e:
                thread.error = thread.error or str(e)
        self._on_finished()
        if entry.state == DONE:
            self._select(entry)
        if thread.error:
            QMessageBox.warning(self, "Average", thread.error)

    def _on_finished(self):
        if not self._busy():                  # already handled by _confirm_stop
            return
        stopped = self.thread_run.abort.is_set()
        # Models stopped before the end were deleted, those still waiting never existed
        self.entries = [e for e in self.entries if e.state not in (WAITING, RUNNING)]
        self.phase = "Stopped" if stopped else f"Finished in {self._elapsed()}"
        self.thread_run = None
        self.timer.stop()
        self._update()

    def _stop(self):
        if self._busy():
            self.thread_run.abort.set()
            self.phase = "Stopping..."
            self._show_status()

    def _elapsed(self):
        seconds = int(time.monotonic() - self.started)
        return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min" if seconds >= 3600 else \
            f"{seconds // 60} min {seconds % 60:02d} s"

    def _on_timer(self):
        self._show_status()
        self._show_progress()
        average = self._shown_average()
        if isinstance(self.thread_run, DammifThread) and not average and time.monotonic() - self.last_draw > 5:
            self._draw()                  # curves of the progress

    def _show_status(self):
        text = self.phase
        if isinstance(self.thread_run, DammifThread) and not self.thread_run.abort.is_set():
            names = set(self.thread_run.names)
            states = [e.state for e in self._models() if e.name in names]
            text = (f"{sum(s in (DONE, FAILED) for s in states)} of {len(states)} finished, "
                    f"{states.count(RUNNING)} running")
        if self._busy():
            text += f"\n{self._elapsed()}"
        self.status_label.setText(text)

    # --- Display ---

    def _selected(self):
        items = self.table.selectedItems()
        return self.table.item(items[0].row(), 0).data(Qt.UserRole) if items else None

    def _select(self, entry):
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).data(Qt.UserRole) is entry:
                self.table.selectRow(row)
                self.table.scrollToItem(self.table.item(row, 0))

    def _shown(self):
        """Selected row, otherwise the last average, otherwise the last finished model."""
        selected = self._selected()
        if selected and selected.state == DONE:
            return selected
        finished = [e for e in self._models() if e.state == DONE]
        return next(iter(self._averages()[-1:] + finished[-1:]), None)

    def _shown_average(self):
        """Average whose similarity is shown: the selected one, or the last one."""
        shown = self._shown()
        if shown and shown.is_average:
            return shown
        return self._averages()[-1] if self._averages() else None

    def _update(self):
        lines = ["Drag and drop a GNOM .out file here"]
        if self.out:
            d = self.gnom['details']
            lines = [breakable(os.path.basename(self.out)), f"Dmax {d['dmax']:.0f} Å, Rg {d['rg']:.1f} Å",
                     f"Folder: {breakable(os.path.basename(self.folder))}"]
        self.file_label.setText("\n".join(lines))
        self._show_status()
        self._fill_table()
        self._draw()

    def _state_text(self, e):
        if e.state == RUNNING:
            return f"step {len(e.steps())}"
        if e.state == DONE:
            return e.message if e.is_average else e.mode
        return e.state

    def _show_progress(self):
        for row in range(self.table.rowCount()):
            e = self.table.item(row, 0).data(Qt.UserRole)
            if e.state == RUNNING:
                self.table.item(row, 1).setText(self._state_text(e))

    def _fill_table(self):
        selected, average = self._selected(), self._shown_average()
        s = average.similarity if average else None
        self.table.horizontalHeaderItem(7).setText(f"Mean {s.method}" if s else "Distance")
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        self.table.clearContents()
        self.table.setRowCount(len(self.entries))
        for row, e in enumerate(self.entries):
            star = s and not e.is_average and e.name == s.representative
            item = QTableWidgetItem(("★ " if star else "") + e.name)
            item.setData(Qt.UserRole, e)
            item.setToolTip(e.path)
            if not e.is_average:
                item.setIcon(color_icon(e.color))
                if e.state == DONE:
                    item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Checked if e.checked else Qt.Unchecked)
            self.table.setItem(row, 0, item)

            chi2 = (e.fit.chi2 if e.fit.chi2 is not None else e.fit.file_chi2) if e.fit else None
            size, rg, volume = (e.model.value(n) if e.model else None for n in
                                ('Maximum distance', 'Radius of gyration', 'Total excluded DAM volume'))
            mean = s.mean if s and e is average else s.model_means.get(e.name) if s else None
            cluster = s.clusters.get(e.name) if s else None
            state = NumberItem(self._state_text(e), row)
            if e.state in (FAILED, UNFINISHED):
                state.setForeground(Qt.red)
                state.setToolTip(e.message)
            cells = [state]
            for value, form in ((chi2, ".3f"), (size, ".0f"), (rg, ".1f"), (volume, ",.0f")):
                cells.append(NumberItem("-" if value is None else f"{value:{form}}",
                                        np.inf if value is None else value))
            cells.append(NumberItem(e.symmetry or "-", row))
            cells.append(NumberItem("-" if mean is None else f"{mean:.2f}", np.inf if mean is None else mean))
            cells.append(NumberItem("-" if cluster is None else str(cluster), np.inf if cluster is None else cluster))
            for column, cell in enumerate(cells, start=1):
                self.table.setItem(row, column, cell)
        self.table.setSortingEnabled(True)
        self.table.clearSelection()
        if selected in self.entries:
            self._select(selected)
        self.table.blockSignals(False)
        self._enable_buttons()

    def _on_check(self, item):
        if item.column() == 0:
            item.data(Qt.UserRole).checked = item.checkState() == Qt.Checked
            self._enable_buttons()

    def _enable_buttons(self):
        busy = self._busy()
        self.open_button.setEnabled(not busy)
        self.start_button.setEnabled(bool(self.out) and not busy)
        self.average_button.setEnabled(len(self._checked()) >= 2 and not busy)
        self.average_button.setText(f"Average {len(self._checked())} models (DAMAVER)"
                                    if len(self._checked()) >= 2 else "Average (DAMAVER)")
        self.stop_button.setVisible(busy)
        shown = self._shown()
        for b in self.viewer_buttons.values():
            b.setEnabled(shown is not None)
        self.report_button.setEnabled(shown is not None)

    def _result(self):
        if not self.out:
            return None
        return dict(gnom=self.gnom, models=self._models(), shown=self._shown(), average=self._shown_average())

    def _draw(self):
        self.last_draw = time.monotonic()
        self.plots.show_result(self._result())

    # --- Output ---

    def _open_viewer(self, viewer):
        extension = "pml" if viewer == "PyMOL" else "cxc"
        path = os.path.join(self.folder, f"view.{extension}")
        try:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(viewer_script(viewer, self._shown()))
            subprocess.Popen([self.viewers[viewer], path], cwd=self.folder, env=external_env(),
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, viewer, str(e))

    def _save_report(self):
        """Table (text) and overview (PNG and SVG) in the folder of the models."""
        base = os.path.join(self.folder, "Dammif-report")
        d = self.gnom['details']
        lines = [f"P(r) file: {os.path.basename(self.out)}   Dmax {d['dmax']:.1f} A   Rg {d['rg']:.2f} A", "",
                 "\t".join(self.table.horizontalHeaderItem(c).text() for c in range(len(COLUMNS)))]
        for row in range(self.table.rowCount()):
            lines.append("\t".join(self.table.item(row, c).text() for c in range(len(COLUMNS))))
        fig = Figure(figsize=(12, 8.5), layout='constrained')
        try:
            with open(base + ".txt", 'w', encoding='utf-8') as f:
                f.write("\n".join(lines) + "\n")
            with matplotlib.rc_context({'font.size': 9}):
                draw_overview(fig, self._result())
                fig.savefig(base + ".png", dpi=200)
                fig.savefig(base + ".svg")
        except OSError as e:
            QMessageBox.critical(self, "Save Error", str(e))
            return
        self.saved_label.setText("Saved: Dammif-report (.txt, .png, .svg)")

    def _confirm_stop(self):
        """True if nothing is running, or if the user accepts to stop it."""
        if not self._busy():
            return True
        answer = QMessageBox.question(self, "Dammif", "A calculation is running. Stop it?\n"
                                      "The finished models are kept.")
        if answer != QMessageBox.Yes:
            return False
        if self._busy():
            self.thread_run.abort.set()
            self.thread_run.wait()
            # The end of the calculation is handled now, not when Qt delivers the signal
            self.thread_run.finished.disconnect()
            self._on_finished()
        return True

    def _reset(self):
        if self._confirm_stop():
            self.out = self.folder = self.gnom = None
            self.entries, self.phase = [], ""
            self.saved_label.setText("")
            self._update()

    def closeEvent(self, event):
        if self._confirm_stop():
            event.accept()
        else:
            event.ignore()


if __name__ == "__main__":
    run_standalone(DammifApp)
