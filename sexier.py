"""
Sexier v8.2: complete analysis of one SAXS profile (part of the SAXSier suite).

WORKFLOW
1. "Browse File": the Guinier region is found automatically and everything is plotted.
2. Change qmin/qmax if needed, then "Re-Process Data".
3. Choose the upper limit of the Vc integral in "MW up to q". With the MW of the sequence,
   the oligomeric state is estimated.
4. P(r): choose the method, then "Run". The q range used by default is written in grey in the
   boxes: it starts at the Guinier qmin (type 0 to use all points).
   - BIFT finds Dmax by itself if the box is empty; a typed Dmax is imposed. The evidence curve
     shows how well the data define Dmax: all the values of the coloured zone are plausible.
     Click on this curve to impose a Dmax.
   - GNOM (needs ATSAS) also uses the Dmax you type. If the box is empty, DATGNOM finds a
     value and writes it in the box. The data stop at 8/Rg, as DATGNOM does.
   The results of both methods are kept: use the menu to go from one to the other.
5. After GNOM, "Open in Dammif" opens its .out file in Dammif, to calculate ab initio models.

CONVENTIONS
- q is in A^-1. A file in nm^-1 is converted: see "q unit in file".
- qmin/qmax are indices in the data, both included.

METHODS
- Guinier: ln I(q) = ln I(0) - (Rg^2 / 3) q^2 ; residuals are divided by sigma(I) / I
- MW (proteins): Vc = I(0) / integral(q.I(q) dq) ; MW = Vc^2 / Rg / 0.1231
- Porod: Vp = 2 pi^2 I(0) / integral(q^2.I(q) dq) up to 8/Rg, corrected as in SAXSMoW ; MW = V / 1.2
- P(r), BIFT: Bayesian indirect Fourier transform, see bift.py. The error on Dmax
  comes from the evidence curve (an imposed Dmax has none)
- P(r), GNOM: programs of ATSAS, see saxs_atsas.py. Total estimate: 1 is the best score

OUTPUT, saved automatically in SAXSier/<subtraction>/3-Sexier/<file>/ (see saxs_common,
"Output folders"; a file that does not come from SAXSier/ gets SAXSier/<file>/3-Sexier/<file>/)
- <file>_GNOM.out after GNOM: input file of Dammif
- report/: parameters.txt, and the names below, all starting with <file>:
  _Guinier_Graphs.png/.svg, _01_Rg, _02_Norm-Kratky, _03_VC, _04_VC_integral, _05_Summary
  after BIFT: _BIFT_Graphs.png/.svg, _pr, _06_BIFT_fit, _07_BIFT_Dmax (evidence curve)
  after GNOM: _GNOM_Graphs.png/.svg, _GNOM_pr, _06_GNOM_fit
"""
import os
import threading

from saxs_common import (
    BLUE, DARK_RED, UNITS, set_role, run_standalone, read_dat, convert_unit,
    guinier_fit, find_guinier_region, mw_from_vc, porod, vc_integral,
    SEXIER, step_folder, report_folder, write_parameters, open_window,
)
from saxs_plots import PlotTabs, MwLimitRow, new_canvas, cursor_text, log_limits
from saxs_atsas import AtsasError, find_atsas, run_gnom
import bift
from bift import doBift, dmax_profile

import numpy as np
import matplotlib

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)


class PrThread(QThread):
    """Calculates P(r) in the background."""
    finished_ok = Signal(dict)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, q, i, err):
        super().__init__()
        self.data = (q, i, err)
        self.abort = threading.Event()

    def run(self):
        try:
            result = self.calculate()
        except Exception as e:
            if not self.abort.is_set():
                self.failed.emit(str(e))
            return
        if not self.abort.is_set():
            self.finished_ok.emit(result)


class BiftThread(PrThread):
    """
    dmax: imposed value, or None to find the best one in dmax_range.
    profile: evidence curve already calculated with the same data, or None.
    """
    NPTS = 51

    def __init__(self, q, i, err, dmax_range, dmax=None, profile=None):
        super().__init__(q, i, err)
        self.dmax_range = dmax_range
        self.dmax = dmax
        self.profile = profile

    def put(self, message):
        """Receives the progress messages of doBift."""
        update = message['update']
        if 'spoint' in update:
            self.progress.emit(f"BIFT: {100 * update['spoint'] // update['tpoint']} %")
        else:
            self.progress.emit(update['status'])

    def calculate(self):
        if not bift.is_prepared():
            self.progress.emit("BIFT: first run, preparing...")
            bift.prepare()
        # The evidence curve is needed even if Dmax is imposed, to compare it with the best one
        if self.dmax is None or self.profile is None:
            result = self.bift()
            self.progress.emit("BIFT: evidence curve")
            self.profile = dmax_profile(result, self.NPTS, self.abort)
            result['details']['dmaxer'] = self.profile['sd']
        if self.dmax is not None:
            result = self.bift(self.dmax)
            result['details']['dmaxer'] = 0.0
        result['profile'] = self.profile
        result['imposed'] = self.dmax is not None
        return result

    def bift(self, fixed_dmax=None):
        result = doBift(
            *self.data, filename="temp", npts=self.NPTS, fixed_dmax=fixed_dmax,
            # Same alpha range as RAW: below it, the calculation does not converge
            alpha_min=150, alpha_max=1e10, alpha_n=16,
            dmax_min=self.dmax_range[0], dmax_max=self.dmax_range[1], dmax_n=20,
            mc_runs=100, queue=self, abort_check=self.abort)
        if not result:
            raise RuntimeError("BIFT did not converge. Try another q range.")
        return result


class GnomThread(PrThread):
    def __init__(self, q, i, err, dmax, rg, name):
        super().__init__(q, i, err)
        self.options = dict(dmax=dmax, rg=rg, name=name)

    def calculate(self):
        return run_gnom(*self.data, **self.options, abort=self.abort)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("JMB-Scripts: Sexier v8.1, SAXS profile analysis")

        self.pr_worker = None
        self._clear_data()
        self._build_ui()

        # Files are saved once the user stops changing the parameters
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(800)
        self.save_timer.timeout.connect(self._save_guinier)

        screen = self.screen().availableGeometry()
        self.resize(min(1700, int(screen.width() * 0.97)), min(880, int(screen.height() * 0.92)))
        self._reset()

    def _clear_data(self):
        self.raw = None               # data as read
        self.data = None              # data with q in A^-1
        self.output_dir = None
        self.prefix = None            # name of the file, without extension
        self.auto_score = None        # score of the automatic Guinier region
        self.result = None            # see saxs_plots
        self.pr_results = {}          # method -> result of doBift or run_gnom
        self.dmax_texts = {}          # method -> content of the Dmax box
        self.evidence_ax = None

    # --- Interface ---

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        self.tabs = PlotTabs(self._show_cursor)
        self.pr_canvas = new_canvas(self._show_cursor)
        self.pr_canvas.mpl_connect('button_press_event', self._on_pr_click)
        layout.addWidget(self.tabs, stretch=3)
        layout.addWidget(self._build_controls())
        layout.addWidget(self.pr_canvas, stretch=2)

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

        def entries(slot, *labels):
            """Adds a row of 'label [entry]' pairs; the Enter key calls slot."""
            row, result = QHBoxLayout(), []
            for text in labels:
                entry = QLineEdit()
                entry.returnPressed.connect(lambda: slot())
                row.addWidget(QLabel(text))
                row.addWidget(entry)
                result.append(entry)
            box.addLayout(row)
            return result

        def label():
            w = QLabel()
            box.addWidget(w)
            return w

        def section(text):
            box.addSpacing(8)
            box.addWidget(QLabel(f"<b>{text}</b>"))

        self.browse_button = button("Browse File", self._browse_file)
        box.addWidget(self.browse_button)
        self.file_label = set_role(label(), "hint")
        self.file_label.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(QLabel("q unit in file:"))
        self.unit_combo = QComboBox()
        self.unit_combo.addItems(UNITS)
        self.unit_combo.activated.connect(self._on_unit_changed)
        row.addWidget(self.unit_combo, stretch=1)
        box.addLayout(row)
        self.unit_label = set_role(label(), "hint")

        section("Guinier range (index)")
        self.qmin_entry, self.qmax_entry = entries(self._process_data, "qmin", "qmax")
        row = QHBoxLayout()
        self.process_button = button("Re-Process Data", self._process_data)
        self.auto_button = button("Auto", self._auto_guinier, "secondary")
        row.addWidget(self.process_button, stretch=1)
        row.addWidget(self.auto_button)
        box.addLayout(row)
        self.guinier_label = label()

        section("Molecular weight (Vc)")
        self.limit = MwLimitRow()
        self.limit.changed.connect(self._update_mw)
        box.addWidget(self.limit)
        self.sequence_entry, = entries(self._update_mw, "MW from sequence (kDa)")
        self.sequence_entry.editingFinished.connect(self._update_mw)
        self.mw_label = label()

        section("P(r) analysis")
        row = QHBoxLayout()
        row.addWidget(QLabel("Method:"))
        self.method_combo = QComboBox()
        self.method_combo.addItems(["BIFT", "GNOM"])
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        row.addWidget(self.method_combo, stretch=1)
        box.addLayout(row)
        try:
            find_atsas()
        except AtsasError as e:
            self.method_combo.model().item(1).setEnabled(False)
            reason = set_role(label(), "hint")
            reason.setWordWrap(True)
            reason.setText(f"GNOM is not available: {e}")
        self.dmax_entry, = entries(self._run_pr, "Dmax (Å)")
        self.dmax_entry.setPlaceholderText("automatic")
        self.pr_qmin_entry, self.pr_qmax_entry = entries(self._run_pr, "q from", "to")
        self.pr_button = button("Run BIFT", self._run_pr)
        box.addWidget(self.pr_button)
        self.pr_label = label()
        self.dammif_button = set_role(button("Open in Dammif", self._open_in_dammif), "secondary")
        self.dammif_button.setToolTip("Opens the GNOM .out file in Dammif (after GNOM)")
        box.addWidget(self.dammif_button)

        box.addStretch()
        self.log_q_checkbox = QCheckBox("Form Factor: log(I) vs log(q)")
        self.log_q_checkbox.toggled.connect(self._on_log_q)
        box.addWidget(self.log_q_checkbox)
        row = QHBoxLayout()
        row.addWidget(button("Reset", self._reset, "secondary"))
        row.addWidget(button("Quit", self.close, "danger"))
        box.addLayout(row)
        self.coord_label = set_role(label(), "hint")
        self.coord_label.setAlignment(Qt.AlignCenter)
        return panel

    def _show_cursor(self, event):
        self.coord_label.setText(cursor_text(event))

    # --- Loading ---

    def _browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Data File", "", "Data Files (*.dat);;All Files (*.*)")
        if path:
            self.load_file(path)

    def load_file(self, path):
        self._reset()
        try:
            raw = read_dat(path)
            prefix = os.path.splitext(os.path.basename(path))[0]
            output_dir = step_folder(path, SEXIER, prefix, series=prefix)
            report_folder(output_dir)
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Error", str(e))
            return
        self.raw, self.prefix, self.output_dir = raw, prefix, output_dir
        self.input_path = os.path.abspath(path)
        self.file_label.setText(prefix.replace('_', '_​'))   # lets long names wrap
        self._enable_buttons(True)
        self._convert_and_analyse()

    def _on_unit_changed(self):
        if self.raw is not None:
            self._cancel_pr()
            self.pr_results = {}
            self.dmax_texts = {}
            self.dmax_entry.clear()
            self._show_pr()
            self._convert_and_analyse()

    def _convert_and_analyse(self):
        self.data, converted = convert_unit(self.raw, self.unit_combo.currentText())
        origin = "from nm⁻¹" if converted else "not converted"
        self.unit_label.setText(f"qmax = {self.data[-1, 0]:.3f} Å⁻¹ ({origin})")
        self._auto_guinier()

    # --- Guinier and MW ---

    def _auto_guinier(self):
        region = find_guinier_region(self.data[:, 0], self.data[:, 1])
        if region is None:
            self._show_result(None)
            QMessageBox.warning(
                self, "Estimation Failed",
                "No satisfactory Guinier region was found.\n"
                "Check the q unit, or type qmin and qmax then click Re-Process Data.")
            return
        imin, imax, self.auto_score = region
        self.qmin_entry.setText(str(imin))
        self.qmax_entry.setText(str(imax))
        self._process_data()

    def _process_data(self):
        """Guinier fit on the typed range, then everything that depends on it."""
        if self.data is None:
            return
        try:
            imin, imax = int(self.qmin_entry.text()), int(self.qmax_entry.text())
        except ValueError:
            QMessageBox.warning(self, "Guinier range", "qmin and qmax must be integers.")
            return
        q, i, err = self.data.T
        try:
            fit = guinier_fit(q, i, err, imin, imax)
        except ValueError as e:
            QMessageBox.warning(self, "Guinier", str(e))
            return
        self._show_result(dict(q=q, i=i, err=err, fit=fit))

    def _update_mw(self):
        """The MW limit or the sequence MW changed: the Guinier fit stays the same."""
        if self.result:
            self._show_result(self.result)

    def _on_log_q(self):
        if self.result:
            self._show_result(self.result)

    def _show_result(self, result):
        """Completes the analysis with the MW, then updates the window and the files."""
        if result:
            q, i, fit = result['q'], result['i'], result['fit']
            limit = self.limit.update_value(q, i, fit)
            apparent, corrected, mw_porod = porod(q, i, fit.i0, fit.rg)
            mw = mw_from_vc(q, i, fit.i0, fit.rg, limit)
            result = dict(result, q_limit=limit, mw=mw, porod_volumes=(apparent, corrected), mw_porod=mw_porod,
                          log_q=self.log_q_checkbox.isChecked(),
                          mw_text=f"MW (q<{limit:.2f}): {mw / 1000:,.1f} kDa\n"
                                  f"MW (Porod): {mw_porod / 1000:,.1f} kDa")
        self.result = result
        self.tabs.show_result(result)
        self._show_default_q()
        self._show_labels()
        if result:
            self.save_timer.start()
        else:
            self.save_timer.stop()

    def _show_labels(self):
        r = self.result
        if not r:
            self.guinier_label.setText("Rg:\nI(0):\nq·Rg:")
            self.mw_label.setText("MW (Vc):\nOligomer state:")
        else:
            fit = r['fit']
            self.guinier_label.setText(
                f"Rg: {fit.rg:.2f} ± {fit.rg_err:.2f} Å\n"
                f"I(0): {fit.i0:.3e} ± {fit.i0_err:.1e}\n"
                f"q·Rg: {fit.qmin_rg:.2f} – {fit.qmax_rg:.2f}   (R² {fit.r2:.4f})")
            state, color = self._oligomer_state()
            self.mw_label.setText(f"MW (Vc): {r['mw'] / 1000:.1f} kDa<br>"
                                  f"Oligomer state: <font color='{color}'>{state}</font>")
        pr = self.pr_results.get(self._method())
        if not pr:
            self.pr_label.setText("Rg:\nDmax:\nχ²:")
        else:
            d = pr['details']
            agrees = r and abs(d['rg'] - r['fit'].rg) < 0.05 * r['fit'].rg
            color = 'green' if agrees else '#1f2933'
            # The Monte Carlo error is zero when a single draw dominates: it is then meaningless
            rg_err = f" ± {d['rger']:.2f}" if d['rger'] >= 0.005 else ""
            dmax_err = f" ± {d['dmaxer']:.1f}" if d['dmaxer'] >= 0.05 else ""
            self.pr_label.setText(
                f"Rg: <font color='{color}'>{d['rg']:.2f}{rg_err} Å</font><br>"
                f"Dmax: {d['dmax']:.1f}{dmax_err} Å{' (imposed)' if pr.get('imposed') else ''}<br>"
                + self._plausible_text(pr) +
                f"χ²: {d['chisq']:.2f}"
                + (f"<br>Score: {d['score']:.2f} ({d['quality']})" if 'score' in d else "")
                + f"<br>q used: {d['qmin']:.4f} – {d['qmax']:.3f} Å⁻¹"
                + ("<br><font color='#6b7280'>Click on the evidence curve to impose Dmax</font>"
                   if 'profile' in pr else ""))

    @staticmethod
    def _plausible_text(pr):
        """Plausible Dmax values from the evidence curve (BIFT only)."""
        if 'profile' not in pr:
            return ""
        p = pr['profile']
        inside = p['low'] <= pr['details']['dmax'] <= p['high']
        color = '#1f2933' if inside else 'darkorange'
        return f"<font color='{color}'>Plausible Dmax: {p['low']:.0f} – {p['high']:.0f} Å</font><br>"

    def _oligomer_state(self):
        """(text, colour) from the Vc MW and the MW of the sequence."""
        text = self.sequence_entry.text().replace(',', '.').strip()
        if not text:
            return "", 'black'
        try:
            monomer = float(text) * 1000
        except ValueError:
            monomer = 0
        if monomer <= 0:
            return "invalid sequence MW", 'darkorange'
        ratio = self.result['mw'] / monomer
        n = round(ratio)
        if n < 1 or abs(ratio - n) >= 0.2:
            return f"unclear (ratio {ratio:.2f})", 'red'
        return ("Monomer" if n == 1 else f"Oligomer n≈{n}") + f" (ratio {ratio:.2f})", 'green'

    # --- P(r) ---

    def _method(self):
        return self.method_combo.currentText()

    def _default_q(self):
        """q range used when the boxes are empty. GNOM stops at 8/Rg, as DATGNOM does."""
        q = self.data[:, 0]
        fit = self.result['fit'] if self.result else None
        qmin = q[fit.imin] if fit else q[0]
        qmax = min(8 / fit.rg, q[-1]) if fit and self._method() == "GNOM" else q[-1]
        return qmin, qmax

    def _show_default_q(self):
        qmin, qmax = self._default_q() if self.data is not None else (None, None)
        self.pr_qmin_entry.setPlaceholderText(f"{qmin:.4f}" if qmin is not None else "")
        self.pr_qmax_entry.setPlaceholderText(f"{qmax:.4f}" if qmax is not None else "")

    def _on_pr_click(self, event):
        """A click on the evidence curve imposes this Dmax."""
        if self.evidence_ax and event.inaxes is self.evidence_ax and event.button == 1:
            if not (self.pr_worker and self.pr_worker.isRunning()):
                self.dmax_entry.setText(f"{event.xdata:.0f}")
                self._run_pr()

    def _on_method_changed(self):
        # Each method keeps its own Dmax
        gnom = self._method() == "GNOM"
        self.dmax_texts["BIFT" if gnom else "GNOM"] = self.dmax_entry.text()
        self.dmax_entry.setText(self.dmax_texts.get(self._method(), ""))
        self.dmax_entry.setPlaceholderText("automatic (DATGNOM)" if gnom else "automatic")
        self._show_default_q()
        self._pr_button_ready()
        self._show_pr()

    def _run_pr(self):
        if self.data is None or (self.pr_worker and self.pr_worker.isRunning()):
            return
        method, gnom = self._method(), self._method() == "GNOM"

        def number(entry):
            text = entry.text().replace(',', '.').strip()
            return float(text) if text else None

        try:
            dmax, qmin, qmax = map(number, (self.dmax_entry, self.pr_qmin_entry, self.pr_qmax_entry))
        except ValueError:
            QMessageBox.warning(self, method, "Dmax and the q range must be numbers.")
            return
        fit = self.result['fit'] if self.result else None
        if dmax is not None and not dmax > 0:
            QMessageBox.warning(self, method, "Dmax must be positive.")
            return
        if gnom and dmax is None and not fit:
            QMessageBox.warning(self, method, "Type Dmax: without a Guinier fit, it cannot be found automatically.")
            return
        q, i, err = self.data.T
        default_qmin, default_qmax = self._default_q()
        qmin = default_qmin if qmin is None else qmin
        qmax = default_qmax if qmax is None else qmax
        # Points without a positive error have no weight in the fit
        mask = (err > 0) & (q >= qmin) & (q <= qmax)
        if np.count_nonzero(mask) < 20:
            QMessageBox.warning(self, method, "At least 20 points with a positive error are needed in the q range.")
            return

        data = q[mask], i[mask], err[mask]
        if gnom:
            self.pr_worker = GnomThread(*data, dmax, fit.rg if fit else None, self.prefix)
        else:
            previous = self.pr_results.get("BIFT")
            same_data = previous and np.array_equal(previous['q'], data[0])
            self.pr_worker = BiftThread(*data, (2 * fit.rg, 6 * fit.rg) if fit else (30.0, 400.0),
                                        dmax, previous['profile'] if same_data else None)
        self.pr_button.setEnabled(False)
        self.method_combo.setEnabled(False)
        self.pr_button.setText("GNOM is running..." if gnom else "BIFT: 0 %")
        self.pr_worker.progress.connect(self._on_pr_progress)
        self.pr_worker.finished_ok.connect(self._on_pr_finished)
        self.pr_worker.failed.connect(self._on_pr_failed)
        self.pr_worker.start()

    def _is_current(self):
        """False for a late signal of a cancelled calculation."""
        return self.sender() is self.pr_worker and not self.pr_worker.abort.is_set()

    def _on_pr_progress(self, text):
        if self._is_current():
            self.pr_button.setText(text)

    def _on_pr_finished(self, result):
        if self._is_current():
            self._pr_button_ready()
            self.pr_results[self._method()] = result
            if self._method() == "GNOM" and not self.dmax_entry.text().strip():
                self.dmax_entry.setText(f"{result['details']['dmax']:.1f}")
            self._show_pr()
            self._save_pr()
            self._enable_dammif()

    def _on_pr_failed(self, message):
        if self._is_current():
            self._pr_button_ready()
            QMessageBox.critical(self, self._method(), message)

    def _pr_button_ready(self):
        self.method_combo.setEnabled(True)
        self.pr_button.setText(f"Run {self._method()}")
        self.pr_button.setEnabled(self.data is not None)

    def _cancel_pr(self):
        """Stops a running calculation: its result would belong to the previous data."""
        if self.pr_worker and self.pr_worker.isRunning():
            self.pr_worker.abort.set()
            self.pr_worker.wait()
        self._pr_button_ready()

    def _show_pr(self):
        """Shows the result of the selected method, if it was calculated."""
        self._show_labels()
        fig = self.pr_canvas.figure
        fig.clear()
        self.evidence_ax = None
        if self._method() in self.pr_results:
            with matplotlib.rc_context({'font.size': 9}):
                self._draw_pr(fig)
        self.pr_canvas.draw_idle()

    def _draw_pr(self, fig):
        method = self._method()
        b = self.pr_results[method]
        d = b['details']
        if 'profile' in b:
            ax_pr, self.evidence_ax, ax_fit = fig.subplots(3, 1, height_ratios=(3, 1.5, 3))
            self._draw_evidence(self.evidence_ax, b['profile'], d['dmax'])
        else:
            ax_pr, ax_fit = fig.subplots(2, 1)
        ax_pr.axhline(0, color='grey', ls='--')
        step = max(1, len(b['r']) // 50)    # GNOM gives many points: not all are marked
        ax_pr.errorbar(b['r'], b['pr'], yerr=b['pr_err'], fmt='-o', color=BLUE, ms=3,
                       errorevery=step, markevery=step)
        ax_pr.set(title=f"P(r) by {method}: Dmax = {d['dmax']:.1f} Å, Rg = {d['rg']:.2f} Å", xlabel='r (Å)', ylabel='P(r)')
        ax_pr.grid(True, alpha=0.5)

        ax_fit.errorbar(b['q'], b['i'], yerr=b['err'], fmt='.', ms=3, color=BLUE, alpha=0.5, label='exp.')
        ax_fit.plot(b['q'], b['fit'], color=DARK_RED, zorder=3, label=f"{method} fit (χ² = {d['chisq']:.2f})")
        ax_fit.set_yscale('log')
        ax_fit.set_ylim(*log_limits(b['i']))
        ax_fit.set(title=f'{method} fit to the data', xlabel='q (Å⁻¹)', ylabel='I(q)')
        ax_fit.grid(True, alpha=0.5)
        ax_fit.legend()

    @staticmethod
    def _draw_evidence(ax, profile, dmax):
        """How well the data define Dmax: a narrow peak is good, a plateau is not."""
        ax.axvspan(profile['low'], profile['high'], color=BLUE, alpha=0.15,
                   label=f"plausible: {profile['low']:.0f} – {profile['high']:.0f} Å")
        ax.plot(profile['dmax'], profile['evidence'], '-o', color=BLUE, ms=3)
        ax.axvline(dmax, color=DARK_RED, label=f"used: {dmax:.1f} Å")
        ax.set_ylim(-8, 0.8)
        shown = profile['dmax'][profile['evidence'] > -8]
        margin = 0.1 * (shown[-1] - shown[0]) + 1
        ax.set_xlim(min(shown[0] - margin, dmax - margin), max(shown[-1] + margin, dmax + margin))
        ax.set(title='Is Dmax well defined?', xlabel='Dmax (Å)', ylabel='Evidence')
        ax.grid(True, alpha=0.5)
        ax.legend(loc='lower right', fontsize=8)

    # --- Saving ---

    def _path(self, suffix):
        """A file of report/."""
        return os.path.join(self.output_dir, "report", self.prefix + suffix)

    def _out_path(self, method):
        """The P(r) file, at the top of the folder: it is the input of Dammif."""
        return os.path.join(self.output_dir, f"{self.prefix}_{method}.out")

    def _save_guinier(self):
        """Saves the plots, the curves and the summary."""
        self.save_timer.stop()
        r = self.result
        if not r:
            return
        q, i, fit = r['q'], r['i'], r['fit']
        try:
            self.tabs.save_overview(self._path("_Guinier_Graphs.png"), self._path("_Guinier_Graphs.svg"))
            np.savetxt(self._path("_01_Rg.txt"), np.c_[fit.q**2, fit.ln_i, fit.ln_fit, fit.residuals],
                       header="q^2\tln(I_exp)\tln(I_theo)\tnormalized_residuals")
            x = q * fit.rg
            np.savetxt(self._path("_02_Norm-Kratky.txt"), np.c_[x, x**2 * i / fit.i0],
                       header="q*Rg\t(q*Rg)^2*(I(q)/I(0))")
            np.savetxt(self._path("_03_VC.txt"), np.c_[q, q * i], header="q\tI(q)*q")
            np.savetxt(self._path("_04_VC_integral.txt"), np.c_[q, vc_integral(q, i)],
                       header="q\tCumulative_Integral")
            self._save_summary()
            self._save_parameters()
        except OSError as e:
            QMessageBox.critical(self, "Save Error", str(e))

    def _save_parameters(self):
        r = self.result
        rows = [("Input", self.input_path), ("q unit in file", self.unit_combo.currentText())]
        if r:
            fit = r['fit']
            rows += [("Guinier range (indices)", f"{fit.imin}-{fit.imax}"),
                     ("Guinier q range (A^-1)", f"{fit.q[0]:.4f}-{fit.q[-1]:.4f}"),
                     ("MW up to q", f"{r['q_limit']:.3f} ({self.limit.combo.currentText()})")]
        for method, result in self.pr_results.items():
            d = result['details']
            rows += [(f"{method} q range (A^-1)", f"{d['qmin']:.4f}-{d['qmax']:.4f}"),
                     (f"{method} Dmax (A)", f"{d['dmax']:.1f}" + (" imposed" if result.get('imposed') else ""))]
        write_parameters(self.output_dir, "Sexier v8.2", rows)

    def _save_summary(self):
        """The summary is always written completely: Guinier, MW, and P(r) if available."""
        r = self.result
        with open(self._path("_05_Summary.txt"), 'w', encoding='utf-8') as f:
            if r:
                fit = r['fit']
                f.write(f"Rg\t{fit.rg:.4e}\t{fit.rg_err:.4e}\nI0\t{fit.i0:.4e}\t{fit.i0_err:.4e}\n")
                f.write(f"qmin*Rg\t{fit.qmin_rg:.4e}\nqmax*Rg\t{fit.qmax_rg:.4e}\nR2_value\t{fit.r2:.4f}\n")
                if self.auto_score is not None:
                    f.write(f"Auto_fit_Score\t{self.auto_score:.2f}\n")
                f.write(f"MW_Vc(q<{r['q_limit']:.3f}, {self.limit.combo.currentText()})\t{r['mw']:.4e}\n")
                f.write("Vp_Porod\t{:.4e}\nVp_corrected\t{:.4e}\n".format(*r['porod_volumes']))
                f.write(f"MW_Porod\t{r['mw_porod']:.4e}\n")
                f.write(f"Oligomeric State\t{self._oligomer_state()[0]}\n")
            for method, result in self.pr_results.items():
                d = result['details']
                f.write(f"\n# {method} Results\n")
                f.write(f"Rg_{method}\t{d['rg']:.4e}\t{d['rger']:.4e}\n")
                f.write(f"Dmax_{method}\t{d['dmax']:.4e}\t{d['dmaxer']:.4e}\n")
                f.write(f"Chi2_{method}\t{d['chisq']:.4f}\n")
                f.write(f"q_range_{method}\t{d['qmin']:.4f}\t{d['qmax']:.4f}\n")
                if 'profile' in result:
                    p = result['profile']
                    f.write(f"Dmax_mode_{method}\t{'imposed' if result['imposed'] else 'automatic'}\n")
                    f.write(f"Dmax_plausible_{method}\t{p['low']:.1f}\t{p['high']:.1f}\n")
                if 'score' in d:
                    f.write(f"Total_Estimate_{method}\t{d['score']:.4f}\t{d['quality']}\n")

    def _save_pr(self):
        method = self._method()
        b = self.pr_results[method]
        try:
            for extension in ("png", "svg"):
                self.pr_canvas.figure.savefig(self._path(f"_{method}_Graphs.{extension}"), dpi=200)
            pr_path = self._path("_pr.txt" if method == "BIFT" else f"_{method}_pr.txt")
            np.savetxt(pr_path, np.c_[b['r'], b['pr'], b['pr_err']],
                       header="r\tP(r)\terror", fmt="%.6e")
            np.savetxt(self._path(f"_06_{method}_fit.txt"), np.c_[b['q'], b['i'], b['err'], b['fit']],
                       header="q\tI_exp\tErr_exp\tI_fit", fmt="%.6e")
            if 'profile' in b:
                np.savetxt(self._path("_07_BIFT_Dmax.txt"), np.c_[b['profile']['dmax'], b['profile']['evidence']],
                           header="Dmax\tevidence (0 = best)", fmt="%.4f")
            if 'out' in b:
                with open(self._out_path(method), 'w', encoding='utf-8') as f:
                    f.write(b['out'])
            self._save_summary()
            self._save_parameters()
        except OSError as e:
            QMessageBox.critical(self, "Save Error", str(e))

    # --- Reset and close ---

    def _enable_buttons(self, enabled):
        for b in (self.process_button, self.auto_button, self.pr_button):
            b.setEnabled(enabled)
        self._enable_dammif()

    def _enable_dammif(self):
        self.dammif_button.setEnabled(self.output_dir is not None
                                      and os.path.exists(self._out_path("GNOM")))

    def _open_in_dammif(self):
        from dammif import DammifApp
        open_window(DammifApp).open_out(self._out_path("GNOM"))

    def _reset(self):
        if self.save_timer.isActive():
            self._save_guinier()
        self._cancel_pr()
        self._clear_data()
        for entry in (self.qmin_entry, self.qmax_entry, self.sequence_entry,
                      self.dmax_entry, self.pr_qmin_entry, self.pr_qmax_entry):
            entry.clear()
        self.limit.clear()
        self.file_label.setText("No file selected")
        self.unit_label.setText("")
        self._enable_buttons(False)
        self._show_result(None)
        self._show_pr()

    def closeEvent(self, event):
        if self.save_timer.isActive():
            self._save_guinier()
        self._cancel_pr()
        super().closeEvent(event)


if __name__ == "__main__":
    run_standalone(MainWindow)
