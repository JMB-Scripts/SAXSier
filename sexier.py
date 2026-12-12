"""
Sexier v8.0: complete analysis of one SAXS profile (part of the SAXSier suite).

WORKFLOW
1. "Browse File": the Guinier region is found automatically and everything is plotted.
2. Change qmin/qmax if needed, then "Re-Process Data".
3. Choose the upper limit of the Vc integral in "MW up to q". With the MW of the sequence,
   the oligomeric state is estimated.
4. "Run BIFT" calculates P(r). Without Dmax, the search is centred on 3 x Rg.

CONVENTIONS
- q is in A^-1. A file in nm^-1 is converted: see "q unit in file".
- qmin/qmax are indices in the data, both included.

METHODS
- Guinier: ln I(q) = ln I(0) - (Rg^2 / 3) q^2 ; residuals are divided by sigma(I) / I
- MW (proteins): Vc = I(0) / integral(q.I(q) dq) ; MW = Vc^2 / Rg / 0.1231
- Porod: Vp = 2 pi^2 I(0) / integral(q^2.I(q) dq) up to 8/Rg ; MW = Vp / 1.2
- P(r): Bayesian indirect Fourier transform, see bift.py

OUTPUT, saved automatically in <file>_Sexier_out/
- _Guinier_Graphs.png/.svg, _01_Rg, _02_Norm-Kratky, _03_VC, _04_VC_integral, _05_Summary
- after BIFT: _BIFT_Graphs.png/.svg, _pr, _06_BIFT_fit
"""
import os
import threading

from saxs_common import (
    BLUE, DARK_RED, UNITS, set_role, run_standalone, read_dat, convert_unit,
    guinier_fit, find_guinier_region, mw_from_vc, porod, vc_integral,
)
from saxs_plots import PlotTabs, MwLimitRow, new_canvas, cursor_text, log_limits
from bift import doBift

import numpy as np
import matplotlib

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)


class BiftThread(QThread):
    """Runs BIFT in the background."""
    finished_ok = Signal(dict)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, q, i, err, dmax):
        super().__init__()
        self.data = (q, i, err)
        self.dmax = dmax
        self.abort = threading.Event()

    def put(self, message):
        """Receives the progress messages of doBift."""
        update = message['update']
        if 'spoint' in update:
            self.progress.emit(f"BIFT: {100 * update['spoint'] // update['tpoint']} %")
        else:
            self.progress.emit(update['status'])

    def run(self):
        try:
            result = doBift(
                *self.data, filename="temp", npts=51,
                alpha_min=0.001, alpha_max=100, alpha_n=20,
                dmax_min=0.5 * self.dmax, dmax_max=1.5 * self.dmax, dmax_n=20,
                mc_runs=100, queue=self, abort_check=self.abort)
        except Exception as e:
            if not self.abort.is_set():
                self.failed.emit(f"BIFT stopped: {e}")
            return
        if self.abort.is_set():
            return
        if result:
            self.finished_ok.emit(result)
        else:
            self.failed.emit("BIFT did not converge. Try another Dmax or q range.")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("JMB-Scripts: Sexier v8.0, SAXS profile analysis")

        self.bift_worker = None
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
        self.bift = None              # result of doBift

    # --- Interface ---

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        self.tabs = PlotTabs(self._show_cursor)
        self.bift_canvas = new_canvas(self._show_cursor)
        layout.addWidget(self.tabs, stretch=3)
        layout.addWidget(self._build_controls())
        layout.addWidget(self.bift_canvas, stretch=2)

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

        section("P(r) analysis (BIFT)")
        self.dmax_entry, = entries(self._run_bift, "Dmax (Å)")
        self.dmax_entry.setPlaceholderText("3 x Rg")
        self.bift_qmin_entry, self.bift_qmax_entry = entries(self._run_bift, "q from", "to")
        self.bift_button = button("Run BIFT", self._run_bift)
        box.addWidget(self.bift_button)
        self.bift_label = label()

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
            output_dir = os.path.join(os.path.dirname(path), f"{prefix}_Sexier_out")
            os.makedirs(output_dir, exist_ok=True)
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Error", str(e))
            return
        self.raw, self.prefix, self.output_dir = raw, prefix, output_dir
        self.file_label.setText(prefix.replace('_', '_​'))   # lets long names wrap
        self._enable_buttons(True)
        self._convert_and_analyse()

    def _on_unit_changed(self):
        if self.raw is not None:
            self._cancel_bift()
            self._set_bift(None)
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
            volume, mw_porod = porod(q, i, fit.i0, fit.rg)
            mw = mw_from_vc(q, i, fit.i0, fit.rg, limit)
            result = dict(result, q_limit=limit, mw=mw, porod_volume=volume, mw_porod=mw_porod,
                          log_q=self.log_q_checkbox.isChecked(),
                          mw_text=f"MW (q<{limit:.2f}): {mw / 1000:,.1f} kDa\n"
                                  f"MW (Porod): {mw_porod / 1000:,.1f} kDa")
        self.result = result
        self.tabs.show_result(result)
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
        if not self.bift:
            self.bift_label.setText("Rg:\nDmax:\nχ²:")
        else:
            d = self.bift['details']
            agrees = r and abs(d['rg'] - r['fit'].rg) < 0.05 * r['fit'].rg
            color = 'green' if agrees else '#1f2933'
            # The Monte Carlo error is zero when a single draw dominates: it is then meaningless
            rg_err = f" ± {d['rger']:.2f}" if d['rger'] >= 0.005 else ""
            dmax_err = f" ± {d['dmaxer']:.1f}" if d['dmaxer'] >= 0.05 else ""
            self.bift_label.setText(
                f"Rg: <font color='{color}'>{d['rg']:.2f}{rg_err} Å</font><br>"
                f"Dmax: {d['dmax']:.1f}{dmax_err} Å<br>χ²: {d['chisq']:.2f}")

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

    # --- BIFT ---

    def _run_bift(self):
        if self.data is None or (self.bift_worker and self.bift_worker.isRunning()):
            return

        def number(entry):
            text = entry.text().replace(',', '.').strip()
            return float(text) if text else None

        try:
            dmax, qmin, qmax = map(number, (self.dmax_entry, self.bift_qmin_entry, self.bift_qmax_entry))
        except ValueError:
            QMessageBox.warning(self, "BIFT", "Dmax and the q range must be numbers.")
            return
        if dmax is None:
            dmax = 3 * self.result['fit'].rg if self.result else 150.0
        q, i, err = self.data.T
        # Points without a positive error have no weight in the fit
        mask = (err > 0) & (q >= (qmin or 0)) & (q <= (qmax or np.inf))
        if dmax <= 0 or np.count_nonzero(mask) < 20:
            QMessageBox.warning(self, "BIFT", "Dmax must be positive, and at least 20 points "
                                              "with a positive error are needed in the q range.")
            return

        self.bift_button.setEnabled(False)
        self.bift_button.setText("BIFT: 0 %")
        self.bift_worker = BiftThread(q[mask], i[mask], err[mask], dmax)
        self.bift_worker.progress.connect(self._on_bift_progress)
        self.bift_worker.finished_ok.connect(self._on_bift_finished)
        self.bift_worker.failed.connect(self._on_bift_failed)
        self.bift_worker.start()

    def _is_current(self):
        """False for a late signal of a cancelled calculation."""
        return self.sender() is self.bift_worker and not self.bift_worker.abort.is_set()

    def _on_bift_progress(self, text):
        if self._is_current():
            self.bift_button.setText(text)

    def _on_bift_finished(self, bift):
        if self._is_current():
            self._bift_button_ready()
            self._set_bift(bift)
            self._save_bift()

    def _on_bift_failed(self, message):
        if self._is_current():
            self._bift_button_ready()
            QMessageBox.critical(self, "BIFT", message)

    def _bift_button_ready(self):
        self.bift_button.setText("Run BIFT")
        self.bift_button.setEnabled(self.data is not None)

    def _cancel_bift(self):
        """Stops a running calculation: its result would belong to the previous data."""
        if self.bift_worker and self.bift_worker.isRunning():
            self.bift_worker.abort.set()
            self.bift_worker.wait()
        self._bift_button_ready()

    def _set_bift(self, bift):
        self.bift = bift
        self._show_labels()
        fig = self.bift_canvas.figure
        fig.clear()
        if bift:
            with matplotlib.rc_context({'font.size': 9}):
                self._draw_bift(fig)
        self.bift_canvas.draw_idle()

    def _draw_bift(self, fig):
        b, d = self.bift, self.bift['details']
        ax_pr, ax_fit = fig.subplots(2, 1)
        ax_pr.axhline(0, color='grey', ls='--')
        ax_pr.errorbar(b['r'], b['pr'], yerr=b['pr_err'], fmt='-o', color=BLUE, ms=3,
                       label=f"Dmax = {d['dmax']:.1f} Å, Rg = {d['rg']:.2f} Å")
        ax_pr.set(title='Pair-Distance Distribution', xlabel='r (Å)', ylabel='P(r)')
        ax_pr.grid(True, alpha=0.5)
        ax_pr.legend()

        ax_fit.errorbar(b['q'], b['i'], yerr=b['err'], fmt='.', ms=3, color=BLUE, alpha=0.5, label='exp.')
        ax_fit.plot(b['q'], b['fit'], color=DARK_RED, zorder=3, label=f"BIFT fit (χ² = {d['chisq']:.2f})")
        ax_fit.set_yscale('log')
        ax_fit.set_ylim(*log_limits(b['i']))
        ax_fit.set(title='BIFT fit to the data', xlabel='q (Å⁻¹)', ylabel='I(q)')
        ax_fit.grid(True, alpha=0.5)
        ax_fit.legend()

    # --- Saving ---

    def _path(self, suffix):
        return os.path.join(self.output_dir, self.prefix + suffix)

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
        except OSError as e:
            QMessageBox.critical(self, "Save Error", str(e))

    def _save_summary(self):
        """The summary is always written completely: Guinier, MW, and BIFT if available."""
        r = self.result
        with open(self._path("_05_Summary.txt"), 'w', encoding='utf-8') as f:
            if r:
                fit = r['fit']
                f.write(f"Rg\t{fit.rg:.4e}\t{fit.rg_err:.4e}\nI0\t{fit.i0:.4e}\t{fit.i0_err:.4e}\n")
                f.write(f"qmin*Rg\t{fit.qmin_rg:.4e}\nqmax*Rg\t{fit.qmax_rg:.4e}\nR2_value\t{fit.r2:.4f}\n")
                if self.auto_score is not None:
                    f.write(f"Auto_fit_Score\t{self.auto_score:.2f}\n")
                f.write(f"MW_Vc(q<{r['q_limit']:.3f}, {self.limit.combo.currentText()})\t{r['mw']:.4e}\n")
                f.write(f"Vp_Porod\t{r['porod_volume']:.4e}\nMW_Porod\t{r['mw_porod']:.4e}\n")
                f.write(f"Oligomeric State\t{self._oligomer_state()[0]}\n")
            if self.bift:
                d = self.bift['details']
                f.write("\n# BIFT Results\n")
                f.write(f"Rg_BIFT\t{d['rg']:.4e}\t{d['rger']:.4e}\n")
                f.write(f"Dmax_BIFT\t{d['dmax']:.4e}\t{d['dmaxer']:.4e}\n")
                f.write(f"Chi2_BIFT\t{d['chisq']:.4f}\nq_range_BIFT\t{d['qmin']:.4f}\t{d['qmax']:.4f}\n")

    def _save_bift(self):
        b = self.bift
        try:
            for extension in ("png", "svg"):
                self.bift_canvas.figure.savefig(self._path(f"_BIFT_Graphs.{extension}"), dpi=200)
            np.savetxt(self._path("_pr.txt"), np.c_[b['r'], b['pr'], b['pr_err']],
                       header="r\tP(r)\terror", fmt="%.6e")
            np.savetxt(self._path("_06_BIFT_fit.txt"), np.c_[b['q'], b['i'], b['err'], b['fit']],
                       header="q\tI_exp\tErr_exp\tI_fit", fmt="%.6e")
            self._save_summary()
        except OSError as e:
            QMessageBox.critical(self, "Save Error", str(e))

    # --- Reset and close ---

    def _enable_buttons(self, enabled):
        for b in (self.process_button, self.auto_button, self.bift_button):
            b.setEnabled(enabled)

    def _reset(self):
        if self.save_timer.isActive():
            self._save_guinier()
        self._cancel_bift()
        self._clear_data()
        for entry in (self.qmin_entry, self.qmax_entry, self.sequence_entry,
                      self.dmax_entry, self.bift_qmin_entry, self.bift_qmax_entry):
            entry.clear()
        self.limit.clear()
        self.file_label.setText("No file selected")
        self.unit_label.setText("")
        self._enable_buttons(False)
        self._show_result(None)
        self._set_bift(None)

    def closeEvent(self, event):
        if self.save_timer.isActive():
            self._save_guinier()
        self._cancel_bift()
        super().closeEvent(event)


if __name__ == "__main__":
    run_standalone(MainWindow)
