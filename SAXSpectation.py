import sys
import os

# --- Matplotlib & PySide6 Setup ---
import matplotlib
matplotlib.use('QtAgg')

import numpy as np
import matplotlib.pyplot as plt

# PySide6 Imports
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, QMessageBox)
from PySide6.QtCore import Qt

# Matplotlib PySide6 Integration
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar


class SAXSpectationApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SAXSpectations (Normalized Residuals)")
        self.resize(850, 800)
        
        # Enable Native Drag and Drop
        self.setAcceptDrops(True)

        # Data storage variables
        self.filepath = None
        self.header = ""
        self.chi2 = None
        self.data = None
        self.q = None
        self.I_exp = None
        self.err = None
        self.I_fit = None
        self.residuals = None

        self.setup_ui()

    def setup_ui(self):
        # Central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        # --- Control Panel (Buttons) ---
        control_layout = QHBoxLayout()
        
        self.load_btn = QPushButton("Load File")
        self.load_btn.clicked.connect(self.load_file_dialog)
        control_layout.addWidget(self.load_btn)

        self.calc_btn = QPushButton("Add Normalised Residuals")
        self.calc_btn.clicked.connect(self.add_residuals)
        self.calc_btn.setEnabled(False) # Disabled until file is loaded
        control_layout.addWidget(self.calc_btn)

        self.info_label = QLabel("No file loaded. Drag and drop a .fit file anywhere here.")
        self.info_label.setStyleSheet("color: gray; font-style: italic;")
        control_layout.addWidget(self.info_label)

        control_layout.addStretch() # Pushes the quit button to the right

        self.quit_btn = QPushButton("Quit")
        self.quit_btn.clicked.connect(self.close)
        control_layout.addWidget(self.quit_btn)

        layout.addLayout(control_layout)

        # --- Matplotlib Plotting Area ---
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(8, 6), gridspec_kw={'height_ratios': [3, 1]})
        self.fig.tight_layout(pad=4.0)
        
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas, stretch=1) # Stretch allows it to expand

        # Add Matplotlib Toolbar (Save, Zoom, Pan)
        self.toolbar = NavigationToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)

    # --- Native Drag and Drop Events ---
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            filepath = urls[0].toLocalFile() # Get the first dropped file
            self.process_file(filepath)

    # --- File Handling and Logic ---
    def load_file_dialog(self):
        filepath, _ = QFileDialog.getOpenFileName(self, "Open FIT File", "", "FIT Files (*.fit);;All Files (*.*)")
        if filepath:
            self.process_file(filepath)

    def process_file(self, filepath):
        try:
            with open(filepath, 'r') as f:
                lines = f.readlines()
                
            header_lines = []
            data_lines = []
            self.chi2 = None
            
            for line in lines:
                if line.strip():
                    try:
                        # Test if the line is purely numerical data
                        [float(x) for x in line.split()]
                        data_lines.append(line)
                    except ValueError:
                        header_lines.append(line)
                        # Look for Chi^2 in the header
                        if "Chi^2:" in line:
                            parts = line.split("Chi^2:")
                            if len(parts) > 1:
                                self.chi2 = parts[1].split()[0]
                        
            self.header = "".join(header_lines)
            
            # Load the numeric data
            data = np.loadtxt(data_lines)
            if data.shape[1] < 4:
                QMessageBox.critical(self, "Error", "File must have at least 4 columns:\nq, I-exp, error, I-fit")
                return
                
            self.filepath = filepath
            self.data = data
            self.q = data[:, 0]
            self.I_exp = data[:, 1]
            self.err = data[:, 2]
            self.I_fit = data[:, 3]
            self.residuals = None  # Reset residuals on new load
            
            # Update labels
            status_text = f"Loaded: {os.path.basename(filepath)}"
            if self.chi2:
                status_text += f"  |  Chi²: {self.chi2}"
            
            self.info_label.setText(status_text)
            self.info_label.setStyleSheet("color: black; font-weight: bold;")
            self.calc_btn.setEnabled(True)
            
            self.plot_data()
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load file:\n{str(e)}")

    def plot_data(self):
        self.ax1.clear()
        self.ax2.clear()

        # Top Plot Title with Chi^2
        title = "SAXS Experimental vs Fit"
        if self.chi2:
            title += f" ($\\chi^2$: {self.chi2})"
        self.ax1.set_title(title)

        # Top Plot: SAXS Log Intensity
        self.ax1.plot(self.q, self.I_exp, 'o', markersize=3, label="I-exp", color="#1f77b4", alpha=0.7)
        self.ax1.plot(self.q, self.I_fit, '-', label="I-fit", color="#d62728", linewidth=1.5)
        self.ax1.set_yscale('log')
        self.ax1.set_ylabel("Intensity (log scale)")
        self.ax1.legend()
        self.ax1.grid(True, which="both", ls="--", alpha=0.3)

        # Bottom Plot: Residuals
        if self.residuals is not None:
            self.ax2.plot(self.q, self.residuals, '.', color="purple", markersize=3)
            self.ax2.axhline(0, color='black', linestyle='--', linewidth=1)
            self.ax2.set_ylabel("Norm. Residuals")
        else:
            self.ax2.text(0.5, 0.5, "Click 'Add Normalised Residuals' to compute.", 
                          ha='center', va='center', transform=self.ax2.transAxes, color="gray")

        self.ax2.set_xlabel("q")
        self.ax2.grid(True, ls="--", alpha=0.3)

        self.canvas.draw()

    def add_residuals(self):
        if self.data is None:
            return
            
        # Calculate residuals
        safe_err = np.where(self.err == 0, 1e-10, self.err)
        self.residuals = (self.I_exp - self.I_fit) / safe_err
        
        # Append new column
        new_data = np.column_stack((self.data, self.residuals))
        
        # Construct save path
        base, ext = os.path.splitext(self.filepath)
        save_path = f"{base}-residuals{ext}"
        
        try:
            fmt = ' '.join(['%14.6e'] * new_data.shape[1])
            with open(save_path, 'w') as f:
                if self.header:
                    f.write(self.header)
                np.savetxt(f, new_data, fmt=fmt)
                
            QMessageBox.information(self, "Success", f"Data saved successfully as:\n{os.path.basename(save_path)}")
            
            self.plot_data()
            self.calc_btn.setEnabled(False) # Prevent double-clicking
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save file:\n{str(e)}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion") 
    window = SAXSpectationApp()
    window.show()
    sys.exit(app.exec())