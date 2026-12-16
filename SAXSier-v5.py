import filecmp
import os
import shutil
import sys

# --- Matplotlib font cache ---
def set_mpl_cache_dir():
    """Gives matplotlib a writable folder that already contains its list of fonts.

    If the folder is not writable, matplotlib scans all the fonts again at each start (about 20 s).
    """
    home = os.path.expanduser("~")
    if sys.platform.startswith('win'):
        base_dir = os.getenv('LOCALAPPDATA') or os.path.join(home, 'AppData', 'Local')
    elif sys.platform == 'darwin':
        base_dir = os.path.join(home, 'Library', 'Application Support')
    else:
        base_dir = os.path.join(home, '.config')

    # The application has its own list, limited to the fonts of matplotlib (see SAXSier.spec)
    bundled = os.path.join(getattr(sys, '_MEIPASS', ''), 'mpl_cache')
    frozen = getattr(sys, 'frozen', False) and os.path.isdir(bundled)
    cache_dir = os.path.join(base_dir, 'SAXSier', 'mpl_cache_app' if frozen else 'mpl_cache')

    try:
        os.makedirs(cache_dir, exist_ok=True)
        if frozen:
            for name in os.listdir(bundled):
                target = os.path.join(cache_dir, name)
                if not same_content(os.path.join(bundled, name), target):
                    shutil.copyfile(os.path.join(bundled, name), target)
        os.environ['MPLCONFIGDIR'] = cache_dir
    except OSError as e:
        print(f"Warning: Could not set custom Matplotlib cache: {e}")
        if frozen:
            os.environ['MPLCONFIGDIR'] = bundled


def same_content(source, target):
    """True if target exists and has the same content as source."""
    return os.path.exists(target) and filecmp.cmp(source, target, shallow=False)

# Run this BEFORE imports
set_mpl_cache_dir()
# ----------------------

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFrame, QMessageBox
)
from PySide6.QtCore import Qt, QThread

from saxs_common import apply_style, set_role
from ragtime import SAXSAnalysisApp
from sexier import MainWindow as SexierMainWindow
from sub_me import SubMeApp
from saxsting import SAXStingApp
from SAXSpectation import SAXSpectationApp
from dammif import DammifApp

# (button, description, window)
TOOLS = [
    ("Ragtime",
     "Guinier and MW analysis on a series of SEC-SAXS profiles: I(0) vs Rg and I(0) vs MW.",
     SAXSAnalysisApp),
    ("Sexier",
     "Detailed analysis of a single profile: Guinier, Kratky, MW, P(r) by BIFT or GNOM.",
     SexierMainWindow),
    ("SAXSting",
     "Superimposes several SAXS curves and compares Rg, I(0), MW and Kratky.",
     SAXStingApp),
    ("SubMe",
     "Buffer subtraction for SEC-SAXS, with an averaged region or a linear baseline.",
     SubMeApp),
    ("SAXSpectations",
     "Fits of models to the data (.fit, .fir): normalised residuals, chi² and comparison.",
     SAXSpectationApp),
    ("Dammif",
     "Ab initio models from a GNOM P(r): DAMMIF, average by DAMAVER, refinement by DAMMIN.",
     DammifApp),
]


class SAXSLauncher(QMainWindow):
    """Main launcher window of the SAXSier suite."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("JMB-Scripts: SAXSier")
        self.resize(560, 500)
        self.opened_windows = []

        main_widget = QWidget()
        layout = QVBoxLayout(main_widget)
        layout.setSpacing(10)
        layout.setContentsMargins(20, 20, 20, 20)

        title = set_role(QLabel("SAXSier, Analysis Suite"), "title")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        for name, description, window_class in TOOLS:
            layout.addWidget(self._create_tool_card(name, description, window_class))
        layout.addStretch()

        quit_button = set_role(QPushButton("Quit Application"), "danger")
        quit_button.clicked.connect(self.quit_application)
        layout.addWidget(quit_button)

        self.setCentralWidget(main_widget)

    def _create_tool_card(self, name, description, window_class):
        card = set_role(QFrame(), "card")
        layout = QHBoxLayout(card)

        button = QPushButton(name)
        button.setFixedWidth(130)
        button.clicked.connect(lambda: self.launch(window_class))
        label = set_role(QLabel(description), "hint")
        label.setWordWrap(True)

        layout.addWidget(button)
        layout.addWidget(label, stretch=1)
        return card

    def launch(self, window_class):
        self._forget_closed_windows()
        window = window_class()
        self.opened_windows.append(window)
        window.show()

    def _forget_closed_windows(self):
        """Frees closed windows, except those whose calculation is still running."""
        still_used = []
        for window in self.opened_windows:
            busy = any(isinstance(v, QThread) and v.isRunning() for v in vars(window).values())
            if window.isVisible() or busy:
                still_used.append(window)
            else:
                window.deleteLater()
        self.opened_windows = still_used

    def quit_application(self):
        """Closes every window of the suite, after confirmation if tools are still open."""
        n_open = sum(w.isVisible() for w in self.opened_windows)
        if n_open:
            answer = QMessageBox.question(
                self, "Quit SAXSier", f"{n_open} tool window(s) still open. Close everything?")
            if answer != QMessageBox.Yes:
                return
        QApplication.closeAllWindows()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    apply_style(app)
    launcher = SAXSLauncher()
    launcher.show()
    sys.exit(app.exec())
