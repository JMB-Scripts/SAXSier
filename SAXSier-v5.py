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
from PySide6.QtCore import Qt

from saxs_common import apply_style, set_role, open_window, forget_closed_windows, OPEN_WINDOWS
from ragtime import SAXSAnalysisApp
from sexier import MainWindow as SexierMainWindow
from sub_me import SubMeApp
from saxsting import SAXStingApp
from SAXSpectation import SAXSpectationApp
from dammif import DammifApp

# (section title, [(button, description, window)]): the steps of an analysis, in order, then the tools
TOOLS = [
    ("Analysis, step by step", [
        ("1. SubMe",
         "Buffer subtraction for SEC-SAXS, with an averaged region or a linear baseline.",
         SubMeApp),
        ("2. Ragtime",
         "Guinier and MW analysis on a series of SEC-SAXS profiles: I(0) vs Rg and I(0) vs MW.",
         SAXSAnalysisApp),
        ("3. Sexier",
         "Detailed analysis of a single profile: Guinier, Kratky, MW, P(r) by BIFT or GNOM.",
         SexierMainWindow),
        ("4. Dammif",
         "Ab initio models from a GNOM P(r): DAMMIF, average by DAMAVER, refinement by DAMMIN.",
         DammifApp),
    ]),
    ("Tools", [
        ("SAXSting",
         "Superimposes several SAXS curves and compares Rg, I(0), MW and Kratky.",
         SAXStingApp),
        ("SAXSpectations",
         "Fits of models to the data (.fit, .fir): normalised residuals, chi² and comparison.",
         SAXSpectationApp),
    ]),
]


class SAXSLauncher(QMainWindow):
    """Main launcher window of the SAXSier suite."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("JMB-Scripts: SAXSier")
        self.resize(560, 560)

        main_widget = QWidget()
        layout = QVBoxLayout(main_widget)
        layout.setSpacing(10)
        layout.setContentsMargins(20, 20, 20, 20)

        title = set_role(QLabel("SAXSier, Analysis Suite"), "title")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        for section, tools in TOOLS:
            layout.addSpacing(6)
            layout.addWidget(QLabel(f"<b>{section}</b>"))
            for name, description, window_class in tools:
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
        open_window(window_class)

    def quit_application(self):
        """Closes every window of the suite, after confirmation if tools are still open."""
        forget_closed_windows()
        n_open = sum(w.isVisible() for w in OPEN_WINDOWS)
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
