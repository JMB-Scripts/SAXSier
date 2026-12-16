# -*- mode: python ; coding: utf-8 -*-
# Builds the SAXSier application, with the same file on macOS and Windows.
#
#   uv run --no-project --python 3.13 --with-requirements requirements.txt \
#          --with pyinstaller==6.16.0 pyinstaller --noconfirm SAXSier.spec
#
# uv creates a clean environment by itself: nothing to activate.
# Result in dist/:  macOS    SAXSier.app
#                   Windows  SAXSier.exe (single file) and SAXSier/ (folder, to be zipped)
import json
import os
import sys

import matplotlib
from matplotlib import font_manager

VERSION = '5.0.0'
ICON = 'sexier.icns'    # converted to .ico by PyInstaller on Windows (needs Pillow)


def make_font_cache():
    """Font list of matplotlib, limited to the fonts shipped with matplotlib.

    Without it, the first start scans all the fonts of the computer (about 20 s).
    These fonts have relative paths, so the list is valid on any computer.
    """
    folder = os.path.join(workpath, 'mpl_cache')
    os.makedirs(folder, exist_ok=True)
    name = f'fontlist-v{font_manager.FontManager.__version__}.json'
    path = os.path.join(folder, name)
    font_manager.json_dump(font_manager.fontManager, path)
    with open(path) as f:
        fonts = json.load(f)
    for key in ('ttflist', 'afmlist'):
        fonts[key] = [font for font in fonts[key] if not os.path.isabs(font['fname'])]
        if not fonts[key]:
            raise SystemExit(f'No matplotlib font found in {key}')
    with open(path, 'w') as f:
        json.dump(fonts, f)
    return path


a = Analysis(
    ['SAXSier-v5.py'],
    datas=[(make_font_cache(), 'mpl_cache')],
    # Loaded by matplotlib only when a figure is saved in these formats
    hiddenimports=['matplotlib.backends.backend_' + name for name in ('svg', 'pdf', 'ps', 'pgf')],
    excludes=['tkinter', 'IPython', 'notebook', 'pytest'],
)
pyz = PYZ(a.pure)

options = dict(name='SAXSier', icon=ICON, console=False, upx=False)

# Folder version: fast start
folder_exe = EXE(pyz, a.scripts, exclude_binaries=True, **options)
folder = COLLECT(folder_exe, a.binaries, a.datas, name='SAXSier', upx=False)

if sys.platform == 'darwin':
    app = BUNDLE(
        folder,
        name='SAXSier.app',
        icon=ICON,
        bundle_identifier='com.saxsier.analysis',
        version=VERSION,
        info_plist={'NSHighResolutionCapable': True},
    )
elif sys.platform == 'win32':
    # Single file: nothing to install, unpacks itself at each start
    single_exe = EXE(pyz, a.scripts, a.binaries, a.datas, **options)
