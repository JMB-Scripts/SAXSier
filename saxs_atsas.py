"""
Access to the ATSAS programs (GNOM, DATGNOM...) for the SAXSier suite.

The PATH is not enough to find ATSAS: an application started from the Finder does not
receive it, and it may still point to an old version whose licence has expired.
find_atsas() therefore tries all the installed versions and keeps the most recent working one.
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

# Usual installation folders, in addition to $ATSAS and to the PATH
FOLDERS = ("~/programs/ATSAS/*", "~/ATSAS*", "/Applications/ATSAS*", "/opt/ATSAS*",
           "C:/Program Files*/ATSAS*", "C:/atsas*")

_found = None


class AtsasError(Exception):
    pass


def external_env():
    """Environment for the other programs (ATSAS, PyMOL, ChimeraX), without the settings of SAXSier."""
    env = dict(os.environ)
    env.pop('MPLCONFIGDIR', None)
    if getattr(sys, 'frozen', False):
        # A PyInstaller application points to its own libraries. Another program must not load them.
        for name in ('QT_PLUGIN_PATH', 'QML2_IMPORT_PATH'):
            env.pop(name, None)
        if 'LD_LIBRARY_PATH' in env:                                              # Linux
            env['LD_LIBRARY_PATH'] = env.get('LD_LIBRARY_PATH_ORIG', '')
        folders = env.get('PATH', '').split(os.pathsep)                           # Windows
        env['PATH'] = os.pathsep.join(f for f in folders if f != sys._MEIPASS)
    return env


class Atsas:
    """One installed version of ATSAS."""

    def __init__(self, bin_dir):
        self.bin_dir = bin_dir
        self.version = ""

    def popen(self, program, *args, cwd=None):
        env = external_env()
        root = os.path.dirname(self.bin_dir)
        if root != "/usr":
            env['ATSAS'] = root    # the licence is searched there
        return subprocess.Popen(
            [os.path.join(self.bin_dir, program), *map(str, args)], cwd=cwd, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors='replace', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

    def run(self, program, *args, cwd=None, abort=None, timeout=None):
        """Waits for the end of the program. Returns its messages, or raises AtsasError."""
        try:
            process = self.popen(program, *args, cwd=cwd)
        except OSError as e:
            raise AtsasError(f"{program}: {e}")
        waited = 0.0
        while True:
            try:
                text = process.communicate(timeout=0.1)[0].strip()
                break
            except subprocess.TimeoutExpired:
                waited += 0.1
                if (abort and abort.is_set()) or (timeout and waited > timeout):
                    process.kill()
                    process.communicate()
                    raise AtsasError(f"{program} was stopped")
        if process.returncode != 0:
            raise AtsasError(text or f"{program} failed (code {process.returncode})")
        return text


def find_atsas():
    """Returns the most recent working version. Raises AtsasError with the reason if none."""
    global _found
    if _found:
        return _found
    folders = [os.path.join(os.environ['ATSAS'], "bin")] if os.environ.get('ATSAS') else []
    in_path = shutil.which("gnom")
    if in_path:
        folders.append(os.path.dirname(in_path))
    for pattern in FOLDERS:
        folders += glob.glob(os.path.join(os.path.expanduser(pattern), "bin"))

    working, error = [], "ATSAS not found"
    for folder in dict.fromkeys(os.path.normpath(f) for f in folders):
        if not shutil.which("gnom", path=folder):
            continue
        atsas = Atsas(folder)
        try:
            text = atsas.run("gnom", "--version", timeout=15)
        except AtsasError as e:
            error = str(e).removeprefix("error: ")
            continue
        match = re.search(r"\d+(\.\d+)+", text)
        atsas.version = match.group() if match else "0"
        working.append(atsas)
    if not working:
        raise AtsasError(error)
    _found = max(working, key=lambda a: [int(n) for n in a.version.split('.')])
    return _found


def run_gnom(q, i, err, dmax=None, rg=None, name="data", abort=None):
    """
    P(r) by GNOM with the given Dmax, or by DATGNOM, which chooses Dmax, if dmax is None
    (rg is then required). All the points given are used. Returns the same dictionary as doBift,
    with the complete GNOM file in 'out'.
    """
    atsas = find_atsas()
    with tempfile.TemporaryDirectory() as folder:
        np.savetxt(os.path.join(folder, "data.dat"), np.c_[q, i, err], fmt="%.8e")
        if dmax is None:
            program, args = "datgnom", (f"--rg={rg:.4f}", f"--last={len(q)}")
        else:
            program, args = "gnom", (f"--rmax={dmax:.4f}",)
        message = atsas.run(program, "data.dat", *args, "--output=result.out", cwd=folder, abort=abort)
        try:
            with open(os.path.join(folder, "result.out"), encoding='utf-8', errors='replace') as f:
                text = f.read()
        except OSError:
            raise AtsasError(message or f"{program} gave no result")
    return read_gnom(text.replace("data.dat", f"{name}.dat"))


def read_gnom(text):
    """Reads the content of a GNOM .out file (ATSAS 3 and later)."""
    number = r"([-+.\dEe]+)"

    def find(pattern):
        match = re.search(pattern, text)
        if not match:
            raise AtsasError("The GNOM file could not be read")
        return match.groups()

    def table(start, end, columns):
        """Lines of the table that have the expected number of columns."""
        part = text.partition(start)[2]
        rows = [line.split() for line in (part.partition(end)[0] if end else part).splitlines()]
        try:
            return np.array([row for row in rows if len(row) == columns], dtype=float).T
        except ValueError:
            raise AtsasError("The GNOM file could not be read")

    # Columns: q, I, error, fit, fit at zero beam size. The extrapolated points have no I.
    curve = table("I REG", "####", 5)
    pr = table("P(R)      ERROR", None, 3)
    if not curve.size or not pr.size:
        raise AtsasError("The GNOM file could not be read")
    q, i, err, fit = curve[:4]
    rg, rg_err = map(float, find(rf"Real space Rg:\s+{number}\s+\+-\s+{number}"))
    score, quality = find(rf"Total Estimate:\s+{number}\s+\(an? (.+?) solution\)")
    return dict(
        r=pr[0], pr=pr[1], pr_err=pr[2], q=q, i=i, err=err, fit=fit, out=text,
        details=dict(rg=rg, rger=rg_err, dmax=pr[0][-1], dmaxer=0.0,
                     chisq=float(np.mean(((i - fit) / err)**2)), qmin=q[0], qmax=q[-1],
                     score=float(score), quality=quality))
