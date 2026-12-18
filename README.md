## SAXSier Suite

**To view everything at a glance**

An integrated, user-friendly suite for reduction, analysis, and visualization of SAXS and SEC-SAXS data.

The idea is to get a maximum of information through various plots (Guinier, Normalized Kratky, Volume of Correlation) at a glance.

All plots are automatically saved as image and txt files in a dedicated folder. This (at least for me) helps to keep an insightful trace of the analysis.

> **New: version 5.** All the tools have been reworked, with two new ones: SAXSpectations (residuals of fits) and Dammif (ab initio models).
> Standalone apps for macOS and Windows: see [Download](#-download). The Python scripts work too (see Installation).


[A small **Wiki** is here](https://github.com/JMB-Scripts/SAXSier/wiki)

📖 **Overview**

<img width="672" height="640" alt="image" src="https://github.com/user-attachments/assets/cb51ad82-b1a8-49f7-b2d1-e455dc2c2034" />





SAXSier is a software toolkit designed to streamline the Small-Angle X-ray Scattering (SAXS) analysis pipeline. It facilitates buffer subtraction for SEC-SAXS, automated Guinier assessment, molecular weight estimation, Pair-Distance Distribution $P(r)$ calculations, comparison of fits and ab initio modelling, bridging the gap between raw beamline data and biophysical interpretation.

The suite is built with Python (3.10 to 3.13), PySide6, and Matplotlib, ensuring a modern, responsive interface for Windows, macOS and Linux.

🛠️ **Included Tools**

SAXSier v5 includes six specialized modules accessible via a central launcher. The first four are the steps of an analysis, in order: each one opens its result in the next one ("Open in ..." buttons). The last two are tools for any data.

**Analysis, step by step**

**1. SubMe (v5.0) - Buffer Subtraction**

Three methods, one tab each: average buffer, automatic linear baseline, manual linear baseline. The buffer zones are moved with the mouse.

Visualization: laid out as Ragtime. The top of the peak after subtraction is shown as in Ragtime and Sexier (Form Factor, Guinier, Normalized Kratky, Volume of Correlation, whose integral should reach a plateau with a good baseline), the key values (Rg, I(0), MW, buffer drift) are next to the settings, and the raw and subtracted integrals of the series are on the right.

**2. Ragtime (v6.2) - SEC-SAXS Analysis**

Designed for Size-Exclusion Chromatography coupled with SAXS.

Unified Visualization: I(0) vs Rg and I(0) vs MW for the whole elution, and for each frame the Form Factor, Guinier fit, Normalized Kratky plot and Volume of Correlation, in a single window.

A strip shows the whole elution: two bars zoom on the peak. Two other bars select the frames to merge, and the "Selection" tab compares them as SAXSting does, coloured from the first frame to the last, to see a drift along the peak before averaging.

**3. Sexier (v8.2) - Detailed Structural Analysis**

A comprehensive tool for analyzing single scattering profiles.

Guinier & Kratky: Instant visualization of linearity and folding state (Rg, I(0)).

P(r) Distribution: BIFT (Bayesian Indirect Fourier Transform), or GNOM if ATSAS is installed. $Dmax$ is found automatically or can be imposed, and a curve shows how well the data define it.

Molecular Weight: Estimates MW using the Volume of Correlation ($V_c$) and the Porod volume.

**4. Dammif (v1.3) - Ab initio Models** *(new)*

Starts from a GNOM .out file (Sexier can write it). Runs several DAMMIF at the same time. "Average" runs DAMAVER on the checked models in a few seconds: look at the similarity of the models, uncheck some and average again. "Refine" then refines the chosen average with DAMMIN.

Fits, shape, similarity and progress of the calculations at a glance. A summary shows which models were averaged and the clusters of similar shapes found by DAMAVER. "Main cluster only" and "Exclude outliers" choose the models of the next average.

At the end of DAMMIN, the envelope of the refined model is written as a CCP4 map (`dam_ccp4.py`, beads smoothed at 12 Å). Opens the models and the envelope in PyMOL or ChimeraX; the envelope is shown as a mesh, at the level that just holds every bead. `dam_ccp4.py` can also be used alone: `python dam_ccp4.py model.cif`.

**Needs ATSAS**, see below.

**Tools**

**SAXSting (v6.1) - Comparison & Averaging**

Curve Superimposition: Compare multiple datasets visually, raw or normalized ($I/I_0$).

All key parameters ($R_g$, MW, Kratky) are in one table to judge the differences between several scattering curves in a single glance.

Averaging: Statistical averaging of selected curves with error propagation.

**SAXSpectations (v2.0) - Fits and Residuals** *(new)*

Reads the fits of CRYSOL, DAMMIF, MONSA... (.fit, .fir) and shows the normalized residuals.

Compares several models, recalculates χ², and detects systematic differences with the longest run test (used by CorMap).

All the plots can be zoomed and moved with the small toolbar above them.

📁 **Where the files are saved**

All the tools write in one `SAXSier/` folder, created next to the first data you open. Everything that comes from one subtraction is kept together, with one folder per step; each output is the input of the next step:

```
SAXSier/
  Man-BL/                                  one subtraction
    1-SubMe/                               subtracted frames
    2-Ragtime/Peak-756-767/                average-756-767.dat, frames/ (copies of the frames)
    3-Sexier/average-756-767/              average-756-767_GNOM.out
    4-Dammif/average-756-767_GNOM/         01/ 02/ ... Damaver-4models/
  Man-BL-v2/                               another baseline: kept apart
  SAXSting-01/                             Averaged_Normalized_Curves.dat
```

- The files used by the next step (`.dat`, `.out`) are at the top of each folder. The plots, the summary and the text files of the plots are in its `report/` subfolder, with `parameters.txt` (input file, settings, date).
- SubMe makes a new subtraction folder (`Man-BL-v2`...) when the zones change; the same zones replace the files.
- Each tool also works alone: data opened from elsewhere get their own folder in a `SAXSier/` next to them, named after them.
- "Open in Ragtime" (SubMe), "Open in Sexier" (Ragtime) and "Open in Dammif" (Sexier, after GNOM) open the result in the next tool.

⚙️ **Installation**

Clone or download this repository.

Create the environment using the provided environment.yml file:

```bash
conda env create -f environment.yml
```

Activate the environment:

```bash
conda activate saxsier_env
```

Or, without conda, install the packages with pip (exact versions in `requirements.txt`):

```bash
pip install -r requirements.txt
```

Keep all the scripts in the same folder: they share common files (`saxs_common.py`, `saxs_plots.py`, `saxs_atsas.py`, `bift.py`, `dam_ccp4.py`).

Run the launcher:

```bash
python SAXSier-v5.py
```

**Optional programs** (found automatically if they are installed)

- [ATSAS](https://www.embl-hamburg.de/biosaxs/software.html), with a valid licence: needed by Dammif, and by Sexier for GNOM only. Developed with ATSAS 4.2.
- PyMOL or ChimeraX: to open the models of Dammif.

**Building the standalone app** (for developers)

`SAXSier.spec` builds the app with PyInstaller, on macOS and on Windows. With [uv](https://docs.astral.sh/uv/), one command creates a clean environment and builds; nothing to install or activate:

```bash
uv run --no-project --python 3.13 --with-requirements requirements.txt --with pyinstaller==6.16.0 --with pillow pyinstaller --noconfirm SAXSier.spec
```

The result is in `dist/`: `SAXSier.app` on macOS; on Windows `SAXSier.exe` (a single file, nothing to install) and the `SAXSier` folder (starts faster, to be zipped). Windows on ARM (for instance in Parallels on an Apple Silicon Mac) needs the x64 Python, because numba has no Windows ARM version: replace `--python 3.13` by `--managed-python --python cpython-3.13-windows-x86_64-none`.

## 📥 Download

**Version 5**: download the latest version from the [**Releases page**](https://github.com/JMB-Scripts/SAXSier/releases/latest). Nothing to install, no administrator rights needed.

- **Mac** (Apple Silicon, M1 and later): `SAXSier-…-macOS.dmg`. Open it and drag SAXSier into Applications (or any folder).
- **Windows** (64-bit): `SAXSier-…-Windows.exe`, a single file that runs as it is. If it is slow to start or blocked by an antivirus, use `SAXSier-…-Windows.zip` instead: unzip it and run `SAXSier.exe` in the folder.
- **Linux**: coming soon. In the meantime, use the Python scripts (see Installation).

ATSAS (for GNOM and Dammif) and PyMOL or ChimeraX are not included: install them separately (see Optional programs).

**First start.** The apps are not signed (I'm not an official developer), so the system asks for a confirmation once:

- **Mac**: if macOS says the app cannot be opened, go to System Settings > Privacy & Security, scroll down to the Security section and click "Open Anyway".
- **Windows**: if a blue window says "Windows protected your PC", click "More info", then "Run anyway".

The first start, and the first BIFT calculation, take a few more seconds: the next ones are faster.

**Version 4** (previous version): [Mac](https://cloud.univ-grenoble-alpes.fr/s/EXjXBqtzQf3MAsA) and [Windows](https://cloud.univ-grenoble-alpes.fr/s/Cq6eRomfxwRLSF4).


🧪 **Methodology & References**

If you use SAXSier in your research, please cite the original works used within the software:

Guinier Analysis ($R_g$ & $I_0$)

Guinier, A. (1939). La diffraction des rayons X aux très petits angles: application à l'étude de phénomènes ultramicroscopiques. Annales de Physique, 11(12), 161-237.

Molecular Weight (Volume of Correlation)

Rambo, R. P., & Tainer, J. A. (2013). Accurate assessment of mass, models and resolution by small-angle scattering. Nature, 496(7446), 477-481.

P(r) Distribution (BIFT)

The $P(r)$ calculation in Sexier utilizes the Bayesian Indirect Fourier Transform.

Hansen, S. (2000). Bayesian estimation of the pair distance distribution function from small-angle scattering data. Journal of Applied Crystallography, 33(6), 1415-1421.

Glatter, O. (1977). A new method for the evaluation of small-angle scattering data. Journal of Applied Crystallography, 10(5), 415-421.

Hopkins, J. B.  (2024). BioXTAS RAW 2: new developments for a free open-source program for small-angle scattering data reduction and analysis. . Journal of Applied Crystallography (2024), 57, 194-208.

Porod volume correction

Fischer, H., de Oliveira Neto, M., Napolitano, H. B., Polikarpov, I., & Craievich, A. F. (2010). Determination of the molecular weight of proteins in solution from a single small-angle X-ray scattering measurement on a relative scale. Journal of Applied Crystallography, 43(1), 101-109.

Longest run test (CorMap)

Franke, D., Jeffries, C. M., & Svergun, D. I. (2015). Correlation Map, a goodness-of-fit test for one-dimensional X-ray scattering spectra. Nature Methods, 12(5), 419-422.

GNOM, DAMMIF, DAMAVER and DAMMIN are programs of the ATSAS package

Svergun, D. I. (1992). Determination of the regularization parameter in indirect-transform methods using perceptual criteria. Journal of Applied Crystallography, 25(4), 495-503.

Franke, D., & Svergun, D. I. (2009). DAMMIF, a program for rapid ab-initio shape determination in small-angle scattering. Journal of Applied Crystallography, 42(2), 342-346.

Volkov, V. V., & Svergun, D. I. (2003). Uniqueness of ab initio shape determination in small-angle scattering. Journal of Applied Crystallography, 36(3), 860-864.

Svergun, D. I. (1999). Restoring low resolution structure of biological macromolecules from solution scattering using simulated annealing. Biophysical Journal, 76(6), 2879-2886.

Envelope maps (dam_ccp4.py) are made with Gemmi

Wojdyr, M. (2022). GEMMI: A library for structural biology. Journal of Open Source Software, 7(73), 4200.

**Special Thanks**: 

Acknowledgment to Jesse B. Hopkins with Raw, by making everything available it helps me a lot.
(for instance, clearly, I had no idea how to code bift).

📄 **License** (because GitHub asks for one)

Basically be aware it has been coded by a stupid biochemist (for this matter me), so there might be some problems...
And do whatever you want to improve it. 

SAXSier is distributed under the GNU General Public License v3 (see the LICENSE file), because its BIFT code is adapted from [BioXTAS RAW](https://github.com/jbhopkins/bioxtasraw), which uses this license. If you share a modified version, it must stay under the same license, with its source code.

Copyright (c) 2025-2026 JMB
