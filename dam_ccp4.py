#!/usr/bin/env python3
"""
================================================================================
NAME
    dam_ccp4.py - Convertit des modèles SAXS ab initio (DAMMIN/DAMMIF/DAMAVER)
                  au format PDB ou mmCIF en cartes de densité CCP4 (.ccp4).

SYNOPSIS
    python dam_ccp4.py <INPUT> [-o OUTPUT] [-r RESOLUTION] [-s SPACING] [-m MARGIN]
    python dam_ccp4.py --manual

DESCRIPTION
    Ce script lit un fichier de coordonnées (PDB, CIF, mmCIF) de billes (dummy
    atoms) ou un dossier complet de modèles SAXS et génère des cartes volumétriques
    lissées au format .ccp4 via Gemmi (convolution gaussienne dans l'espace
    réciproque).

    Caractéristiques techniques :
    - Supporte nativement les formats .pdb, .cif et .mmcif (ATSAS récent).
    - Applique un véritable lissage gaussien (B-factor blurring dans l'espace
      réciproque) indépendant des limites internes des facteurs de diffusion
      atomiques : fusionne garanti les billes en une enveloppe continue.
    - Calcule et inscrit les décalages d'index (NXSTART, NYSTART, NZSTART) dans
      l'en-tête CCP4 pour une superposition exacte dans PyMOL, ChimeraX ou Coot.

OPTIONS
    INPUT
        Chemin vers un fichier (.pdb, .cif, .mmcif) unique ou un dossier contenant
        plusieurs modèles à traiter par lots.

    -o, --output <DIR>
        Dossier de destination pour les fichiers .ccp4 générés.
        (Défaut : même répertoire que le fichier ou dossier d'entrée).

    -r, --resolution <FLOAT>
        Résolution de lissage en Å (correspond à la largeur à mi-hauteur FWHM du
        noyau gaussien). Plus la valeur est grande, plus l'enveloppe est lisse.
        Valeurs conseillées : 10.0 à 18.0 Å selon l'espacement des billes.
        (Défaut : 12.0).

    -s, --spacing <FLOAT>
        Pas de grille (taille de voxel) en Å.
        (Défaut : 2.0).

    -m, --margin <FLOAT>
        Marge de sécurité ajoutée autour du modèle en Å pour éviter toute
        troncature de l'enveloppe aux bords de la boîte.
        (Défaut : 25.0).

    -M, --manual
        Affiche ce manuel complet et quitte.

    -h, --help
        Affiche l'aide rapide des arguments en ligne de commande.

DÉPENDANCES
    - Python >= 3.8
    - gemmi (inclus dans CCP4 ou via `pip install gemmi`)

EXEMPLES D'UTILISATION
    1. Convertir un modèle unique avec lissage standard (12 Å) :
       python dam_ccp4.py 01-1.cif

    2. Convertir tout un dossier avec un lissage doux (16 Å) :
       python dam_ccp4.py ./dossier_dammif/ -r 16.0 -o ./cartes_ccp4/

    3. Visualisation dans PyMOL (le niveau qui enveloppe toutes les billes est
       affiché par le script, voir enclosing_level). PyMOL normalise les cartes
       CCP4 à leur chargement (niveaux en sigma) : le désactiver d'abord pour
       utiliser ce niveau.
       set normalize_ccp4_maps, 0
       load 01-1.cif
       load 01-1.ccp4
       isomesh enveloppe, 01-1, <niveau>

DANS SAXSIER
    Dammif crée man-1.ccp4 à la fin de DAMMIN (12 Å) et l'ouvre dans PyMOL ou
    ChimeraX en maillage (mesh), au niveau qui enveloppe toutes les billes.
================================================================================
"""

import argparse
import math
import sys
from pathlib import Path
import gemmi
import numpy as np

SUPPORTED_EXTS = {".pdb", ".cif", ".mmcif"}


def structure_to_ccp4(
    struct_path: Path,
    out_path: Path,
    resolution: float = 12.0,
    spacing: float = 2.0,
    margin: float = 25.0,
):
    # 1. Lecture automatique (PDB ou mmCIF/CIF)
    st = gemmi.read_structure(str(struct_path))
    if len(st) == 0:
        print(f"[Ignoré] Aucune coordonnée trouvée dans {struct_path.name}")
        return

    # 2. Définir la boîte englobante orthogonale P1 avec marge
    # On s'assure que la marge est au moins égale à 1.5x la résolution demandée
    effective_margin = max(margin, 1.5 * resolution)
    box = st.calculate_box(margin=effective_margin)
    # Le coin de la boîte tombe sur un nœud de la grille : l'origine écrite dans l'en-tête
    # (NXSTART... en nombre de pas) place alors la carte exactement sur les billes
    box.minimum = gemmi.Position(*(math.floor(v / spacing) * spacing
                                   for v in (box.minimum.x, box.minimum.y, box.minimum.z)))
    size = box.get_size()

    # Dimensions de grille arrondies au pas demandé (multiples pairs favorables à la FFT)
    nu = max(8, int(math.ceil(size.x / spacing / 2.0)) * 2)
    nv = max(8, int(math.ceil(size.y / spacing / 2.0)) * 2)
    nw = max(8, int(math.ceil(size.z / spacing / 2.0)) * 2)

    cell = gemmi.UnitCell(nu * spacing, nv * spacing, nw * spacing, 90.0, 90.0, 90.0)
    sg = gemmi.SpaceGroup("P 1")

    # 3. Déposer une impulsion ponctuelle à la position exacte de chaque bille sur la grille
    grid = gemmi.FloatGrid(nu, nv, nw)
    grid.set_unit_cell(cell)
    grid.spacegroup = sg

    atom_count = 0
    for model in st:
        for chain in model:
            for res in chain:
                for atom in res:
                    # Coordonnées relatives au coin minimum de la boîte
                    rel_pos = gemmi.Position(
                        atom.pos.x - box.minimum.x,
                        atom.pos.y - box.minimum.y,
                        atom.pos.z - box.minimum.z,
                    )
                    frac = cell.fractionalize(rel_pos)
                    # Interpolation trilinéaire sur les 8 voxels voisins pour éviter tout crénelage
                    grid.interpolate_value(frac)  # vérifie les bornes
                    ix = frac.x * nu
                    iy = frac.y * nv
                    iz = frac.z * nw
                    i0, j0, k0 = int(math.floor(ix)), int(math.floor(iy)), int(math.floor(iz))
                    dx, dy, dz = ix - i0, iy - j0, iz - k0

                    for di, wx in ((0, 1.0 - dx), (1, dx)):
                        for dj, wy in ((0, 1.0 - dy), (1, dy)):
                            for dk, wz in ((0, 1.0 - dz), (1, dz)):
                                grid.set_value(
                                    (i0 + di) % nu,
                                    (j0 + dj) % nv,
                                    (k0 + dk) % nw,
                                    grid.get_value((i0 + di) % nu, (j0 + dj) % nv, (k0 + dk) % nw) + wx * wy * wz,
                                )
                    atom_count += 1

    if atom_count == 0:
        print(f"[Ignoré] Fichier vide : {struct_path.name}")
        return

            # 4. Convolution gaussienne exacte via FFT (espace réciproque)
    sigma = resolution / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    b_blur = 8.0 * (math.pi ** 2) * (sigma ** 2)

    f_grid = gemmi.transform_map_to_f_phi(grid, half_l=True)
    for point in f_grid:
        s2 = f_grid.calculate_1_d2(point)  # 1 / d^2
        point.value *= math.exp(-0.25 * b_blur * s2)

    smooth_grid = gemmi.transform_f_phi_grid_to_map(f_grid)




    # 5. Export CCP4 avec recalage spatial (NXSTART, NYSTART, NZSTART)
    ccp4 = gemmi.Ccp4Map()
    ccp4.grid = smooth_grid
    ccp4.update_ccp4_header()

    nxstart = int(round(box.minimum.x / spacing))
    nystart = int(round(box.minimum.y / spacing))
    nzstart = int(round(box.minimum.z / spacing))

    ccp4.set_header_i32(5, nxstart)  # NXSTART
    ccp4.set_header_i32(6, nystart)  # NYSTART
    ccp4.set_header_i32(7, nzstart)  # NZSTART

    ccp4.write_ccp4_map(str(out_path))
    print(f"[OK] {struct_path.name} ({atom_count} billes, FWHM={resolution} Å) -> {out_path.name}")


def contour_level(map_path, volume):
    """Niveau de la carte qui enferme ce volume (Å³), par exemple le volume exclu du modèle.

    Un niveau fixe n'a pas de sens : les valeurs de la carte dépendent du nombre de billes
    et du lissage. Renvoie None si le volume est inconnu.
    """
    if not volume:
        return None
    grid = gemmi.read_ccp4_map(str(map_path)).grid
    values = np.sort(np.array(grid, copy=False).ravel())[::-1]
    voxel = grid.unit_cell.volume / grid.point_count
    n = min(max(int(round(volume / voxel)), 1), values.size)
    return float(values[n - 1])


def enclosing_level(map_path, struct_path, radius=None):
    """Niveau le plus haut dont l'enveloppe contient toutes les billes entières.

    La carte est lue aux 6 points extrêmes de chaque bille (centre ± rayon selon x, y, z) :
    le niveau est la plus petite de ces valeurs. L'enveloppe suit ainsi le modèle au plus
    près sans couper de bille. radius : rayon des billes, lu dans le fichier s'il manque.
    """
    ccp4 = gemmi.read_ccp4_map(str(map_path))
    ccp4.setup(0.0)                      # positions en Å, origine de l'en-tête comprise
    grid = ccp4.grid
    if radius is None:
        radius = bead_radius(struct_path) or 0.0
    st = gemmi.read_structure(str(struct_path))
    directions = np.vstack([np.eye(3), -np.eye(3)]) * radius
    level = None
    for atom in (a for model in st for chain in model for res in chain for a in res):
        centre = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
        for d in directions:
            value = grid.interpolate_value(gemmi.Position(*(centre + d)))
            level = value if level is None else min(level, value)
    return level


def bead_radius(struct_path):
    """Rayon des billes écrit par DAMMIF/DAMMIN dans l'en-tête du modèle, ou None."""
    with open(struct_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "Dummy atom radius" in line:
                try:
                    return float(line.split()[-1])
                except ValueError:
                    return None
    return None


def volume_of_model(struct_path):
    """Volume exclu écrit par DAMMIF/DAMMIN dans l'en-tête du modèle, ou None."""
    with open(struct_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "Total excluded DAM volume" in line:
                try:
                    return float(line.split()[-1])
                except ValueError:
                    return None
    return None


def main():
    if "-M" in sys.argv or "--manual" in sys.argv:
        print(__doc__)
        sys.exit(0)

    parser = argparse.ArgumentParser(
        description="Convertit des modèles de billes DAMMIN/DAMAVER (.pdb, .cif, .mmcif) en cartes .ccp4.",
        epilog="Utilisez --manual (-M) pour afficher la documentation complète et des exemples.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Chemin vers un fichier (.pdb, .cif, .mmcif) ou un dossier en contenant",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Dossier de sortie (par défaut : même dossier que l'entrée)",
    )
    parser.add_argument(
        "-r", "--resolution",
        type=float,
        default=12.0,
        help="Largeur de lissage gaussien FWHM en Å (défaut : 12.0 Å)",
    )
    parser.add_argument(
        "-s", "--spacing",
        type=float,
        default=2.0,
        help="Pas de grille en Å (défaut : 2.0 Å)",
    )
    parser.add_argument(
        "-m", "--margin",
        type=float,
        default=25.0,
        help="Marge autour du modèle en Å (défaut : 25.0 Å)",
    )
    parser.add_argument(
        "-M", "--manual",
        action="store_true",
        help="Affiche le manuel complet et quitte",
    )

    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"Le chemin spécifié n'existe pas : {args.input}")

    if args.input.is_file():
        if args.input.suffix.lower() not in SUPPORTED_EXTS:
            parser.error(
                f"Format non supporté : {args.input.suffix} "
                f"(attendu : {', '.join(sorted(SUPPORTED_EXTS))})"
            )
        struct_files = [args.input]
        out_dir = args.output if args.output else args.input.parent
    else:
        struct_files = sorted(
            p for p in args.input.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
        )
        out_dir = args.output if args.output else args.input

    if not struct_files:
        print("Aucun fichier .pdb, .cif ou .mmcif trouvé.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    for struct_file in struct_files:
        out_file = out_dir / f"{struct_file.stem}.ccp4"
        structure_to_ccp4(
            struct_path=struct_file,
            out_path=out_file,
            resolution=args.resolution,
            spacing=args.spacing,
            margin=args.margin,
        )
        level = enclosing_level(out_file, struct_file)
        if level is not None:
            print(f"     niveau qui enveloppe toutes les billes : {level:.4g}")


if __name__ == "__main__":
    main()