"""Build a validated, planar, D4h-symmetrised CoPc (C32H16CoN8) geometry from a COD crystal structure.

Usage: .venv/bin/python -I ps35/make_copc_geometry.py
Reads (as data only, never executed):
  data/copc_source/2100746.cif  primary: beta-CoPc, neutron diffraction, 115 K
      Reynolds, Figgis, Kucharski, Mason, Acta Cryst. B 47 (1991) 899-904, doi:10.1107/S0108768191009230
      https://www.crystallography.net/cod/2100746.cif
  data/copc_source/7715045.cif  independent check: beta-CoPc, X-ray (Cu Ka), 120 K
      Al-Shewiki et al., Dalton Trans. 53 (2024) 3836-3854, doi:10.1039/d3dt03950a
      https://www.crystallography.net/cod/7715045.cif
Writes data/copc_geometry/copc.xyz (Co at origin, molecule in z = 0, Co-N(pyrrole) along +-x, +-y).

The primary source is neutron data, so H positions are used as refined (no C-H reset).
"""
import itertools
import os
import re
import sys
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIMARY = os.path.join(ROOT, "data", "copc_source", "2100746.cif")
SECONDARY = os.path.join(ROOT, "data", "copc_source", "7715045.cif")
OUT = os.path.join(ROOT, "data", "copc_geometry", "copc.xyz")

COV = {"H": 0.31, "C": 0.76, "N": 0.71, "Co": 1.26}  # Cordero et al. 2008 covalent radii (bond detection only)
# Symmetry operators for Hall '-P 2ybc' (P 1 21/c 1, ITA No. 14), used when the CIF carries no symop loop.
P21C_OPS = ["x,y,z", "-x,y+1/2,-z+1/2", "-x,-y,-z", "x,-y+1/2,z+1/2"]
EXPECTED = {"C": 32, "H": 16, "N": 8, "Co": 1}
LIMITS = {("C", "C"): (1.36, 1.47), ("C", "N"): (1.30, 1.40), ("C", "H"): (0.9, 1.1)}


# ---------------------------------------------------------------- CIF parsing (minimal, data only)
def _tokens(line):
    return re.findall(r"'[^']*'|\"[^\"]*\"|\S+", line)


def read_loops(path):
    """Return list of (tags, rows) for every loop_ in the CIF."""
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    loops, i = [], 0
    while i < len(lines):
        if lines[i].strip() == "loop_":
            i += 1
            tags = []
            while i < len(lines) and lines[i].strip().startswith("_"):
                tags.append(lines[i].strip().lower())
                i += 1
            vals = []
            while i < len(lines):
                s = lines[i].strip()
                if s == "loop_" or s.startswith("_") or s.startswith("data_"):
                    break
                if s and not s.startswith("#") and not s.startswith(";"):
                    vals.extend(t.strip("'\"") for t in _tokens(s))
                i += 1
            n = len(tags)
            loops.append((tags, [vals[k:k + n] for k in range(0, len(vals) - n + 1, n)]))
        else:
            i += 1
    return loops


def read_scalar(path, tag):
    for line in open(path, encoding="utf-8", errors="replace"):
        t = _tokens(line.strip())
        if t and t[0].lower() == tag and len(t) > 1:
            return t[1].strip("'\"")
    return None


def num(s):
    return float(re.sub(r"\(\d+\)$", "", s))


def parse_op(op):
    """'-x+1/2, y, -z' -> (3x3 rotation, translation) without eval."""
    rot, tr = np.zeros((3, 3)), np.zeros(3)
    for r, comp in enumerate(op.replace(" ", "").lower().split(",")):
        for sign, term in re.findall(r"([+-]?)([^+-]+)", comp):
            s = -1.0 if sign == "-" else 1.0
            if term in "xyz":
                rot[r, "xyz".index(term)] = s
            else:
                tr[r] += s * float(Fraction(term))
    return rot, tr


def read_structure(path):
    cell = [num(read_scalar(path, t)) for t in
            ("_cell_length_a", "_cell_length_b", "_cell_length_c",
             "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma")]
    atoms, ops = None, None
    for tags, rows in read_loops(path):
        if "_atom_site_fract_x" in tags:
            il, ix = tags.index("_atom_site_label"), tags.index("_atom_site_fract_x")
            it = tags.index("_atom_site_type_symbol") if "_atom_site_type_symbol" in tags else None
            atoms = []
            for r in rows:
                el = r[it] if it is not None else re.match(r"[A-Z][a-z]?", r[il]).group(0)
                if el not in COV:  # e.g. 'CO' style labels
                    el = el.capitalize()
                atoms.append((r[il], el, np.array([num(r[ix + k]) for k in range(3)])))
        for key in ("_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz"):
            if key in tags:
                ops = [r[tags.index(key)] for r in rows]
    if ops is None:
        hall = read_scalar(path, "_symmetry_space_group_name_hall") or read_scalar(path, "_space_group_name_hall")
        if hall != "-P 2ybc":
            sys.exit(f"{path}: no symop loop and unsupported Hall symbol {hall!r}")
        ops = P21C_OPS
    return cell, atoms, [parse_op(o) for o in ops], ops


def frac_to_cart_matrix(a, b, c, al, be, ga):
    al, be, ga = np.radians([al, be, ga])
    v = np.sqrt(1 - np.cos(al) ** 2 - np.cos(be) ** 2 - np.cos(ga) ** 2 + 2 * np.cos(al) * np.cos(be) * np.cos(ga))
    return np.array([[a, b * np.cos(ga), c * np.cos(be)],
                     [0, b * np.sin(ga), c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)],
                     [0, 0, c * v / np.sin(ga)]])


def bonded(e1, e2, d):
    return d < COV[e1] + COV[e2] + 0.4 and d > 0.5


# ---------------------------------------------------------------- molecule assembly
def assemble_molecule(path):
    cell, asym, ops, op_strings = read_structure(path)
    M = frac_to_cart_matrix(*cell)
    # all symmetry images within neighbouring cells, de-duplicated
    images = []
    for _, el, f in asym:
        for rot, tr in ops:
            g = rot @ f + tr
            for t in itertools.product((-1, 0, 1), repeat=3):
                images.append((el, M @ (g + np.array(t))))
    els = [e for e, _ in images]
    xyz = np.array([p for _, p in images])
    keep = []
    for i in range(len(xyz)):
        if all(np.linalg.norm(xyz[i] - xyz[j]) > 0.1 for j in keep):
            keep.append(i)
    els = [els[i] for i in keep]
    xyz = xyz[keep]
    # flood-fill from the Co nearest the origin through covalent bonds
    co = [i for i, e in enumerate(els) if e == "Co"]
    start = min(co, key=lambda i: np.linalg.norm(xyz[i]))
    mol, frontier = {start}, [start]
    while frontier:
        i = frontier.pop()
        d = np.linalg.norm(xyz - xyz[i], axis=1)
        for j in np.where(d < 2.4)[0]:
            if j not in mol and bonded(els[i], els[j], d[j]):
                mol.add(j)
                frontier.append(j)
    mol = sorted(mol)
    return [els[i] for i in mol], xyz[mol], op_strings, len(asym)


def bonds_of(els, xyz):
    out = []
    for i, j in itertools.combinations(range(len(els)), 2):
        d = np.linalg.norm(xyz[i] - xyz[j])
        if bonded(els[i], els[j], d):
            out.append((i, j, d))
    return out


def orient(els, xyz):
    """Centre on Co, best-fit plane -> z = 0, rotate Co-N(pyrrole) onto the axes. Returns coords and max |z| before flattening."""
    co = els.index("Co")
    x = xyz - xyz[co]
    _, _, vt = np.linalg.svd(x - x.mean(axis=0))
    R = vt.copy()
    if np.linalg.det(R) < 0:
        R[2] *= -1
    x = x @ R.T
    max_oop = np.abs(x[:, 2]).max()
    npyr = [i for i, e in enumerate(els) if e == "N" and np.linalg.norm(x[i]) < 2.2]
    phi = np.arctan2(x[npyr, 1], x[npyr, 0])
    theta = -np.angle(np.exp(4j * phi).sum()) / 4
    c, s = np.cos(theta), np.sin(theta)
    x = x @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    x[:, 2] = 0.0
    return x, max_oop, npyr


def d4h_ops():
    ops = []
    for k in range(4):
        c, s = np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        ops += [np.round(r), np.round(r @ np.diag([1, -1, 1]))]
    return ops


def match(els, a, b):
    """Permutation p with b[p[i]] nearest a[i] among same element; returns p and max mismatch."""
    p, worst = [], 0.0
    for i, e in enumerate(els):
        cand = [j for j, f in enumerate(els) if f == e]
        d = np.linalg.norm(b[cand] - a[i], axis=1)
        p.append(cand[int(np.argmin(d))])
        worst = max(worst, d.min())
    if len(set(p)) != len(p):
        sys.exit("symmetry matching is not one-to-one; geometry too far from D4h")
    return np.array(p), worst


def symmetrise(els, x):
    acc = np.zeros_like(x)
    worst = 0.0
    for g in d4h_ops():
        gx = x @ g.T
        p, w = match(els, x, gx)  # gx[p[i]] ~ x[i]
        worst = max(worst, w)
        acc += gx[p]
    return acc / 8, worst


def symmetry_residual(els, x):
    res = 0.0
    for g in (d4h_ops()[2], d4h_ops()[1]):  # 90 deg rotation; mirror y -> -y
        gx = x @ g.T
        p, _ = match(els, x, gx)
        res = max(res, np.abs(gx[p] - x).max())
    return res


# ---------------------------------------------------------------- report
def report(tag, els, x, npyr):
    print(f"\n== checks: {tag}")
    counts = {e: els.count(e) for e in EXPECTED}
    ok = counts == EXPECTED and len(els) == 57
    print(f"element counts {counts}, total {len(els)}  -> {'OK' if ok else 'FAIL'}")
    co = els.index("Co")
    dn = [np.linalg.norm(x[i] - x[co]) for i in npyr]
    print("Co-N(pyrrole) distances (A): " + ", ".join(f"{d:.4f}" for d in dn))
    bl = bonds_of(els, x)
    flags = []
    for pair, (lo, hi) in LIMITS.items():
        ds = [d for i, j, d in bl if tuple(sorted((els[i], els[j]))) == pair]
        print(f"bonded {pair[0]}-{pair[1]}: n={len(ds)}  range {min(ds):.4f} - {max(ds):.4f} A  (allowed {lo}-{hi})")
        flags += [f"{pair[0]}-{pair[1]} {d:.4f}" for d in ds if not lo <= d <= hi]
    print("bond flags: " + (", ".join(flags) if flags else "none"))
    dmin = min(np.linalg.norm(x[i] - x[j]) for i, j in itertools.combinations(range(len(x)), 2))
    print(f"smallest interatomic distance {dmin:.4f} A  -> {'OK' if dmin > 0.9 else 'FAIL'}")
    h = x[[i for i, e in enumerate(els) if e == "H"]]
    hh = max(np.linalg.norm(a - b) for a, b in itertools.combinations(h, 2))
    lo, hi = x.min(axis=0), x.max(axis=0)
    print(f"largest H-H distance {hh:.4f} A")
    print("bounding box (A): x [{:.3f}, {:.3f}]  y [{:.3f}, {:.3f}]  z [{:.3f}, {:.3f}]".format(
        lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
    return ok and not flags and dmin > 0.9, np.mean(dn), hh


def main():
    els, xyz, ops, nasym = assemble_molecule(PRIMARY)
    print(f"primary COD 2100746: {nasym} asymmetric-unit atoms, symops {ops}, assembled {len(els)} atoms")
    x0, max_oop, npyr = orient(els, xyz)
    print(f"largest out-of-plane deviation before flattening: {max_oop:.4f} A")
    x, worst = symmetrise(els, x0)
    rms = np.sqrt(((x - x0) ** 2).sum(axis=1).mean())
    print(f"D4h symmetrisation: RMS displacement {rms:.4f} A, max {np.linalg.norm(x - x0, axis=1).max():.4f} A "
          f"(worst image mismatch {worst:.4f} A)")
    ok, con, hh = report("final geometry (COD 2100746, symmetrised)", els, x, npyr)
    print(f"symmetry residual (90 deg rotation, mirror): {symmetry_residual(els, x):.2e} A")
    print(f"Co-N(pyrrole) in source CIF bond table: 1.916(2), 1.9150(10) A")

    # independent comparison: X-ray structure COD 7715045 (H riding, not reset; used for Co-N and extent only)
    e2, xyz2, _, _ = assemble_molecule(SECONDARY)
    x2, oop2, np2 = orient(e2, xyz2)
    x2s, _ = symmetrise(e2, x2)
    print(f"\ncomparison COD 7715045 (X-ray, 120 K): {len(e2)} atoms, max out-of-plane {oop2:.4f} A")
    _, con2, hh2 = report("comparison COD 7715045 (symmetrised, X-ray H as deposited)", e2, x2s, np2)
    heavy = lambda e, p: max(np.linalg.norm(a - b) for a, b in itertools.combinations(
        p[[i for i, f in enumerate(e) if f != "H"]], 2))
    print(f"\ncomparison: mean Co-N {con:.4f} vs {con2:.4f} A (diff {con - con2:+.4f}); "
          f"max H-H {hh:.3f} vs {hh2:.3f} A (X-ray H short); "
          f"max heavy-atom span {heavy(els, x):.3f} vs {heavy(e2, x2s):.3f} A")

    if not ok:
        sys.exit("CHECKS FAILED - output not written")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    order = sorted(range(len(els)), key=lambda i: (["Co", "N", "C", "H"].index(els[i]), i))
    comment = ("CoPc C32H16CoN8 from COD 2100746 (beta-CoPc, neutron 115 K; Reynolds et al. Acta Cryst B47 899 1991 "
               "doi:10.1107/S0108768191009230) https://www.crystallography.net/cod/2100746.cif ; "
               "P21/c symmetry applied, one molecule assembled, Co at origin, flattened to z=0, Co-N(pyrrole) on +-x/+-y, "
               "D4h-symmetrised; neutron H positions kept (no C-H reset)")
    with open(OUT, "w") as fh:
        fh.write(f"{len(els)}\n{comment}\n")
        for i in order:
            fh.write(f"{els[i]:<2} {x[i, 0]:12.6f} {x[i, 1]:12.6f} {x[i, 2]:12.6f}\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
