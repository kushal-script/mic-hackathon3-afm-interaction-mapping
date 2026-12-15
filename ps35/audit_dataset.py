"""Audit the CoPc/Au(111) HDF5: metadata, noise, signal ranges, footprint, energy scales.

Usage: python -I ps35/audit_dataset.py <path-to-h5>
Read-only. The spring constant is read from the file attribute `spring_constant`
(2080 N/m in the reference dataset); every energy printed scales linearly with it.
"""
import sys

import h5py
import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator

EV = 1.602176634e-19


def sader_jarvis_u(z_a, df_hz, f0, amp_a, k):
    """Sader-Jarvis potential (eV) on a uniform z grid (angstrom), integrating to the top of the grid."""
    z = z_a * 1e-10
    a = amp_a * 1e-10
    om = df_hz / f0
    h = z[1] - z[0]
    n = len(z)
    u = np.zeros(n)
    for i in range(n - 1):
        t = z[i + 1:] - z[i]
        w = t + (np.sqrt(a) / 4.0) * np.sqrt(t / np.pi) + a ** 1.5 / np.sqrt(2.0 * t)
        body = np.trapezoid(om[i + 1:] * w, dx=h) if len(t) > 1 else 0.0  # [z_i + h, top]
        # first cell [z_i, z_i + h]: the 1/sqrt singularity is integrable; integrate the weight analytically
        w_first = h * h / 2 + (np.sqrt(a) / 4) * (2 / 3) * h ** 1.5 / np.sqrt(np.pi) + a ** 1.5 * np.sqrt(2 * h)
        u[i] = 2 * k * (body + 0.5 * (om[i] + om[i + 1]) * w_first)
    return u / EV


def main(path):
    with h5py.File(path, "r") as h:
        print("=== ROOT ATTRS ===")
        for key, val in h.attrs.items():
            print(f"  {key} = {val!r}")
        print("=== DATASETS ===")

        def walk(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  /{name} shape={obj.shape} dtype={obj.dtype} chunks={obj.chunks} comp={obj.compression}")
                for key, val in obj.attrs.items():
                    print(f"      @{key} = {val!r}")
            else:
                for key, val in obj.attrs.items():
                    print(f"  /{name} @{key} = {val!r}")

        h.visititems(walk)
        x, y, z = h["x"][...], h["y"][...], h["z"][...]
        df = h["FrequencyShift"][...]
        cur = h["Current"][...]
        nz_df, ns_df = h["Noise/FrequencyShift/zMeasured"][...], h["Noise/FrequencyShift/sigmaMeasured"][...]
        nz_i, ns_i = h["Noise/Current/zMeasured"][...], h["Noise/Current/sigmaMeasured"][...]
        f0 = float(h.attrs["resonance_frequency"])
        amp_a = float(h.attrs["oscillation_amplitude"]) / 100.0
        k = float(h.attrs["spring_constant"])

    print(f"\naxes: x {x[0]}..{x[-1]} ({len(x)}), y {y[0]}..{y[-1]} ({len(y)}), z {z[0]}..{z[-1]} ({len(z)})")
    print(f"f0={f0} Hz, A={amp_a} A; nonfinite: df={np.sum(~np.isfinite(df))}, I={np.sum(~np.isfinite(cur))}")
    print("\n=== NOISE PROFILES ===")
    print("  df  z:", np.round(nz_df, 2).tolist())
    print("  df  sigma (Hz):", np.round(ns_df, 4).tolist())
    print("  I   z:", np.round(nz_i, 2).tolist())
    print("  I   sigma (nA):", [float(f"{v:.3g}") for v in ns_i])
    sig_df = PchipInterpolator(nz_df, ns_df, extrapolate=False)
    sig_i = PchipInterpolator(nz_i, ns_i, extrapolate=False)

    def sigma(f, zz, zs, ss):
        return float(np.clip(f(np.clip(zz, zs[0], zs[-1])), 0, None)) if True else 0.0

    print("\n=== PER-HEIGHT STATISTICS (over the 200x200 frame) ===")
    print("  z(A) | df min / mean / max (Hz) | lateral std | sigma_df | I min / median / max (nA) | sigma_I | frac |I|>3sigma")
    for zz in [0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20, 25, 30]:
        i = int(np.argmin(np.abs(z - zz)))
        d, c = df[:, :, i], cur[:, :, i]
        sd, si = sigma(sig_df, zz, nz_df, ns_df), sigma(sig_i, zz, nz_i, ns_i)
        frac = float(np.mean(np.abs(c) > 3 * si)) if si > 0 else float("nan")
        print(f"  {zz:5.2f} | {d.min():8.3f} {d.mean():8.3f} {d.max():8.3f} | {d.std():7.3f} | {sd:6.3f} |"
              f" {c.min():.3e} {np.median(c):.3e} {c.max():.3e} | {si:.2e} | {frac:.2f}")

    def coarse(a2d, label, fmt):
        print(f"\n--- {label}: 20x20 block means (rows = y increasing downward, cols = x) ---")
        blocks = a2d.reshape(20, 10, 20, 10).mean(axis=(1, 3))
        for row in blocks:
            print("  " + " ".join(fmt.format(v) for v in row))

    for zz in (0.0, 1.0, 3.0):
        i = int(np.argmin(np.abs(z - zz)))
        coarse(df[:, :, i], f"df (Hz) at z={zz}", "{:6.1f}")
    coarse(np.log10(np.abs(cur[:, :, 0]) + 1e-9), "log10|I/nA| at z=0", "{:6.2f}")

    print("\n=== SUBSTRATE REFERENCE vs MOLECULE ===")
    c = 10
    corners = {"y0x0": df[:c, :c], "y0x1": df[:c, -c:], "y1x0": df[-c:, :c], "y1x1": df[-c:, -c:]}
    corner_curves = {k: v.mean(axis=(0, 1)) for k, v in corners.items()}
    sub = np.mean(list(corner_curves.values()), axis=0)
    iy, ix = np.unravel_index(np.argmax(np.abs(cur[:, :, 0])), cur[:, :, 0].shape)
    print(f"  max |I| at z=0 is at x={x[ix]:.1f}, y={y[iy]:.1f}")
    jy, jx = np.unravel_index(np.argmin(df[:, :, 0]), df[:, :, 0].shape)
    ky, kx = np.unravel_index(np.argmax(df[:, :, 0]), df[:, :, 0].shape)
    print(f"  min df at z=0 at x={x[jx]:.1f}, y={y[jy]:.1f}; max df at z=0 at x={x[kx]:.1f}, y={y[ky]:.1f}")
    sites = {"frame centre": (100, 100), "max-current site": (iy, ix), "min-df site": (jy, jx), "max-df site": (ky, kx)}
    print("  z(A) | 4 corner curves (Hz) | corner mean | " + " | ".join(sites))
    for zz in [0, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30]:
        i = int(np.argmin(np.abs(z - zz)))
        cc = " ".join(f"{v[i]:8.3f}" for v in corner_curves.values())
        ss = " | ".join(f"{df[a, b, i] - sub[i]:+9.3f}" for a, b in sites.values())
        print(f"  {zz:5.1f} | {cc} | {sub[i]:8.3f} | (site minus corner) {ss}")

    print(f"\n=== SADER-JARVIS ENERGY SCALES (k = {k} N/m from file, A = {amp_a} A) ===")
    step = 5  # 0.05 A grid is ample for a scale estimate
    zc = z[::step]
    u_sub = sader_jarvis_u(zc, sub[::step], f0, amp_a, k)
    print(f"  substrate corner mean: U(z=0) = {u_sub[0] * 1e3:.1f} meV, U min = {u_sub.min() * 1e3:.1f} meV at z={zc[np.argmin(u_sub)]:.2f}")
    for name, (a, b) in sites.items():
        col = df[a, b, ::step]
        u_tot = sader_jarvis_u(zc, col, f0, amp_a, k)
        u_dif = sader_jarvis_u(zc, col - sub[::step], f0, amp_a, k)
        print(f"  {name:17s}: total U min {u_tot.min() * 1e3:8.1f} meV at z={zc[np.argmin(u_tot)]:.2f};"
              f" (site-substrate) U min {u_dif.min() * 1e3:8.1f} meV at z={zc[np.argmin(u_dif)]:.2f}, U(0)={u_dif[0] * 1e3:.1f}")
    a, b = sites["min-df site"]
    print("  truncation sensitivity of (site-substrate) U at the min-df site, integrating only up to z_max:")
    for zmax in (30, 20, 15, 10, 7.5, 5):
        m = zc <= zmax
        u = sader_jarvis_u(zc[m], df[a, b, ::step][m] - sub[::step][m], f0, amp_a, k)
        print(f"    z_max={zmax:5.1f} A: U min = {u.min() * 1e3:8.2f} meV, U(z=0) = {u[0] * 1e3:8.2f} meV")
    print("  truncation sensitivity of the TOTAL substrate U(z=0):")
    for zmax in (30, 20, 15, 10):
        m = zc <= zmax
        print(f"    z_max={zmax:5.1f} A: U(0) = {sader_jarvis_u(zc[m], sub[::step][m], f0, amp_a, k)[0] * 1e3:8.2f} meV")

    print("\n=== HOW SPARSELY CAN WE SAMPLE? (reconstruct from a subset, compare with the full clean data) ===")
    print("  lateral: keep every n-th pixel of an XY slice, cubic-interpolate back; RMSE in Hz (sigma_df for scale)")
    for zz in (0.0, 0.5, 1.0, 2.0, 4.0):
        i = int(np.argmin(np.abs(z - zz)))
        sl = df[:, :, i]
        out = []
        for n in (2, 4, 5, 8, 10, 20):
            idx = np.unique(np.r_[np.arange(0, 200, n), 199])
            f = RegularGridInterpolator((y[idx], x[idx]), sl[np.ix_(idx, idx)], method="cubic")
            yy, xx = np.meshgrid(y, x, indexing="ij")
            rec = f(np.stack([yy.ravel(), xx.ravel()], axis=1)).reshape(200, 200)
            out.append(f"n={n}: {np.sqrt(np.mean((rec - sl) ** 2)):.3f}")
        print(f"    z={zz:4.1f} (sigma_df={sigma(sig_df, zz, nz_df, ns_df):.3f}, slice std={sl.std():.2f}): " + "  ".join(out))
    print("  vertical: keep N samples of a column (uniform in z vs exponentially clustered near z=0), PCHIP back; max |err| Hz")
    for name, (a, b) in sites.items():
        col = df[a, b, :]
        out = []
        for n in (25, 50, 100, 200):
            iu = np.unique(np.round(np.linspace(0, len(z) - 1, n)).astype(int))
            ie = np.unique(np.round((len(z) - 1) * (np.expm1(np.linspace(0, 5, n)) / np.expm1(5))).astype(int))
            eu = np.max(np.abs(PchipInterpolator(z[iu], col[iu])(z) - col))
            ee = np.max(np.abs(PchipInterpolator(z[ie], col[ie])(z) - col))
            out.append(f"N={n}: uni {eu:.3f} / exp {ee:.3f}")
        print(f"    {name:17s}: " + "  ".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
