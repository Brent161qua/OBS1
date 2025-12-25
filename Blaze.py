import numpy as np
import matplotlib.pyplot as plt
import astropy.io.fits as pf
import os
import csv

# -----------------------------
# File paths
# -----------------------------
night = "20251030"
base_path = rf"C:\Users\b161q\PycharmProjects\PythonProject\hermesRun-{night}\hermesv2\reduced"

ff_file = os.path.join(base_path, "01156019_HRF_FF_ext.fits")
wl_file = os.path.join(base_path, "01156039_HRF_TH_ext_wavelengthScale.fits")

# -----------------------------
# Load data
# -----------------------------
flat = pf.getdata(ff_file)       # (4608, 55)
wl = pf.getdata(wl_file)         # should be same shape or transposed

print("Flat shape:", flat.shape)
print("Wavelength shape:", wl.shape)

# -----------------------------
# Ensure wavelength array lines up
# -----------------------------
if wl.shape == flat.shape:
    wl_use = wl
elif wl.shape == flat.T.shape:
    print("Transposing wavelength array to match flat-field orientation.")
    wl_use = wl.T
else:
    raise ValueError(f"Shape mismatch: flat={flat.shape}, wavelength={wl.shape}")

# -----------------------------
# Plot all 55 orders in wavelength
# -----------------------------
plt.figure(figsize=(14, 8))

n_pixels, n_orders = flat.shape

for order in range(n_orders):
    plt.plot(wl_use[:, order], flat[:, order], alpha=0.6, linewidth=0.7)

plt.xlabel("Wavelength (Angstrom)")
plt.ylabel("Flat-field Flux [electrons]")
plt.title("All 55 Orders in Wavelength Scale")
plt.grid(True)

plt.show()

# Order ranges
ranges = [
    (0, 18),    # 18 orders
    (18, 36),   # 18 orders
    (36, 55)    # 19 orders
]

fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)

for ax, (start, end) in zip(axes, ranges):
    for order in range(start, end):
        ax.plot(wl_use[:, order], flat[:, order], linewidth=4, alpha=0.7)

    ax.set_title(f"Orders {start}–{end-1}",fontsize=24)
    ax.set_ylabel("Flux [e-]", fontsize=22)
    ax.tick_params(axis='both', which='major', labelsize=20)
    ax.grid(True)

axes[-1].set_xlabel("Wavelength (Angstrom)",fontsize=22)

plt.tight_layout()
plt.savefig("Q1.png", dpi=300)
plt.show()

order_limits = []

for order in range(n_orders):
    wl_order = wl_use[:, order]

    # mask bad values if any exist
    good = np.isfinite(wl_order)

    wl_min = wl_order[good].min()
    wl_max = wl_order[good].max()

    order_limits.append((order, wl_min, wl_max))

"""
# Print table
for order, wmin, wmax in order_limits:
    print(f"Order {order:2d}:  {wmin:.2f} Å  –  {wmax:.2f} Å")

with open("Q1.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["order", "wavelength_min", "wavelength_max"])

    for order, wmin, wmax in order_limits:
        writer.writerow([order, wmin, wmax])
"""


n_pixels, n_orders = wl_use.shape
assert n_orders == 55, "Expect 55 extracted orders (0..54)."

# physical diffraction orders mapping:
m_phys = np.arange(40, 95)


d = 18.98397752e-6

# utility: convert Angstrom -> meters
A2m = 1e-10

results = []
for order_idx in range(n_orders):
    m = m_phys[order_idx]

    wl_order = wl_use[:, order_idx].astype(float)   # Angstrom
    f_order  = flat[:, order_idx].astype(float)


    # mask valid pixels (finite wl and finite positive flux)
    good = np.isfinite(wl_order) & np.isfinite(f_order) & (f_order > 0.0)

    #Blaze wavelength
    imax = np.nanargmax(f_order[good])  # index within good pixels
    lam_blaze_A = wl_order[good][imax]
    lam_blaze_m = lam_blaze_A * A2m
    if good.sum() == 0:
        results.append({
            "order_idx": order_idx,
            "m": m,
            "lam_center_A": np.nan,
            "theta_center_deg": np.nan,
            "lam_min_A": np.nan,
            "lam_max_A": np.nan,
            "lam_blaze_A": np.nan,
            "theta_min_deg": np.nan,
            "theta_max_deg": np.nan,
            "valid_center": False
        })
        continue

    # flux-weighted central wavelength (Angstrom)
    lam_center_A = np.sum(wl_order[good] * f_order[good]) / np.sum(f_order[good])
    lam_center_m = lam_center_A * A2m

    lam_min_A = np.nanmin(wl_order[good])
    lam_max_A = np.nanmax(wl_order[good])
    lam_min_m = lam_min_A * A2m
    lam_max_m = lam_max_A * A2m

    # compute arcsin argument and handle domain
    arg_center = (m * lam_center_m) / (2.0 * d)
    arg_min = (m * lam_min_m) / (2.0 * d)
    arg_max = (m * lam_max_m) / (2.0 * d)

    def safe_arcsin_deg(x):
        # returns (theta_deg, valid_bool)
        if np.isnan(x) or np.abs(x) > 1.0:
            return (np.nan, False)
        return (np.degrees(np.arcsin(x)), True)

    theta_center_deg, v_center = safe_arcsin_deg(arg_center)
    theta_min_deg, v_min = safe_arcsin_deg(arg_min)
    theta_max_deg, v_max = safe_arcsin_deg(arg_max)

    results.append({
        "order_idx": order_idx,
        "m": m,
        "lam_center_A": lam_center_A,
        "theta_center_deg": theta_center_deg,
        "lam_min_A": lam_min_A,
        "lam_max_A": lam_max_A,
        "lam_blaze_A": lam_blaze_A,
        "theta_min_deg": theta_min_deg,
        "theta_max_deg": theta_max_deg,
        "valid_center": v_center,
        "valid_range": (v_min or v_max)
    })

# Print nicely
print(f"{'ord':>3s} {'m':>3s} {'lam_min(Å)':>12s} {'lam_center(Å)':>14s} {'lam_max(Å)':>12s} {'lam_blaze(Å)':>12s}"
      f"{'theta_center(°)':>16s} {'theta_min(°)':>12s} {'theta_max(°)':>12s}")
for r in results:
    print(f"{r['order_idx']:3d} {r['m']:3d} {r['lam_min_A']:12.2f} {r['lam_center_A']:14.2f} "
          f"{r['lam_max_A']:12.2f} {r['lam_blaze_A']:14.2f} {np.nan_to_num(r['theta_center_deg'], nan=np.nan):16.3f} "
          f"{np.nan_to_num(r['theta_min_deg'], nan=np.nan):12.3f} {np.nan_to_num(r['theta_max_deg'], nan=np.nan):12.3f}")

"""
# Save CSV
csvfile = "Q2.csv"
with open(csvfile, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["order_idx","m","lam_min_A","lam_center_A","lam_max_A",
                     "lam_blaze_A", "theta_center_deg","theta_min_deg","theta_max_deg",
                     "valid_center","valid_range"])
    for r in results:
        writer.writerow([r['order_idx'], r['m'],
                         r['lam_min_A'], r['lam_center_A'], r['lam_max_A'], r['lam_blaze_A'],
                         r['theta_center_deg'], r['theta_min_deg'], r['theta_max_deg'],
                         r['valid_center'], r['valid_range']])
print("Saved CSV ->", csvfile)
"""

# Plot: theta_center per extracted order
orders = [r['order_idx'] for r in results]
theta_centers = [r['theta_center_deg'] for r in results]

plt.figure(figsize=(10, 4))
plt.plot(
    orders,
    theta_centers,
    marker='o',
    linestyle='-',
    label=r'$\theta_{\mathrm{center}}$',
    linewidth=3,
)

plt.xlabel('Order', fontsize=16)
plt.ylabel(r'Blaze angle $\theta_{\mathrm{B}}$ (degrees)', fontsize=16)
plt.title('Observed blaze angle per order', fontsize=18)
plt.tick_params(axis='both', which='major', labelsize=14)

plt.grid(True)
plt.tight_layout()
plt.savefig("blaze_obs.png", dpi=300)
plt.show()