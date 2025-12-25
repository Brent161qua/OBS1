import numpy as np
import csv
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load measured blaze wavelengths
# -----------------------------
df_meas = pd.read_csv("Q2.csv")

order_idx = df_meas["order_idx"].values          # 0..54
lam_blaze_obs = df_meas["lam_blaze_A"].values    # Å

# Physical diffraction orders
m_phys = np.arange(40, 95)
m_orders = m_phys[order_idx]                     # shape (55,)

# -----------------------------
# Grating parameters
# -----------------------------
d = 18.98397752e-6        # groove spacing [m]
blaze_ang_deg = 69.74     # blaze angle [deg]
blaze_ang_rad = np.radians(blaze_ang_deg)

m2A = 1e10                # meters -> Angstrom

# -----------------------------
# Compute theoretical blaze wavelengths (array!)
# -----------------------------
lam_blaze_theory = np.zeros_like(m_orders, dtype=float)

for i, m in enumerate(m_orders):
    blaze_lam_m = 2.0 * d * np.sin(blaze_ang_rad) / m
    lam_blaze_theory[i] = blaze_lam_m * m2A

"""
# -----------------------------
# Save theoretical values to CSV
# -----------------------------
csvfile = "Q2_theoretical.csv"

with open(csvfile, "w", newline="") as f:
    writer = csv.writer(f, delimiter=";")
    writer.writerow(["order_idx", "order_m", "lam_blaze_theory_A"])
    for oi, mi, lam in zip(order_idx, m_orders, lam_blaze_theory):
        writer.writerow([oi, mi, lam])

print(f"Saved theoretical blaze wavelengths to {csvfile}")
"""

# -----------------------------
# Difference
# -----------------------------
delta_lam = lam_blaze_obs - lam_blaze_theory


# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(12, 5))
plt.plot(m_orders, delta_lam, "o-", linewidth=3)
plt.axhline(0.0, color="k", linestyle="--", alpha=0.6)

plt.xlabel("Order m", fontsize=18)
plt.ylabel(r"$\lambda_{\mathrm{max,obs}} - \lambda_{\mathrm{B,theory}}$  [Å]", fontsize=18)
plt.title("Difference between observed and theoretical \n blaze wavelengths", fontsize=22)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.grid(True)

plt.tight_layout()
plt.savefig("obs_theo.png", dpi=300)
plt.show()
