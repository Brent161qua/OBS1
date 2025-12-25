import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
import pandas as pd
import os
import glob

# -----------------------------
# 1. LOAD FITS WAVELENGTH SCALE
# -----------------------------
project_root = r"C:\Users\b161q\PycharmProjects\PythonProject"
base_path = os.path.join(project_root, r"hermesRun-20251030\hermesv2\reduced")

th_raw = fits.getdata(os.path.join(base_path, "01156039_HRF_TH_ext.fits"))
wave_raw = fits.getdata(os.path.join(base_path, "01156039_HRF_TH_ext_wavelengthScale.fits"))

# Apply your transposition logic to ensure shapes match (Pixels, Orders)
if wave_raw.shape == th_raw.shape:
    wave_use = wave_raw
elif wave_raw.shape == th_raw.T.shape:
    print("Transposing wavelength array to match flux orientation.")
    wave_use = wave_raw.T
else:
    raise ValueError(f"Shape mismatch: flux={th_raw.shape}, wavelength={wave_raw.shape}")

# Find the center wavelength for every order (using the blaze peak)
# This creates a 1D array where index 'i' is the wavelength of order 'i'
num_pixels, num_orders = th_raw.shape
order_center_wavelengths = []

for o in range(num_orders):
    # Find pixel with max flux in this order
    peak_pixel_idx = np.argmax(th_raw[:, o])
    # Get wavelength at that pixel for this order
    order_center_wavelengths.append(wave_use[peak_pixel_idx, o])

order_wav_map = np.array(order_center_wavelengths)

# -----------------------------
# 2. THEORETICAL DATA SETUP
# -----------------------------
theo_data = {
    "HD206826": {
        'wav': [3800, 4400, 5500, 6400, 7900, 8800],
        'snr': [251.8, 415.0, 486.2, 407.3, 331.8, 257.0],
        'eff': [4.7, 9.0, 16.8, 14.9, 12.5, 9.6]
    },
    "cygob212": {
        'wav': [3800, 4400, 5500, 6400, 7900, 8800],
        'snr': [0.4, 4.6, 39.4, 66.8, 139.1, 307.1],
        'eff': [0.1, 0.7, 16.8, 54.5, 283.1, 1733.9]
    },
    "v0440per": {
        'wav': [3800, 4400, 5500, 6400, 7900, 8800],
        'snr': [123.5, 200.6, 221.0, 179.2, 139.2, 101.4],
        'eff': [5.4, 10.1, 16.5, 13.7, 10.6, 7.3]
    }
}

target_names = ["HD206826", "cygob212", "v0440per"]

# -----------------------------
# 3. GENERATE 6-PLOT GRID
# -----------------------------
fig, axes = plt.subplots(2, 3, figsize=(20, 12))

for i, target in enumerate(target_names):
    ax_eff = axes[0, i]
    ax_snr = axes[1, i]
    theo = theo_data[target]

    # Plot Theoretical benchmarks
    ax_eff.plot(theo['wav'], theo['eff'], 'r--', marker='o', label='Theoretical (ETC)', linewidth=4)
    ax_snr.plot(theo['wav'], theo['snr'], 'r--', marker='o', label='Theoretical (ETC)', linewidth=4)

    # Load observed CSV data
    obs_file = os.path.join(project_root, f"obs_wred_{target}.csv")
    if os.path.exists(obs_file):
        df_obs = pd.read_csv(obs_file)

        # Extract wavelengths by indexing our FITS map using the 'Order' column
        obs_orders = df_obs['Order'].astype(int).values
        # Filter to ensure we don't index outside the 55 orders
        valid = (obs_orders >= 0) & (obs_orders < len(order_wav_map))

        corrected_wavs = order_wav_map[obs_orders[valid]]
        eff_vals = df_obs['Efficiency_percent'].values[valid]
        snr_vals = df_obs['Peak_SNR'].values[valid]

        # Plot Observational data
        ax_eff.plot(corrected_wavs, eff_vals, 'b-', label='Observed', linewidth=4)
        ax_snr.plot(corrected_wavs, snr_vals, 'b-', label='Observed', linewidth=4)
        title_str = target
    else:
        title_str = f"{target} (CSV not found)"

    # Formatting
    ax_eff.set_title(fr"Efficiency comparison" + f"\n{title_str}", fontsize=22)
    ax_eff.set_ylabel("Efficiency (%)", fontsize=20)
    ax_eff.grid(True, linestyle=':', alpha=0.6)
    ax_eff.legend(fontsize=18)
    ax_eff.tick_params(labelsize=16)
    if target == "cygob212": ax_eff.set_yscale('log')

    ax_snr.set_title(fr"SNR comparison" + f"\n{title_str}", fontsize=22)
    ax_snr.set_ylabel("SNR", fontsize=20)
    ax_snr.set_xlabel(r"Wavelength (A)", fontsize=20)
    ax_snr.grid(True, linestyle=':', alpha=0.6)
    ax_snr.tick_params(labelsize=16)
    ax_snr.legend(fontsize=18)

plt.tight_layout()
plt.savefig("eff.png", dpi=300)
plt.show()