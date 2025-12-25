import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits

from GR_graphlec1 import label

threshold_flux_90 = np.loadtxt('dynamic_threshold90.txt')
threshold_flux_95 = np.loadtxt('dynamic_threshold95.txt')
mapping_df = pd.read_csv('Q2.csv', sep=',')
mapping_df.columns = mapping_df.columns.str.strip()
wavelengths = mapping_df['lam_center_A'].values

th_raw = fits.getdata(r"C:\Users\b161q\PycharmProjects\PythonProject\hermesRun-20251030\hermesv2\reduced\01156039_HRF_TH_ext.fits")
wave = fits.getdata(r"C:\Users\b161q\PycharmProjects\PythonProject\hermesRun-20251030\hermesv2\reduced\01156039_HRF_TH_ext_wavelengthScale.fits")

# Orientation fix
th = th_raw.T if th_raw.shape == wave.T.shape else th_raw
n_orders = th.shape[0]

# 3. Plotting
plt.figure(figsize=(8, 6))

# --- BACKGROUND: Full ThAr Spectrum ---
# We use a very low alpha and thin lines so it doesn't distract

for o in range(n_orders):
    plt.plot(wave[o], th[o], color='gray', lw=0.5, alpha=0.8, zorder=1)

# --- FOREGROUND: Threshold Line ---
# We use zorder=2 to ensure it stays on top of the spectrum
plt.plot(wavelengths, threshold_flux_90, 'o-', color='tab:red',
         lw=3, markersize=5, label='90%', zorder=2)
plt.plot(wavelengths, threshold_flux_95, 'o-', color='tab:blue',
         lw=3, markersize=5, label='95%', zorder=2)

# --- CRITICAL: Set scaling based on Threshold ---
# We add a 20% margin above the max threshold value
y_max = np.max(threshold_flux_95) * 1.2
plt.ylim(-10, y_max)

# Formatting
plt.xticks([4000, 5000, 6000, 7000, 8000, 9000], fontsize=18)
plt.yticks(fontsize=18)
plt.xlabel('Wavelength (Å)', fontsize=20)
plt.ylabel('Flux [electrons]', fontsize=20)
plt.title('90% vs 95% dynamic threshold', fontsize=22)
plt.legend(fontsize=18, loc='upper right')
plt.xlim(4800, 5200)
plt.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("threshold_with_spectrum.png", dpi=300)
plt.show()