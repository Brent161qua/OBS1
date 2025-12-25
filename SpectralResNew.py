import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.signal import find_peaks
from scipy.optimize import curve_fit

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
TH_FILE   = r"C:\Users\b161q\PycharmProjects\PythonProject\hermesRun-20251030\hermesv2\reduced\01156039_HRF_TH_ext.fits"
WAVE_FILE = r"C:\Users\b161q\PycharmProjects\PythonProject\hermesRun-20251030\hermesv2\reduced\01156039_HRF_TH_ext_wavelengthScale.fits"

th_raw = fits.getdata(TH_FILE)
wave   = fits.getdata(WAVE_FILE)

# Fix orientation mismatch
if th_raw.shape == wave.T.shape:
    th = th_raw.T
else:
    th = th_raw

n_orders, n_pix = th.shape
print(f"Final shapes → TH: {th.shape}, Wave: {wave.shape}")

#Gaussian fit------------------------------------------------------------
def gaussian(x, amp, mu, sigma, cont):
    return amp * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) + cont

# ------------------------------------------------------------
# 4. Main Processing Loop
# ------------------------------------------------------------
dispersion_map = np.gradient(wave, axis=1)

# We will store all results here and split them later
all_results = []

print("Starting fit loop...")

for order_idx in range(n_orders):
    flux_data = th[order_idx]
    wave_data = wave[order_idx]
    disp_data = dispersion_map[order_idx]

    #Find peaks with dynamic noise threshold
    peaks, _ = find_peaks(flux_data, height=np.percentile(flux_data, 90), distance=10)
    """
    # Verify threshold
    threshold = np.percentile(flux_data, 90)
    print(threshold)
    """
    for p in peaks:
        #Window setup, 3*expected FWHM
        win_size = 10
        if p < win_size or p > n_pix - win_size:
            continue

        x_window = np.arange(p - win_size, p + win_size)
        y_window = flux_data[x_window]

        # Initial Guesses
        p0 = [flux_data[p], p, 2.5, np.median(y_window)]

        try:
            popt, pcov = curve_fit(gaussian, x_window, y_window, p0=p0, maxfev=2000)
            amp_fit, mu_fit, sigma_fit, cont_fit = popt

            # --- FIX 1: Enforce Absolute Value for Sigma ---
            sigma_fit = np.abs(sigma_fit)

            # Validation: Reject bad fits
            if not (p - win_size < mu_fit < p + win_size) or sigma_fit <= 0.5 or sigma_fit > 10:
                continue

            # --- Calculations ---
            fwhm_pix = 2.355 * sigma_fit
            local_dispersion = np.abs(disp_data[p])
            fwhm_lambda = fwhm_pix * local_dispersion
            perr = np.sqrt(np.diag(pcov))
            sigma_fit_error = perr[2]
            fwhm_error = 2.355 * sigma_fit_error

            # Wavelength at center
            line_lambda = wave_data[p]

            # Resolution
            resolution = line_lambda / fwhm_lambda

            all_results.append([order_idx, mu_fit, line_lambda, fwhm_pix, resolution, fwhm_error])

            """
            if p == peaks[0]:  # Just check the first peak found
                plt.plot(x_window, y_window, 'ko', label='Data')
                plt.plot(x_window, gaussian(x_window, *popt), 'r-', label='Fit')
                plt.title(f"Fit verification of win_size for Order {order_idx}")
                plt.legend()
                plt.show()
            """
        except (RuntimeError, ValueError):
            continue

# Convert to numpy array
results = np.array(all_results)

# ------------------------------------------------------------
# 5. Separation of HRF and LRF
# ------------------------------------------------------------
if len(results) == 0:
    print("No valid lines found.")
else:

    # Boolean Masks
    mask_hrf = (results[:, 3] >= 1.80) & (results[:, 3] < 2.75)
    mask_lrf = (results[:, 3] >= 2.75) & (results[:, 3] < 4.5)

    hrf_data = results[mask_hrf]
    lrf_data = results[mask_lrf]

    # --- Print Report ---
    print("\n" + "=" * 50)
    print("ANALYSIS REPORT")
    print("=" * 50)

    # Report HRF
    if len(hrf_data) > 0:
        print(f"\n[High Resolution Fiber (HRF) Candidates]")
        print(f"  > Count: {len(hrf_data)} lines")
        print(f"  > Mean FWHM (Sampling): {np.mean(hrf_data[:, 3]):.3f} pixels")
        print(f"  > Average Fit Precision: ± {np.mean(hrf_data[:,5]):.4f} pixels")
        print(f"  > Mean Resolution (R): {int(np.mean(hrf_data[:, 4]))}")
        print(f"  > Std Dev R: {int(np.std(hrf_data[:, 4]))}")

    else:
        print("\n[High Resolution Fiber (HRF)]")
        print("  > None detected.")

    # Report LRF
    if len(lrf_data) > 0:
        print(f"\n[Low Resolution Fiber (LRF) Candidates]")
        print(f"  > Count: {len(lrf_data)} lines")
        print(f"  > Mean FWHM (Sampling): {np.mean(lrf_data[:, 3]):.3f} pixels")
        print(f"  > Average Fit Precision: ± {np.mean(lrf_data[:, 5]):.4f} pixels")
        print(f"  > Mean Resolution (R): {int(np.mean(lrf_data[:, 4]))}")
        print(f"  > Std Dev R: {int(np.std(lrf_data[:, 4]))}")
    else:
        print("\n[Low Resolution Fiber (LRF)]")
        print("  > None detected.")

    print("=" * 50)

    # ------------------------------------------------------------
    # 6. Visualization
    # ------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: Histogram showing the two populations
    ax1.hist(results[:, 3], bins=60, range=(1, 8), color='black', alpha=0.3, label='Non-classified Data')
    if len(hrf_data) > 0:
        ax1.hist(hrf_data[:, 3], bins=60, range=(1, 8), color='blue', alpha=0.7, label='HRF')
    if len(lrf_data) > 0:
        ax1.hist(lrf_data[:, 3], bins=60, range=(1, 8), color='red', alpha=0.7, label='LRF')

    ax1.set_title("Classification histogram", fontsize=18)
    ax1.set_xlabel("FWHM (Pixels)", fontsize=16)
    ax1.set_ylabel("Count", fontsize=16)
    ax1.tick_params(axis='both', which='major', labelsize=14)
    ax1.legend(fontsize=14)
    ax1.grid(alpha=0.3)

    # Plot 2: Resolution vs Wavelength (Overlaid)
    mean_res_hrf = int(np.mean(hrf_data[:, 4]))
    mean_res_lrf = int(np.mean(lrf_data[:, 4]))

    if len(hrf_data) > 0:
        ax2.scatter(hrf_data[:, 2], hrf_data[:, 4], color='blue', s=10, alpha=0.6, label='HRF')
        # Add HRF Mean Line
        ax2.axhline(mean_res_hrf, color='blue', linestyle='--', linewidth=2,
                    label=f'R={mean_res_hrf}')

    if len(lrf_data) > 0:
        ax2.scatter(lrf_data[:, 2], lrf_data[:, 4], color='red', s=10, alpha=0.6, label='LRF')
        # Add LRF Mean Line
        ax2.axhline(mean_res_lrf, color='red', linestyle='--', linewidth=2,
                    label=f'R={mean_res_lrf}')

    # 3. Formatting
    ax2.set_title("Spectral Resolution", fontsize=18)
    ax2.set_xlabel("Wavelength (Angstrom)", fontsize=16)
    ax2.set_ylabel("Resolution (R)", fontsize=16)
    ax2.tick_params(axis='both', which='major', labelsize=14)

    # Place legend - usually 'best' or 'upper right' works well for resolution plots
    ax2.legend(fontsize=14, loc='best')
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("SpectralResolution.png")
    plt.show()