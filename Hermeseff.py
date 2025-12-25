import os
import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt
import pandas as pd

# Paths
path = r"C:\Users\b161q\PycharmProjects\PythonProject\hermesRun-20251030\hermesv2\reduced"
obj_file = os.path.join(path, "01156078_HRF_OBJ_ext.fits")
var_file = os.path.join(path, "01156078_HRF_OBJ_extVar.fits")

# --- INPUT PARAMETERS ---
Vmag = 6.29
exptime = 330
airmass = 1.21
EBV = 0.26
R_V = 3.1
#From hermesETC
TelescopeArea = 3.14152 * (120*120 - 39*39) / 4
FluxCal_V = 1000.0      # photons/cm2/sec/A for a 0-mag star
AtmExt_V = 0.11         # magnitude loss per airmass

def extinction_A_lambda(order_lambda, EBV, R_V=3.1):
    """
    Simple optical extinction law:
    A_lambda = A_V * (lambda / 5500)^(-1.2)
    lambda in Angstrom
    """
    A_V = R_V * EBV
    return A_V * (order_lambda / 5500.0) ** (-1.2)

def calculate_metrics_fixed():
    if not os.path.exists(obj_file) or not os.path.exists(var_file):
        print("Missing FITS files.")
        return

    with fits.open(obj_file) as hdul_flux, fits.open(var_file) as hdul_var:
        # Load the data exactly as it is in the file
        data_flux = hdul_flux[0].data
        data_var = hdul_var[0].data

        # According to your description:
        # data_flux[:, 0] would be the pixels/flux
        # data_flux[:, 1] would be the order index

        # 1. Calculate SNR for the whole array
        # SNR = Flux / sqrt(Variance)
        snr_array = data_flux / np.sqrt(data_var + 1e-10)

        # 2. Identify the Orders
        # We assume the second dimension (axis 1) contains the different orders
        num_orders = data_flux.shape[1]

        print(f"{'Order':<8} | {'Peak SNR':<10} | {'Peak Flux (e-)':<15}")
        print("-" * 40)

        # Iterate through the orders (Column 2)
        for order_idx in range(num_orders):
            # Extract the flux and SNR for this specific order column
            this_order_flux = data_flux[:, order_idx]
            this_order_snr = snr_array[:, order_idx]

            # Find the peak of the blaze for this order
            peak_flux = np.max(this_order_flux)
            peak_snr = np.max(this_order_snr)

            print(f"{order_idx:<8} | {peak_snr:<10.2f} | {peak_flux:<15.2f}")


calculate_metrics_fixed()


def calculate_efficiency():
    with fits.open(obj_file) as hdul:
        data_flux = hdul[0].data  # [Pixels, Orders]
        num_pixels, num_orders = data_flux.shape

        # --- Approximate wavelength per order (Angstrom) ---
        lambda_min = 3800.0
        lambda_max = 9000.0
        order_lambda = np.linspace(lambda_min, lambda_max, num_orders)

        # --- Intrinsic stellar flux at V ---
        intrinsic_flux_V = FluxCal_V * np.exp(-0.92104 * Vmag)

        # --- Reddening per order ---
        A_lambda = extinction_A_lambda(order_lambda, EBV, R_V)

        # --- Atmospheric extinction per order ---
        AtmExt_lambda = AtmExt_V * (order_lambda / 5500.0) ** (-1.0)

        BinSize_estimate = 0.03

        print(f"{'Order':<8} | {'Peak Flux (e-)':<15} | {'Efficiency (%)':<15}")
        print("-" * 45)

        efficiencies = []

        for i in range(num_orders):
            # Apply reddening + atmosphere to flux
            flux_after_reddening = intrinsic_flux_V * 10 ** (-0.4 * A_lambda[i])
            flux_after_atm = flux_after_reddening * 10 ** (
                -0.4 * AtmExt_lambda[i] * airmass
            )

            expected_photons = (
                flux_after_atm
                * TelescopeArea
                * exptime
                * BinSize_estimate
            )

            peak_e = np.max(data_flux[:, i])
            eff_pct = (peak_e / expected_photons) * 100

            efficiencies.append(eff_pct)

            print(f"{i:<8} | {peak_e:<15.1f} | {eff_pct:<15.2f}%")

        # --- Plot ---
        plt.figure(figsize=(10, 5))
        plt.plot(order_lambda, efficiencies, 'o-', color='forestgreen')
        plt.xlabel("Wavelength (Å)")
        plt.ylabel("System Efficiency (%)")
        plt.title("Instrument Efficiency with Reddening Applied")
        plt.grid(True, alpha=0.3)
        plt.show()

calculate_efficiency()

def plot_orders_with_titles():
    if not os.path.exists(obj_file):
        print("File not found.")
        return

    with fits.open(obj_file) as hdul:
        data_flux = hdul[0].data  # Shape [Pixels, Orders]
        num_pixels, num_orders = data_flux.shape

        # Display settings: 5 orders per page
        orders_per_fig = 5
        num_figs = int(np.ceil(num_orders / orders_per_fig))

        for fig_idx in range(num_figs):
            # Calculate the range for the current title
            start_ord = fig_idx * orders_per_fig
            end_ord = min(start_ord + orders_per_fig - 1, num_orders - 1)

            fig, axes = plt.subplots(orders_per_fig, 1, figsize=(11, 11), sharex=True)
            fig.suptitle(f"HERMES Science Frame: Flux for Orders {start_ord} to {end_ord}", fontsize=18,
                         fontweight='bold')

            for i in range(orders_per_fig):
                order_idx = start_ord + i
                ax = axes[i]

                if order_idx < num_orders:
                    flux = data_flux[:, order_idx]

                    # Plot the flux
                    ax.plot(flux, color='navy', linewidth=0.8)

                    # Add Title for the specific Order Number
                    ax.set_title(f"Order Number: {order_idx}", fontsize=16, loc='left', color='darkred')

                    ax.set_ylabel("Electrons", fontsize=16)
                    ax.tick_params(axis='y', labelsize=14)
                    ax.grid(axis='y', linestyle=':', alpha=0.6)
                else:
                    # Hide unused subplots if the total number of orders isn't a multiple of 5
                    ax.axis('off')

            axes[-1].set_xlabel("Pixel", fontsize=16)
            axes[-1].tick_params(labelsize=14)
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])  # Adjust layout to make room for the suptitle
            plt.show()


if __name__ == "__main__":
    plot_orders_with_titles()

def calculate_efficiency_and_save_csv_pandas():
    output_csv = os.path.join(r"C:\Users\b161q\PycharmProjects\PythonProject", "obs_wred_v0440per.csv")

    with fits.open(obj_file) as hdul_flux, fits.open(var_file) as hdul_var:
        data_flux = hdul_flux[0].data
        data_var = hdul_var[0].data

        num_pixels, num_orders = data_flux.shape

        # --- Wavelength model ---
        lambda_min = 3800.0
        lambda_max = 9000.0
        order_lambda = np.linspace(lambda_min, lambda_max, num_orders)

        intrinsic_flux_V = FluxCal_V * np.exp(-0.92104 * Vmag)
        A_lambda = extinction_A_lambda(order_lambda, EBV, R_V)
        AtmExt_lambda = AtmExt_V * (order_lambda / 5500.0) ** (-1.0)

        # --- SNR ---
        snr_array = data_flux / np.sqrt(data_var + 1e-10)

        # --- Expected photons (same for all orders in your current model) ---
        observed_mag = Vmag + (AtmExt_V * airmass)
        theoretical_flux_per_sec_cm2_A = FluxCal_V * np.exp(-0.92104 * observed_mag)

        BinSize_estimate = 0.03
        total_expected_photons = (
            theoretical_flux_per_sec_cm2_A
            * TelescopeArea
            * exptime
            * BinSize_estimate
        )

        # --- Build table ---
        rows = []
        for order_idx in range(num_orders):
            flux_after_reddening = intrinsic_flux_V * 10 ** (-0.4 * A_lambda[order_idx])
            flux_after_atm = flux_after_reddening * 10 ** (
                    -0.4 * AtmExt_lambda[order_idx] * airmass
            )

            expected_photons = (
                    flux_after_atm
                    * TelescopeArea
                    * exptime
                    * BinSize_estimate
            )

            peak_flux = np.max(data_flux[:, order_idx])
            peak_snr = np.max(snr_array[:, order_idx])
            efficiency = (peak_flux / expected_photons) * 100

            rows.append({
                "Order": order_idx,
                "Wavelength_A": round(order_lambda[order_idx], 1),
                "A_lambda": round(A_lambda[order_idx], 2),
                "Peak_SNR": round(peak_snr, 2),
                "Peak_Flux_e": round(peak_flux, 2),
                "Efficiency_percent": round(efficiency, 2),
            })

        df = pd.DataFrame(rows)

        # --- Save ---
        df.to_csv(output_csv, index=False)
        print(f"CSV written to: {output_csv}")
        print(df.head())

calculate_efficiency_and_save_csv_pandas()