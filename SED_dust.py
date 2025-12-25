import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

df = pd.read_csv("SED_intrinsic.csv")
wavelength_m = df['wavelength_m']
frequency_Hz = df['freq_Hz']
flux_Jy = df['flux_dered_Jy']
flux_err_Jy = df['flux_err_Jy']

h = 6.626e-34    #Planck constant (J*s)
c = 2.998e8      #m/s
kB = 1.381e-23   #Boltzmann constant (J/K)

# 2. Define the Blackbody Function (in Janskys)
def blackbody_flux(lam, T, scale):
    """
    lam: wavelength in meters
    T: temperature in K
    scale: normalization factor
    """
    exponent = (h * c) / (lam * kB * T)
    exponent = np.clip(exponent, None, 700)

    B_lam = (2 * h * c**2 / lam**5) / (np.exp(exponent) - 1)

    # Convert from W m^-3 sr^-1 to Jy
    # F_lambda -> F_nu: F_nu = F_lambda * (lambda^2 / c)
    F_nu = B_lam * lam**2 / c

    return scale * F_nu * 1e26  # Jy

# Use a mask to only fit the dust (lambda > 2.5 microns)
mask_dust = df['wavelength_m'] > 5e-6
nu_dust = df['freq_Hz'][mask_dust].values
lam_dust = df['wavelength_m'][mask_dust].values
f_dust = df['flux_dered_Jy'][mask_dust].values
err_dust = df['flux_err_Jy'][mask_dust].values

sort_idx = np.argsort(lam_dust)
lam_dust = lam_dust[sort_idx]
f_dust = f_dust[sort_idx]
err_dust = err_dust[sort_idx]

# Initial guesses
#from simbad
pc_to_cm = 3.085677581e18
parallax_mas = 0.0290
parallax_err_mas = 0.0303
parallax_arcsec = parallax_mas * 1e-3
parallax_err_arcsec = parallax_err_mas * 1e-3
d_pc = 1.0 / parallax_arcsec

d_err_pc = parallax_err_arcsec / parallax_arcsec**2
print(d_pc)
print(d_err_pc)
d_cm = d_pc * pc_to_cm
d_err_cm = d_err_pc * pc_to_cm
scaling_factor = 2.15e-21
T_dust = 6179 * np.sqrt(np.sqrt(scaling_factor*d_pc)/2*d_pc)        # K
print(T_dust)
scale_init = 1e-20    # arbitrary starting point
p0 = [T_dust, scale_init]


p0 = [300.0, 1e-20]

popt, pcov = curve_fit(
    blackbody_flux,
    lam_dust,
    f_dust,
    p0=p0,
    sigma=err_dust,
    absolute_sigma=True,
    maxfev=20000
)

T_dust, scale_dust = popt
T_err, scale_err = np.sqrt(np.diag(pcov))

print(f"Analytical dust temperature= {T_dust:.2f} K ")
print(f"Dust temperature: {T_dust:.2f} ± {T_err:.2f} K")
print(f"Scale factor: {scale_dust:.3e} ± {scale_err:.3e}")


plt.figure(figsize=(10,6))

plt.errorbar(
    wavelength_m * 1e6,
    flux_Jy,
    yerr=flux_err_Jy,
    fmt='o',
    label='Intrinsic SED',
    color='blue',
    markersize=6,
    elinewidth=1.8
)

lam_fit = np.logspace(
    np.log10(lam_dust.min()),
    np.log10(lam_dust.max()),
    500
)

flux_fit = blackbody_flux(lam_fit, T_dust, scale_dust)

plt.plot(
    lam_fit * 1e6,
    flux_fit,
    label=f'BB fit: T = {T_dust:.2f} K',
    color='red',
    linestyle='--',
    linewidth=3,
)

plt.xscale('log')
plt.yscale('log')
plt.xlabel('Wavelength [µm]', fontsize=18)
plt.ylabel('Flux density [Jy]', fontsize=18)
plt.title('Intrinsic SED + BB radiator fitted to dust emission', fontsize=20)
plt.tick_params(labelsize=16)
plt.yticks([1e-2, 1e-3])
plt.legend(fontsize=16)
plt.tight_layout()
plt.grid(alpha=0.3)
plt.savefig('SED_dust.png')
plt.show()
