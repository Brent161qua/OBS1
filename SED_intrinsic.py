import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.integrate as integrate


df = pd.read_csv("SED_intrinsic.csv")
wavelength_m = df['wavelength_m']
frequency_Hz = df['freq_Hz']
flux_Jy = df['flux_dered_Jy']
flux_err_Jy = df['flux_err_Jy']

df = df.sort_values('wavelength_m')

#------------------STAR ANALYSIS---------------------------------------------
print("------------------STAR ANALYSIS----------------------")
#Flux of star------------------------------------------------------------
c = 299792458 # m/s

#Wavelengths up until NIR (2.5µm)
lambda_limit = 2.5e-6 #m
mask = df['wavelength_m'] <= lambda_limit
df_stellar = df[mask].copy()

nu_stellar_Hz = df_stellar['freq_Hz'].values
Fnu_stellar_Jy = df_stellar['flux_dered_Jy'].values
Fnu_stellar_err_Jy = df_stellar['flux_err_Jy'].values

#1 Jy = 10^-23 erg/cm^2/Hz
Fnu_stellar_cgs = Fnu_stellar_Jy * 1e-23
Fnu_stellar_err_cgs = Fnu_stellar_err_Jy * 1e-23

sort_idx = np.argsort(nu_stellar_Hz)
nu_stellar_Hz = nu_stellar_Hz[sort_idx]
Fnu_stellar_cgs = Fnu_stellar_cgs[sort_idx]
Fnu_stellar_err_cgs = Fnu_stellar_err_cgs[sort_idx]

# Integrate F_nu dnu
f_stellar_cgs = integrate.trapezoid(Fnu_stellar_cgs, nu_stellar_Hz)
f_stellar_err_cgs = np.sqrt(integrate.trapezoid(Fnu_stellar_err_cgs**2, nu_stellar_Hz))

print(f"Stellar flux (0–2.5 µm): {f_stellar_cgs:.3e} ± {f_stellar_err_cgs:.3e} erg/cm^2/s^-1")

#Luminosity of star---------------------------------------------------------
L_sol_cgs = 3.828e33 #erg/s
pc_to_cm = 3.085677581e18

#from simbad
parallax_mas = 0.0290
parallax_err_mas = 0.0303
parallax_arcsec = parallax_mas * 1e-3
parallax_err_arcsec = parallax_err_mas * 1e-3
d_pc = 1.0 / parallax_arcsec

d_err_pc = parallax_err_arcsec / parallax_arcsec**2
d_cm = d_pc * pc_to_cm
d_err_cm = d_err_pc * pc_to_cm

L_stellar_cgs = L_sol_cgs * (((d_pc)**2 * f_stellar_cgs)/3.26e-5) #erg/s
L_stellar = L_stellar_cgs/L_sol_cgs #Lsol


L_err_cgs = L_stellar_cgs * np.sqrt(
    (2 * d_err_cm / d_cm)**2 +
    (f_stellar_err_cgs / f_stellar_cgs)**2
)
L_stellar_err = L_err_cgs / L_sol_cgs

print(f"Error margin distance = {d_err_pc:.3e} pc ")
print(f"L = {L_stellar:.3e} ± {L_stellar_err:.3e} L_sun")

#------------------DISK ANALYSIS---------------------------------------------
print("------------------DISK ANALYSIS----------------------")

#Flux of the disk-------------------------------------------
#Wavelengths after NIR (2.5µm)
mask_disk = df['wavelength_m'] >= 5e-6
df_disk = df[mask_disk].copy()

nu_disk_Hz = df_disk['freq_Hz'].values
Fnu_disk_Jy = df_disk['flux_dered_Jy'].values
Fnu_disk_err_Jy = df_disk['flux_err_Jy'].values

#1 Jy = 10^-23 erg/cm^2/Hz
Fnu_disk_cgs = Fnu_disk_Jy * 1e-23
Fnu_disk_err_cgs = Fnu_disk_err_Jy * 1e-23

sort_idx = np.argsort(nu_disk_Hz)
nu_disk_Hz = nu_disk_Hz[sort_idx]
Fnu_disk_cgs = Fnu_disk_cgs[sort_idx]
Fnu_disk_err_cgs = Fnu_disk_err_cgs[sort_idx]

# Integrate F_nu dnu
f_disk_cgs = integrate.trapezoid(Fnu_disk_cgs, nu_disk_Hz)
f_disk_err_cgs = np.sqrt(integrate.trapezoid(Fnu_disk_err_cgs**2, nu_disk_Hz))

print(f"Disk flux (5 µm and onwards): {f_disk_cgs:.3e} ± {f_disk_err_cgs:.3e} erg/cm^2/s^-1")

#Luminosity of the disk-----------------------------------------
L_disk_cgs = L_sol_cgs * (((d_pc)**2 * f_disk_cgs)/3.26e-5) #erg/s
L_disk = L_disk_cgs/L_sol_cgs #Lsol

L_disk_err_cgs = L_disk_cgs * np.sqrt(
    (2 * d_err_cm / d_cm)**2 +
    (f_disk_err_cgs / f_disk_cgs)**2
)
L_disk_err = L_disk_err_cgs / L_sol_cgs

print(f"L = {L_disk:.3e} ± {L_disk_err:.3e} L_sun")
