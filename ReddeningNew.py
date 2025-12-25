import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import curve_fit

#SED----------------------------------------------
c = 299792458
c_cm = 2.99792458e10

df = pd.read_excel("Data_SED_av.xlsx")

freq_Hz = df["sed_freq (Ghz)"] * 1e9
flux_obs = df["sed_flux (Jy)"]
flux_err = df["sed_eflux"]
lam_obs = c / freq_Hz #in meters
df = df.assign(wavelength=lam_obs)


# ----------------------------- # MODEL PREPARATION # -----------------------------
model = pd.read_excel("SED2.0a_vturb2.0_lH1.25.xlsx", header=None)
nu_model = model.iloc[:, 3].astype(float).values
I_nu = model.iloc[:, 4].astype(float).values
Fnu_surf = np.pi * I_nu

# Sort model by frequency for correct interpolation
sort_idx = np.argsort(nu_model)
nu_model = nu_model[sort_idx]
Fnu_surf = Fnu_surf[sort_idx]

# Read extinction law and SORT it
ext = np.loadtxt("Rv_3_1.dat", skiprows=4)
# Sort by wavelength (column 0)
ext = ext[ext[:, 0].argsort()]
lam_ext_cm = ext[:, 0] * 1e-8 # Angstrom -> cm
AlAv = ext[:, 1]

def extinction_lambda(lam_cm, Av):
    AlAv_interp = np.interp(lam_cm, lam_ext_cm, AlAv)
    return Av * AlAv_interp


# --- SET NORMALIZATION POINT ---
lam_norm_um = 0.55
lam_norm_m = lam_norm_um * 1e-6
nu_norm = c / lam_norm_m


# Find the observed flux closest to 1.25µm to use as anchor
idx_norm = np.argmin(np.abs(lam_obs - lam_norm_m))

# FIX: Use .iloc to access by position, not index label
flux_norm_obs = flux_obs.iloc[idx_norm]

print(f"Normalizing at lambda = {lam_obs.iloc[idx_norm]*1e6:.2f} um, Flux = {flux_norm_obs:.2f} Jy")

def model_flux_jy(nu, Av):
    # 1. Get unscaled stellar surface flux
    Fsurf_all = np.interp(nu, nu_model, Fnu_surf)
    Fsurf_norm = np.interp(nu_norm, nu_model, Fnu_surf)

    # 2. Calculate extinction
    l_cm = c_cm / nu
    l_norm_cm = c_cm / nu_norm

    A_lam = extinction_lambda(l_cm, Av)
    A_norm = extinction_lambda(l_norm_cm, Av)

    # 3. Calculate Scaling Factor S automatically
    # flux_norm_obs = S * Fsurf_norm * 10**(-0.4 * A_norm) * 1e23
    S = (flux_norm_obs / 1e23) / (Fsurf_norm * 10 ** (-0.4 * A_norm))

    # 4. Apply S and extinction
    Fobs_model = S * Fsurf_all * 10 ** (-0.4 * A_lam)
    return Fobs_model * 1e23

# --- FITTING ---
# Mask: Fit only the optical range (e.g. < 1.0 micron) to anchor the photosphere
mask = (lam_obs > 0.3e-6) & (lam_obs < 2.5e-6)
nu_fit = freq_Hz[mask].values
flux_fit = flux_obs[mask].values
err_fit = flux_err[mask].values

try:
    popt, pcov = curve_fit(
        model_flux_jy,
        nu_fit,
        flux_fit,
        sigma=err_fit,
        p0=[1],
        bounds=(0, 20)     # Av must be positive
    )
    Av_fit = popt[0]
    Av_err = np.sqrt(pcov[0][0])

    # Calculate final S for reporting
    Fsurf_norm = np.interp(nu_norm, nu_model, Fnu_surf)
    A_norm = extinction_lambda(c_cm / nu_norm, Av_fit)
    S_fit = (flux_norm_obs / 1e23) / (Fsurf_norm * 10 ** (-0.4 * A_norm))

    print(f"Converged! Best-fit Av = {Av_fit:.3f} ± {Av_err:.3f}")
    print(f"Derived Scaling Factor S = {S_fit:.2e}")

except Exception as e:
    print(f"Fit failed: {e}")
    Av_fit = 0.5

"""
def model_flux_jy(nu, Av, S):

    nu: frequency in Hz
    Av: visual extinction
    S: stellar scaling factor (R/d)^2

    # Get unscaled stellar surface flux from model
    Fsurf_all = np.interp(nu, nu_model, Fnu_surf)

    # Calculate extinction for these frequencies
    l_cm = c_cm / nu
    A_lam = extinction_lambda(l_cm, Av)

    # Apply S and extinction
    # Fobs = S * Fsurf * 10^(-0.4 * Al)
    Fobs_model = S * Fsurf_all * 10 ** (-0.4 * A_lam)

    return Fobs_model * 1e23  # Convert to Jy

# --- FITTING ---
# Mask: Fit only the optical range (e.g. < 1.0 micron) to anchor the photosphere
mask = (lam_obs > 0.3e-6) & (lam_obs < 5e-6)
nu_fit = freq_Hz[mask].values
flux_fit = flux_obs[mask].values
err_fit = flux_err[mask].values

try:
    p0 = [1.0, 2.01e-21]

    popt, pcov = curve_fit(
        model_flux_jy,
        nu_fit,
        flux_fit,
        sigma=err_fit,
        p0=p0,
        bounds=((0, 1e-25), (20, 1e-15)),  # Av between 0-20, S must be positive
        absolute_sigma=True
    )

    Av_fit, S_fit = popt
    errors = np.sqrt(np.diag(pcov))
    Av_err, S_err = errors[0], errors[1]

    print(f"Converged!")
    print(f"Best-fit Av = {Av_fit:.3f} ± {Av_err:.3f}")
    print(f"Best-fit Scaling Factor S = {S_fit:.2e} ± {S_err:.2e}")

except Exception as e:
    print(f"Fit failed: {e}")
"""

# --- PLOTTING ---
lam_obs_um = lam_obs * 1e6
# Dereddened SED
A_lam_obs = extinction_lambda(lam_obs.values * 100, Av_fit) # m -> cm
flux_dered = flux_obs * 10**(0.4 * A_lam_obs)

plt.figure(figsize=(9,6))
plt.errorbar(lam_obs_um, flux_obs, yerr=flux_err*3, fmt='o',
             label="Observed", markersize=8, capsize=3, elinewidth=1, alpha=0.8, color='red')
plt.errorbar(lam_obs_um, flux_dered, yerr=flux_err*3, fmt='o',
             label="Dereddened", markersize=8, capsize=3, elinewidth=1, alpha=0.8, color='blue')

lam_plot_um = np.logspace(np.log10(lam_obs_um.min()), np.log10(lam_obs_um.max()), 500)
nu_plot = c / (lam_plot_um * 1e-6)

plt.plot(lam_plot_um, model_flux_jy(nu_plot, Av_fit),
         label="Fitted photospheric model", linewidth=3, linestyle='--', color='green', zorder=10, alpha=0.8)

plt.xscale('log')
plt.yscale('log')
plt.xlabel("Wavelength (µm)", fontsize=15)
plt.ylabel("Flux (Jy)", fontsize=15)
plt.ylim(10**-3.3, 10**-2)
plt.xlim(lam_obs_um.min()*0.8, 10)
plt.tick_params(labelsize=15)

plt.legend(fontsize=14, loc='best')
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.title(f"Observed data + fitted phospheric model\nand dereddened data", fontsize=16)

plt.tight_layout()
plt.savefig("Observed data + fitted phospheric modeThe l.png", dpi=300)
plt.show()

#A_V determined, model fitted to observed SED
#Determine intrinsic photospheric model-----------------------------------------------------------

# 1. BEST-FIT RESULTS (Using the Av_fit you just calculated)
# We need to calculate the REAL physical scaling factor S.
# S is (R_star / Distance)**2. It shouldn't change whether there's dust or not.
Fsurf_norm = np.interp(nu_norm, nu_model, Fnu_surf)
A_norm_fit = extinction_lambda(c_cm / nu_norm, Av_fit)

# Calculate S based on the observed flux and the best-fit Av
# S = F_obs / (F_surf * 10^-0.4A)
S_phys = (flux_norm_obs / 1e23) / (Fsurf_norm * 10 ** (-0.4 * A_norm_fit))

# 2. DEFINING PLOTTING MODELS
def get_model(nu, Av, S):
    Fsurf = np.interp(nu, nu_model, Fnu_surf)
    A_lam = extinction_lambda(c_cm / nu, Av)
    return S * Fsurf * 10**(-0.4 * A_lam) * 1e23

# 3. GENERATE SMOOTH CURVES
nu_plot = np.logspace(np.log10(freq_Hz.min()), np.log10(freq_Hz.max()), 1000)
# Reddened model (matches observed blue dots)
flux_model_reddened = get_model(nu_plot, Av_fit, S_phys)
# Intrinsic model (matches dereddened orange dots)
flux_model_intrinsic = get_model(nu_plot, 0, S_phys)

# 4. PLOTTING
plt.figure(figsize=(10, 6))

# Data
plt.loglog(freq_Hz, flux_obs, "o", label="Observed (Blue)", alpha=0.6)
plt.loglog(freq_Hz, flux_dered, "o", label="Dereddened (Orange)", alpha=0.8)

# Models
plt.loglog(nu_plot, flux_model_reddened, label=f"Reddened Model (Av={Av_fit:.2f})",
           color='forestgreen', linestyle='--')
plt.loglog(nu_plot, flux_model_intrinsic, label="Intrinsic Photosphere",
           color='crimson', linestyle='--')

plt.gca().invert_xaxis()
plt.xlabel("Frequency (Hz)")
plt.ylabel("Flux (Jy)")
plt.ylim(10**-3.2 , 10**-2)
plt.legend()
plt.grid(True, which="both", alpha=0.2)
plt.title("SED: Intrinsic vs Reddened Model")
plt.show()

#Explicitely plot chi squared------------------------------------------------------------------------

def chi2_Av(Av, nu, flux_obs, flux_err):
    """
    Compute reduced chi^2 for a given Av
    """
    # Model prediction (includes self-consistent scaling)
    flux_model = model_flux_jy(nu, Av)

    # Chi-squared
    chi2 = np.sum(((flux_obs - flux_model) / flux_err)**2)

    # Degrees of freedom
    N = len(flux_obs)
    D = 1  # Av only
    chi2_red = chi2 / (N - D)

    return chi2_red

# Define Av grid
Av_grid = np.linspace(0.0, 1.0, 1000)

chi2_vals = np.array([
    chi2_Av(Av, nu_fit, flux_fit, err_fit)
    for Av in Av_grid
])

# Best-fit Av from chi^2 minimum
idx_min = np.argmin(chi2_vals)
Av_best = Av_grid[idx_min]
chi2_min = chi2_vals[idx_min]
print(f"Best Av from chi^2 scan = {Av_best:.3f}")
print(f"Minimum reduced chi^2 = {chi2_min:.3f}")

R_V = 3.1
EBV_grid = Av_grid / R_V
EBV_best = Av_best / R_V

"""
# 1-sigma confidence interval
chi2_1sigma = chi2_min + 1.0

# Bounds in Av
Av_left = Av_grid[chi2_vals <= chi2_1sigma][0]
Av_right = Av_grid[chi2_vals <= chi2_1sigma][-1]

# Convert to E(B-V)
EBV_left = Av_left / R_V
EBV_right = Av_right / R_V

print(
    f"E(B-V) = {EBV_best:.3f} "
    f"(+{EBV_right - EBV_best:.3f}, "
    f"-{EBV_best - EBV_left:.3f})"
)
"""
plt.figure(figsize=(5, 6))
plt.plot(EBV_grid, chi2_vals, color='black', linewidth=3)
plt.axvline(EBV_best, color='crimson', linestyle='--',
            label=f'Best E(B-V) = {EBV_best:.3f}', linewidth=2)
plt.xlabel(r"$E(B-V)$", fontsize=15)
plt.ylabel(r"$\chi^2$", fontsize=15)
plt.title(r"$\chi^2$ minimization for reddening", fontsize=16)
plt.legend(fontsize=14)
plt.tick_params(labelsize=15)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("ReddeningNew.png", dpi=300)
plt.show()

# ---------------- MONTE CARLO ERROR ANALYSIS ----------------
print("---------------- MONTE CARLO ERROR ANALYSIS ----------------")
n_mc = 5000
Av_mc = []
np.random.seed(42)  # reproducibility (optional)

for k in range(n_mc):

    # Generate synthetic dataset
    flux_mc = flux_fit + np.random.normal(0, err_fit)
    try:
        popt, _ = curve_fit(
            model_flux_jy,
            nu_fit,
            flux_mc,
            sigma=err_fit,
            p0=[Av_fit],
            bounds=(0, 20),
            maxfev=5000
        )

        Av_mc.append(popt[0])

    except RuntimeError:
        # Fit failure → skip iteration
        continue

Av_mc = np.array(Av_mc)
EBV_mc = Av_mc / R_V

print(f"Successful MC fits: {len(Av_mc)} / {n_mc}")

EBV_med = np.median(EBV_mc)
EBV_lo, EBV_hi = np.percentile(EBV_mc, [16, 84])

#Percentage based uncertainty
print(
    f"E(B-V) = {EBV_med:.5f} "
    f"(+{EBV_hi - EBV_med:.5f}, "
    f"-{EBV_med - EBV_lo:.5f})  [MC]"
)
#Gaussian uncertainty
print(
    f"E(B-V) (Gaussian) = {EBV_mc.mean():.5f} ± {EBV_mc.std():.5f}  [MC]"
)

plt.figure(figsize=(9, 5))
plt.hist(EBV_mc, bins=40, histtype='step', color='black', density=True, linewidth=3)
plt.axvline(EBV_mc.mean(), color='crimson', linestyle='--', label=f'Mean E(B-V) = {EBV_mc.mean():.3f}', linewidth=2)
plt.xlabel(r"$E(B-V)$", fontsize=15)
plt.ylabel("Count",fontsize=15)
plt.title("Monte Carlo Reddening Distribution", fontsize=17)
plt.legend(fontsize=15)
plt.tick_params(labelsize=14)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("MCerror.png", dpi=300)
plt.show()

# Create a results DataFrame
results_df = pd.DataFrame({
    'wavelength_m': lam_obs,
    'freq_Hz': freq_Hz,
    'flux_dered_Jy': flux_dered,
    'flux_err_Jy': flux_err
})

# Save to CSV (easiest for cross-platform use)
results_df.to_csv("SED_intrinsic.csv", index=False)

# Optional: Save key constants like Av and S_phys to a small text file
with open("fit_parameters.txt", "w") as f:
    f.write(f"Av_best: {Av_fit}\n")
    f.write(f"S_phys: {S_phys}\n")

print("Dereddened data and fit parameters saved successfully!")
