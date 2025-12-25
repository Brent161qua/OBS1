import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.optimize import curve_fit
from scipy.special import wofz

def gaussian(x, amp, mu, sigma, cont):
    return amp * np.exp(-(x - mu)**2 / (2 * sigma**2)) + cont

def voigt(x, amp, mu, sigma, gamma, cont):
    z = ((x - mu) + 1j * gamma) / (sigma * np.sqrt(2))
    return amp * np.real(wofz(z)) / (sigma * np.sqrt(2*np.pi)) + cont


TH_FILE   = r"C:\Users\b161q\PycharmProjects\PythonProject\hermesRun-20251030\hermesv2\reduced\01156039_HRF_TH_ext.fits"
WAVE_FILE = r"C:\Users\b161q\PycharmProjects\PythonProject\hermesRun-20251030\hermesv2\reduced\01156039_HRF_TH_ext_wavelengthScale.fits"

# Load data
th_raw = fits.getdata(TH_FILE)
wave = fits.getdata(WAVE_FILE)

print("TH shape:", th_raw.shape)
print("Wave shape:", wave.shape)

# Fix orientation mismatch
if th_raw.shape == wave.T.shape:
    print("Transposing TH to match wavelength scale.")
    th = th_raw.T
else:
    th = th_raw

# Now both must be (55, 4608)
n_orders, n_pix = th.shape
print(f"Final shapes → TH: {th.shape}, Wave: {wave.shape}")

# ---------------------------
# PLOT: all orders stacked
# ---------------------------
plt.figure(figsize=(12, 10))
#offset = 0.7 * np.max(th)

for o in range(n_orders):
    norm = th[o] / np.max(th[o])
    plt.plot(wave[o], norm + o, lw=0.7)

plt.xlabel("Wavelength (Å)")
plt.ylabel("Normalised Flux, each order is plotted 1 value higher")
plt.title("Thorium emission")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()

# ---------------------------
# PLOT: single order
# ---------------------------
#Gaussian and Voight fit
order = n_orders // 2
mask = (wave[order] > 5311.7) & (wave[order] < 5312.3)
x = wave[order][mask]
y = th[order][mask]
y_norm = y / np.max(y)
amp0   = 1.0
mu0    = x[np.argmax(y_norm)]
sigma0 = 0.03
gamma0 = 0.03
cont0  = 0.0

popt_g, pcov_g = curve_fit(
    gaussian, x, y_norm,
    p0=[amp0, mu0, sigma0, cont0]
)
fit_g = gaussian(x, *popt_g)

popt_v, pcov_v = curve_fit(
    voigt, x, y_norm,
    p0=[amp0, mu0, sigma0, gamma0, cont0]
)
fit_v = voigt(x, *popt_v)

# Fine wavelength grid for plotting only
x_fine = np.linspace(x.min(), x.max(), 1000)

g_fine = gaussian(x_fine, *popt_g)
v_fine = voigt(x_fine, *popt_v)

plt.figure(figsize=(10,4))
plt.plot(wave[order], th[order], lw=0.9)
plt.xlabel("Wavelength (Å)")
plt.ylabel("Flux [electrons]")
plt.title(f"Thorium emission — Order {order}")
plt.xlim(5310,5314)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

plt.figure(figsize=(6,6))
plt.plot(x, y_norm, 'k.', label="Data", markersize=16)
plt.plot(x_fine, g_fine, 'r--', label="Gaussian", linewidth=3)
plt.plot(x_fine, v_fine, 'b--', label="Voigt", linewidth=3)
plt.xlabel("Wavelength (Å)", fontsize=16)
plt.ylabel("Normalised Flux", fontsize=16)
plt.legend(fontsize=15)
plt.title(f"Line fit — Order {order}",fontsize=18)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.tight_layout()
plt.savefig("linefit27.png", dpi=300)
plt.show()

#order 15
order = 15
mask = (wave[order] > 6506.1) & (wave[order] < 6507)
x = wave[order][mask]
y = th[order][mask]

# Normalise
y_norm = y / np.max(y)

# Initial guesses
amp0   = 1.0
mu0    = x[np.argmax(y_norm)]
sigma0 = 0.02
gamma0 = 0.03
cont0  = 0.0

# Gaussian fit
popt_g, pcov_g = curve_fit(
    gaussian, x, y_norm,
    p0=[amp0, mu0, sigma0, cont0]
)

# Voigt fit
popt_v, pcov_v = curve_fit(
    voigt, x, y_norm,
    p0=[amp0, mu0, sigma0, gamma0, cont0]
)

# Fine grid for plotting
x_fine = np.linspace(x.min(), x.max(), 1000)
g_fine = gaussian(x_fine, *popt_g)
v_fine = voigt(x_fine, *popt_v)

# Plot
plt.figure(figsize=(6,6))
plt.plot(x, y_norm, 'k.', label="Data", markersize=16)
plt.plot(x_fine, g_fine, 'r--', label="Gaussian", linewidth=3)
plt.plot(x_fine, v_fine, 'b--', label="Voigt", linewidth=3)
plt.xlabel("Wavelength (Å)", fontsize=16)
plt.legend(fontsize=15)
plt.title(f"Line fit — Order {order}",fontsize=18)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.tight_layout()
plt.savefig("linefit15.png", dpi=300)
plt.show()


#order 47
order = 47

mask = (wave[order] > 4103.4) & (wave[order] < 4104.4)
x = wave[order][mask]
y = th[order][mask]

# Normalise
y_norm = y / np.max(y)

# Initial guesses
amp0   = 1.0
mu0    = x[np.argmax(y_norm)]
sigma0 = 0.02
gamma0 = 0.03
cont0  = 0.0

# Gaussian fit
popt_g, pcov_g = curve_fit(
    gaussian, x, y_norm,
    p0=[amp0, mu0, sigma0, cont0]
)

# Voigt fit
popt_v, pcov_v = curve_fit(
    voigt, x, y_norm,
    p0=[amp0, mu0, sigma0, gamma0, cont0]
)

# Fine grid for plotting
x_fine = np.linspace(x.min(), x.max(), 1000)
g_fine = gaussian(x_fine, *popt_g)
v_fine = voigt(x_fine, *popt_v)

# Plot
plt.figure(figsize=(6,6))
plt.plot(x, y_norm, 'k.', label="Data", markersize=16)
plt.plot(x_fine, g_fine, 'r--', label="Gaussian", linewidth=3)
plt.plot(x_fine, v_fine, 'b--', label="Voigt", linewidth=3)
plt.xlabel("Wavelength (Å)", fontsize=16)
plt.legend(fontsize=15)
plt.title(f"Line fit — Order {order}",fontsize=18)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.tight_layout()
plt.savefig("linefit47.png", dpi=300)
plt.show()

#----------------------------------------------------------------------
plt.figure(figsize=(10,4))
plt.plot(wave[order], th[order], lw=0.9)
plt.xlabel("Wavelength (Å)")
plt.ylabel("Flux [electrons]")
plt.title(f"Thorium emission — Order {order}")
plt.xlim(4103,4104.5)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ---------------------------
# PLOT: all orders, no stacking, no offset
# ---------------------------
plt.figure(figsize=(14, 6))

for order in range(n_orders):
    plt.plot(wave[order], th[order], lw=2, alpha=0.7, label=f"Order {order}" if order < 5 else "")  # label only first few for clarity

plt.xlabel("Wavelength (Å)", fontsize=21)
plt.ylabel("Flux [electrons]", fontsize=21)
plt.ticklabel_format(style='plain', axis='y')
plt.title("ThArNe spectrum", fontsize=23)
plt.tick_params(axis='both', which='major', labelsize=19)
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("tharne_spectrum.png", dpi=300)
plt.show()

