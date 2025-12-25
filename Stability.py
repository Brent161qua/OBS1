import glob
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from astropy.io import fits
from datetime import datetime


# ------------------------------------------------------------
# Helper: parse "value +- error" strings
# ------------------------------------------------------------
def parse_value_error(s):
    if s is None:
        return None, None
    if isinstance(s, (float, int)):
        return float(s), None

    try:
        val, err = s.split("+-")
        return float(val.strip()), float(err.strip())
    except Exception:
        return None, None


# ------------------------------------------------------------
# Path to AllCCF files
# ------------------------------------------------------------
base_path = r"C:\Users\b161q\PycharmProjects\PythonProject"
ccf_files = glob.glob(base_path + r"\*_AllCCF.fits")

print(f"Found {len(ccf_files)} AllCCF files")

rows = []

for fname in ccf_files:
    with fits.open(fname) as hdul:
        hdr = hdul[0].header

        # --- Parse RV ---
        rv_5574, rverr_5574 = parse_value_error(hdr.get("VR55-74"))

        # --- Parse drift ---
        drift, drift_err = parse_value_error(hdr.get("VRDRIFT"))

        # --- Time: use DATE-AVG ---
        date_avg = hdr.get("DATE-AVG")
        date_avg_dt = datetime.fromisoformat(date_avg) if date_avg else None

        row = {
            "file": fname.split("\\")[-1],

            # Time
            "DATE_AVG": date_avg_dt,

            # Object
            "OBJECT": hdr.get("OBJECT"),
            "IS_CALIBRATION": hdr.get("OBJECT", "").strip().upper() == "CALIBRATION",

            # RV
            "RV_55_74": rv_5574,
            "RVERR_55_74": rverr_5574,

            # Drift
            "RV_DRIFT": drift,
            "RV_DRIFT_ERR": drift_err,

            # Barycentric correction
            "BARYCORR": float(hdr.get("BARYCORR", 0.0)),
        }
        temps = {
            "T_AIR": hdr.get("TEMPH047"),
            "T_TABLE": hdr.get("TEMPH048"),
            "T_GRATING": hdr.get("TEMPH050"),
            "T_CAMERA": hdr.get("TEMPH054"),
        }

        row.update(temps)
        rows.append(row)

# ------------------------------------------------------------
# Build DataFrame
# ------------------------------------------------------------
df = pd.DataFrame(rows)
df = df.sort_values("DATE_AVG").reset_index(drop=True)

print(df)

cal = df[df["IS_CALIBRATION"]]
ref_rv = cal.iloc[0]["RV_55_74"]
df["DELTA_RV"] = df["RV_55_74"] - ref_rv

#Determine instrumental drift
# Select calibration frames
cal = df[df["IS_CALIBRATION"]].copy()

# Reference RV = first calibration of the night
ref_rv = cal.iloc[0]["RV_55_74"]

# Compute drift relative to reference
cal["DELTA_RV"] = cal["RV_55_74"] - ref_rv
print(cal[["file", "DATE_AVG", "RV_55_74", "DELTA_RV"]])
cal["DELTA_RV_MS"] = cal["DELTA_RV"] * 1000.0

t0 = cal.iloc[0]["DATE_AVG"]
cal["HOURS_SINCE_START"] = (
    cal["DATE_AVG"] - t0
).dt.total_seconds() / 3600.0

x = cal["HOURS_SINCE_START"].values
y = cal["DELTA_RV_MS"].values
print(y)
yerr = cal["RVERR_55_74"].values * 1000.0
print(yerr)
# Weighted linear fit
coeff, cov = np.polyfit(x, y, 1, w=1/yerr, cov=True)

slope, intercept = coeff
slope_err = np.sqrt(cov[0, 0])

print(f"Drift rate: {slope:.2f} ± {slope_err:.2f} m/s per hour")

plt.figure(figsize=(8, 4))

plt.errorbar(
    cal["DATE_AVG"],
    cal["DELTA_RV_MS"],
    yerr=cal["RVERR_55_74"] * 1000.0,
    fmt="o",
    capsize=3,
    label="ThArNe calibration"
)

# Optional: format dates so they don't overlap if they are long
plt.gcf().autofmt_xdate()

plt.axhline(0, linestyle="--", linewidth=2, color="gray")

plt.ylabel("Velocity shift (m/s)", fontsize=15)
plt.xlabel("Time", fontsize=15)
plt.title("HERMES instrumental drift", fontsize=16)
plt.tick_params(labelsize=13)
plt.xticks()
plt.tight_layout()
plt.savefig("HERMES_drift.png", dpi=300)
plt.show()


x = cal["T_GRATING"].values
y = cal["DELTA_RV_MS"].values

plt.figure(figsize=(6, 5))
plt.scatter(x, y)

# Linear fit
coeff = np.polyfit(x, y, 1)
xfit = np.linspace(x.min(), x.max(), 100)
yfit = coeff[0] * xfit + coeff[1]

plt.plot(xfit, yfit)

plt.xlabel("Grating temperature (°C)")
plt.ylabel("ΔRV (m/s)")
plt.title("Instrumental drift vs grating temperature")
plt.tight_layout()
plt.show()

print(f"Sensitivity: {coeff[0]:.1f} m/s per °C")


