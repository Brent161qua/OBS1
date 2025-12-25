import pandas as pd
import plotly.graph_objects as go
import numpy as np

c = 299792458

df = pd.read_excel("Data_SED.xlsx")
df_ok = df[df["Keep/reject"] == "OK"]

freq = df_ok["sed_freq (Ghz)"]
flux = df_ok["sed_flux (Jy)"]
flux_err = df_ok["sed_eflux"]
filters = df_ok["sed_filter"]

freq_Hz = freq * 1e9
lam = c/freq_Hz
df_ok = df_ok.assign(wavelength=lam)


def collapse_clumps(df, threshold=0.01):
    df = df.sort_values("wavelength").reset_index(drop=True)

    wavelengths = []
    fluxes = []
    flux_errs = []
    filter_labels = []

    current_group = [0]  # start with first index

    for i in range(1, len(df)):
        prev = df.loc[current_group[-1], "wavelength"]
        curr = df.loc[i, "wavelength"]

        # If current wavelength within threshold of previous, add to group
        if abs(curr - prev) / prev <= threshold:
            current_group.append(i)
        else:
            # Average the group
            wavelengths.append(df.loc[current_group, "wavelength"].mean())
            fluxes.append(df.loc[current_group, "sed_flux (Jy)"].mean())
            flux_errs.append(df.loc[current_group, "sed_eflux"].mean())
            filter_labels.append(df.loc[current_group, "sed_filter"].iloc[0])
            current_group = [i]  # start new group

    # Handle last group
    if current_group:
        wavelengths.append(df.loc[current_group, "wavelength"].mean())
        fluxes.append(df.loc[current_group, "sed_flux (Jy)"].mean())
        flux_errs.append(df.loc[current_group, "sed_eflux"].mean())
        filter_labels.append(df.loc[current_group, "sed_filter"].iloc[0])

    return pd.DataFrame({
        "wavelength": wavelengths,
        "sed_flux (Jy)": fluxes,
        "sed_eflux": flux_errs,
        "sed_filter": filter_labels
    })

#----------Model file------------------------------

model_file = "SED2.0a_vturb2.0_lH1.25.txt"
df = pd.read_fwf(
    model_file,
    header=None,
    names=["label", "index", "wavelength_nm", "freq", "flux_cgs", "col6", "col7"]
)

wavelength_nm = df["wavelength_nm"].values
flux_erg = df["flux_cgs"].values

# Convert flux: erg/cm^2/s/Hz/ster → Jy
# 1 Jy = 1e-23 erg/cm^2/s/Hz
# Need to remove steradian: ATLAS9 gives flux per steradian.
# Usually multiply by π (hemisphere) or 4π depending on usage.
model_flux_jy = flux_erg / 1e-23
model_wav_um = wavelength_nm * 1e-3


# Collapse clumps
df_collapsed = collapse_clumps(df_ok, threshold=0.01)

# Plotting
fig = go.Figure()
for f in df_collapsed["sed_filter"].unique():
    sub = df_collapsed[df_collapsed["sed_filter"] == f]

    fig.add_trace(go.Scatter(
        x=sub["wavelength"],
        y=sub["sed_flux (Jy)"],
        error_y=dict(type='data', array=sub["sed_eflux"]*3, visible=True),
        mode='markers',
        marker=dict(size=20),
        name=f
    ))
"""
# --- Add model to the figure ---
fig.add_trace(go.Scatter(
    x=model_wav_um,
    y=model_flux_jy,
    mode='lines',
    line=dict(width=2),
    name="Atmosphere Model"
))
"""
fig.update_xaxes(
    type="log",
    title=dict(text="Wavelength (µm)", font=dict(size=26)), # Axis title font
    tickfont=dict(size=26)                                  # Numbers on axis
)
fig.update_yaxes(
    type="log",
    title=dict(text="Flux (Jy)", font=dict(size=26)),
    tickfont=dict(size=26)
)
fig.update_layout(
    title=dict(
        text="SED of OGLE LMC-LPV-46487 after filtering and averaging",
        font=dict(size=34) # Main title font
    ),
    legend=dict(
        title=dict(text="Filter", font=dict(size=26)), # Legend title
        font=dict(size=22)                             # Legend items
    ),
)

fig.show()

print("Total number of plotted points after averaging:", len(df_collapsed))

#fig.write_html("SED_after_filtering_after_averaging.html")

print(1e3)

#--------------------------------------------------------------
input_file = "Data_SED.xlsx"
output_file = "Data_SED_av.xlsx"

print(f"Reading {input_file}...")
df = pd.read_excel(input_file)

# 2. Pre-processing (Filter OK and calc Wavelength)
df_ok = df[df["Keep/reject"] == "OK"].copy()

freq_Hz = df_ok["sed_freq (Ghz)"] * 1e9
df_ok["wavelength"] = c / freq_Hz  # Wavelength in meters

# 4. Run the collapse
print("Collapsing data clumps...")
df_collapsed = collapse_clumps(df_ok, threshold=0.01)

# 5. Convert Averaged Wavelength back to Frequency (GHz)
# freq (Hz) = c / wavelength (m)
# freq (GHz) = freq (Hz) / 1e9
df_collapsed["sed_freq (Ghz)"] = (c / df_collapsed["wavelength"]) / 1e9

# 6. Reorder columns as requested
final_columns = ["sed_freq (Ghz)", "sed_flux (Jy)", "sed_eflux", "sed_filter"]
df_final = df_collapsed[final_columns]

# 7. Save to Excel
print(f"Saving to {output_file}...")
df_final.to_excel(output_file, index=False)
print("Done!")
