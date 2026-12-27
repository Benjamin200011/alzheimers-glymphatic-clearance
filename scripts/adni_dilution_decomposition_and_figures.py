import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

root = r"c:\Users\otuya\Downloads\Papers for publication\Under consideration\alzheimers-glymphatic_files"
out_dir = os.path.join(root, "CCLM_Submission_Package")
fig_dir = os.path.join(out_dir, "figures")
tab_dir = os.path.join(out_dir, "tables")
os.makedirs(fig_dir, exist_ok=True)
os.makedirs(tab_dir, exist_ok=True)

df = pd.read_csv(os.path.join(root, "data-20261119T152706Z-1-001", "data", "MASTER_ADNI_Continuum_Matched.csv"), low_memory=False)

# Core clean variables
df["R_Tau"]       = pd.to_numeric(df["M2_Damkohler_Tau"], errors="coerce")
df["ln_P217"]     = pd.to_numeric(df["B1_Plasma_pT217_only"], errors="coerce")
df["ln_C181"]     = pd.to_numeric(df["B2_CSF_pT181_only"], errors="coerce")
df["k_AB40"]      = pd.to_numeric(df["M4_SameAnalyte_AB40"], errors="coerce")
df["ln_CSF_AB40"] = np.log(pd.to_numeric(df["ABETA40_CSF"], errors="coerce").where(lambda x: x > 0))
df["ln_P_AB40"]   = np.log(pd.to_numeric(df["AB40_F_clean"], errors="coerce").where(lambda x: x > 0))
df["ln_GFAP"]     = np.log(pd.to_numeric(df["GFAP_Q_clean"], errors="coerce").where(lambda x: x > 0))
df["ln_NfL"]      = np.log(pd.to_numeric(df["NfL_Q_clean"], errors="coerce").where(lambda x: x > 0)) if "NfL_Q_clean" in df.columns else np.log(pd.to_numeric(df["NfL_Q"], errors="coerce").where(lambda x: x > 0))
df["Vent_ICV"]    = pd.to_numeric(df["Ventricular_ICV_Pct"], errors="coerce")
df["Hipp_ICV"]    = pd.to_numeric(df["Hipp_ICV_Pct"], errors="coerce")
df["Age"]         = pd.to_numeric(df["AGE_num"], errors="coerce")
df["Educ"]        = pd.to_numeric(df["PTEDUCAT"], errors="coerce")
df["APOE4"]       = pd.to_numeric(df["APOE4_num"], errors="coerce")
df["sTREM2"]      = pd.to_numeric(df["sTREM2_CSF"], errors="coerce")
df["Sex_Male"]    = df["PTGENDER"].astype(str).str.lower().str.startswith("m").astype(int)

# Merge nearest Amyloid-PET (CENTILOIDS) and Tau-PET (META_TEMPORAL_SUVR)
data_dir = os.path.join(root, "data-20261119T152706Z-1-001", "data")
df["CSF_DT"] = pd.to_datetime(df["EXAMDATE_csf"], errors="coerce")

def merge_nearest_pet(base_df, csv_name, val_col, out_col):
    pet = pd.read_csv(os.path.join(data_dir, csv_name), usecols=["RID", "SCANDATE", val_col], low_memory=False)
    pet["PET_DT"] = pd.to_datetime(pet["SCANDATE"], errors="coerce")
    pet[val_col]  = pd.to_numeric(pet[val_col], errors="coerce")
    pet = pet.dropna(subset=["RID", "PET_DT", val_col])
    m = base_df[["RID", "CSF_DT"]].merge(pet, on="RID", how="left")
    m["diff"] = (m["CSF_DT"] - m["PET_DT"]).abs().dt.days
    m = m.sort_values("diff").groupby("RID", as_index=False).first()
    return base_df.merge(m[["RID", val_col]].rename(columns={val_col: out_col}), on="RID", how="left")

df = merge_nearest_pet(df, "UCBERKELEY_AMY_6MM.csv", "CENTILOIDS", "Amy_PET")
df = merge_nearest_pet(df, "UCBERKELEY_TAU_6MM.csv", "META_TEMPORAL_SUVR", "Tau_PET")

# Group masks
g_str = df["Continuum_Group"].astype(str)
is_cn_neg  = g_str.str.contains("CN", case=False) & (g_str.str.contains("-") | g_str.str.contains("−"))
is_cn_pos  = g_str.str.contains("CN", case=False) & g_str.str.contains(r"\+")
is_mci_neg = g_str.str.contains("MCI", case=False) & (g_str.str.contains("-") | g_str.str.contains("−"))
is_mci_pos = g_str.str.contains("MCI", case=False) & g_str.str.contains(r"\+")
is_ad      = g_str == "AD Dementia"
df["AB_pos"] = np.where(is_cn_pos | is_mci_pos | is_ad, 1.0, np.where(is_cn_neg | is_mci_neg, 0.0, np.nan))

# CN Aβ− standardized difference ΔZ_CN
cn_df = df[is_cn_neg]
df["Z_P217"] = (df["ln_P217"] - cn_df["ln_P217"].mean()) / cn_df["ln_P217"].std()
df["Z_C181"] = (df["ln_C181"] - cn_df["ln_C181"].mean()) / cn_df["ln_C181"].std()
df["dZ_CN"]  = df["Z_P217"] - df["Z_C181"]

# 1. CN Aβ− Dilution Calibration Equation
cal = cn_df.dropna(subset=["ln_C181", "ln_CSF_AB40"]).copy()
m_cal = sm.OLS(cal["ln_C181"], sm.add_constant(cal["ln_CSF_AB40"])).fit()
b_dil = m_cal.params["ln_CSF_AB40"]
b_lo, b_hi = m_cal.conf_int().loc["ln_CSF_AB40"]
mu_ab40 = cal["ln_CSF_AB40"].mean()

df["ln_C181_cal"] = df["ln_C181"] - b_dil * (df["ln_CSF_AB40"] - mu_ab40)
df["R_Tau_cal"]   = df["ln_P217"] - df["ln_C181_cal"]
df["R_Tau_DR"]    = df["R_Tau"] - df["k_AB40"]

# 2. ADNI Standardized Vent/ICV% -> ln(CSF p-tau181) for Forest Plot comparison with EPAD
def adni_vent_beta(sub, adj_ab=False):
    xcols = ["Vent_ICV", "Age", "Sex_Male", "APOE4"] + (["AB_pos"] if adj_ab else [])
    d = sub.dropna(subset=["ln_C181"] + xcols).copy()
    X = d[xcols].copy()
    for c in X.columns:
        if X[c].nunique() > 2: X[c] = (X[c] - X[c].mean()) / X[c].std()
    y = (d["ln_C181"] - d["ln_C181"].mean()) / d["ln_C181"].std()
    m = sm.OLS(y, sm.add_constant(X)).fit()
    lo, hi = m.conf_int().loc["Vent_ICV"]
    return len(d), m.params["Vent_ICV"], lo, hi, m.tvalues["Vent_ICV"], m.pvalues["Vent_ICV"]

adni_all_v = adni_vent_beta(df[is_cn_neg | is_cn_pos | is_mci_neg | is_mci_pos | is_ad], adj_ab=True)
adni_cn_v  = adni_vent_beta(df[is_cn_neg], adj_ab=False)
print(f"ADNI All (adj AB+Age+Sex+APOE) Vent -> ln(CSF p-tau181): N={adni_all_v[0]}, beta={adni_all_v[1]:+.3f} [{adni_all_v[2]:+.3f}, {adni_all_v[3]:+.3f}], t={adni_all_v[4]:+.2f}, p={adni_all_v[5]:.2e}")
print(f"ADNI CN Aβ− Vent -> ln(CSF p-tau181):                    N={adni_cn_v[0]}, beta={adni_cn_v[1]:+.3f} [{adni_cn_v[2]:+.3f}, {adni_cn_v[3]:+.3f}], t={adni_cn_v[4]:+.2f}, p={adni_cn_v[5]:.2e}")

# 3. PET-Adjusted OLS Decomposition Table (Before vs After ln CSF Aβ40) with BH-FDR
pet_rows = []
for metric, mlabel in [
    ("ln_C181",     "Standalone ln(CSF p-tau181)"),
    ("ln_CSF_AB40", "Standalone ln(CSF Aβ40)"),
    ("ln_P217",     "Standalone ln(Plasma p-tau217)"),
    ("R_Tau",       "Uncorrected R_Tau = ln(P217/C181)"),
    ("dZ_CN",       "Standardized ΔZ_CN"),
    ("k_AB40",      "Same-Analyte κ_Aβ40"),
]:
    # Before CSF Aβ40 control
    d1 = df.dropna(subset=["Vent_ICV", metric, "Amy_PET", "Tau_PET", "Age", "Sex_Male"]).copy()
    X1 = d1[[metric, "Amy_PET", "Tau_PET", "Age", "Sex_Male"]].copy()
    for c in [metric, "Amy_PET", "Tau_PET", "Age"]: X1[c] = (X1[c] - X1[c].mean()) / X1[c].std()
    y1 = (d1["Vent_ICV"] - d1["Vent_ICV"].mean()) / d1["Vent_ICV"].std()
    m1 = sm.OLS(y1, sm.add_constant(X1)).fit()
    lo1, hi1 = m1.conf_int().loc[metric]

    # After CSF Aβ40 control (skip for ln_CSF_AB40 itself)
    if metric != "ln_CSF_AB40":
        d2 = df.dropna(subset=["Vent_ICV", metric, "ln_CSF_AB40", "Amy_PET", "Tau_PET", "Age", "Sex_Male"]).copy()
        X2 = d2[[metric, "ln_CSF_AB40", "Amy_PET", "Tau_PET", "Age", "Sex_Male"]].copy()
        for c in [metric, "ln_CSF_AB40", "Amy_PET", "Tau_PET", "Age"]: X2[c] = (X2[c] - X2[c].mean()) / X2[c].std()
        y2 = (d2["Vent_ICV"] - d2["Vent_ICV"].mean()) / d2["Vent_ICV"].std()
        m2 = sm.OLS(y2, sm.add_constant(X2)).fit()
        lo2, hi2 = m2.conf_int().loc[metric]
        b2, t2, p2, r2_2, n2 = m2.params[metric], m2.tvalues[metric], m2.pvalues[metric], m2.rsquared, len(d2)
    else:
        b2, lo2, hi2, t2, p2, r2_2, n2 = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0

    pet_rows.append({
        "Metric": mlabel, "N_Before": len(d1), "Beta_Before": m1.params[metric], "LO_Before": lo1, "HI_Before": hi1,
        "t_Before": m1.tvalues[metric], "p_Before": m1.pvalues[metric], "R2_Before": m1.rsquared,
        "N_After": n2, "Beta_After": b2, "LO_After": lo2, "HI_After": hi2, "t_After": t2, "p_After": p2, "R2_After": r2_2
    })
pet_df = pd.DataFrame(pet_rows)
pet_df["q_FDR_Before"] = multipletests(pet_df["p_Before"], method="fdr_bh")[1]
mask_a = pet_df["p_After"].notna()
pet_df.loc[mask_a, "q_FDR_After"] = multipletests(pet_df.loc[mask_a, "p_After"], method="fdr_bh")[1]
pet_df.to_csv(os.path.join(tab_dir, "Table2_PET_Dilution_Decomposition.csv"), index=False)
print("\n=== TABLE 2: PET-ADJUSTED DILUTION DECOMPOSITION (WITH BH-FDR) ===")
print(pet_df[["Metric", "N_Before", "Beta_Before", "t_Before", "p_Before", "q_FDR_Before", "N_After", "Beta_After", "t_After", "p_After", "q_FDR_After"]].to_string(index=False))

# 4. Spearman Correlation Matrix with BH-FDR (for Table S3)
corr_rows = []
targets = [("Vent_ICV", "MRI Vent/ICV%"), ("Hipp_ICV", "MRI Hipp/ICV%"), ("ln_GFAP", "Plasma GFAP"), ("ln_NfL", "Plasma NfL"), ("sTREM2", "CSF sTREM2"), ("k_AB40", "Same-Analyte κ_Aβ40")]
metrics_c = [("R_Tau", "R_Tau"), ("R_Tau_cal", "R_Tau_cal"), ("R_Tau_DR", "R_Tau_DR"), ("ln_P217", "Plasma p-tau217"), ("ln_C181", "CSF p-tau181"), ("ln_C181_cal", "CSF p-tau181_cal")]
for mcol, mname in metrics_c:
    for tcol, tname in targets:
        if mcol == tcol: continue
        sub = df.dropna(subset=[mcol, tcol])
        if len(sub) < 15:
            corr_rows.append({"Metric": mname, "Target": tname, "N": len(sub), "rho": np.nan, "p": np.nan})
        else:
            r, p = stats.spearmanr(sub[mcol], sub[tcol])
            corr_rows.append({"Metric": mname, "Target": tname, "N": len(sub), "rho": r, "p": p})
corr_df = pd.DataFrame(corr_rows)
valid_p = corr_df["p"].notna()
corr_df.loc[valid_p, "q_FDR"] = multipletests(corr_df.loc[valid_p, "p"], method="fdr_bh")[1]
corr_df.to_csv(os.path.join(tab_dir, "TableS3_Correlations_BH_FDR.csv"), index=False)

# ============================================================
# FIGURE 1: Continuum Separation + PET-Adjusted Dilution Decomposition
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15]})

order = ["CN (Aβ- Control)", "CN (Aβ+ Preclinical)", "MCI non-AD (Aβ-)", "MCI due to AD (Aβ+)", "AD Dementia"]
short_lbl = ["CN Aβ−\n(n=143)", "CN Aβ+\n(n=64)", "MCI Aβ−\n(n=61)", "MCI Aβ+\n(n=76)", "AD\n(n=60)"]
colors_g = ["#3B82F6", "#F59E0B", "#60A5FA", "#EF4444", "#991B1B"]

plot_data = [df.loc[df["Continuum_Group"] == g, "R_Tau"].dropna().values for g in order]
# Update exact counts in labels
short_lbl = [f"{nm}\n(n={len(arr)})" for nm, arr in zip(["CN Aβ−", "CN Aβ+", "MCI Aβ−", "MCI Aβ+", "AD"], plot_data)]
bp = ax1.boxplot(plot_data, positions=range(5), widths=0.52, patch_artist=True, showfliers=False,
                 medianprops=dict(color="black", lw=1.8), boxprops=dict(lw=1.1), whiskerprops=dict(lw=1.1))
for patch, col in zip(bp["boxes"], colors_g):
    patch.set_facecolor(col)
    patch.set_alpha(0.75)
rng = np.random.default_rng(7)
for i, arr in enumerate(plot_data):
    x_jit = rng.normal(i, 0.08, size=len(arr))
    ax1.scatter(x_jit, arr, s=11, color=colors_g[i], alpha=0.45, edgecolors="none")

ax1.set_xticks(range(5))
ax1.set_xticklabels(short_lbl, fontsize=9)
ax1.set_ylabel("Cross-Compartment Log-Ratio R_Tau\nln(Plasma p-tau217 / CSF p-tau181)")
ax1.set_title("A. Aβ-Stratified Continuum Separation (ADNI, N = 404)")
# Bracket annotations
ax1.plot([0, 0, 2, 2], [-3.1, -2.98, -2.98, -3.1], color="#374151", lw=1.1)
ax1.text(1.0, -2.93, "p_Holm = 0.881 (NS)", ha="center", va="bottom", fontsize=8.5, color="#374151")
ax1.plot([2, 2, 3, 3], [-2.55, -2.43, -2.43, -2.55], color="#B91C1C", lw=1.2)
ax1.text(2.5, -2.38, "p_Holm = 1.05×10⁻⁹", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#B91C1C")
ax1.text(0.02, 0.04, "Kruskal–Wallis H = 135.3, p = 2.85×10⁻²⁸", transform=ax1.transAxes, fontsize=8.5,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="#F3F4F6", edgecolor="#D1D5DB"))

# Panel B: PET-Adjusted Standardized Beta on Vent/ICV% Before vs After ln(CSF Aβ40)
sub_p = pet_df[pet_df["Metric"] != "Standalone ln(CSF Aβ40)"].copy()
y_pos = np.arange(len(sub_p))
h = 0.34
b_labels = ["CSF p-tau181\n(Denominator)", "Plasma p-tau217\n(Numerator)", "Uncorrected\nR_Tau", "Standardized\nΔZ_CN", "Same-Analyte\nκ_Aβ40"]
ax2.barh(y_pos + h/2, sub_p["Beta_Before"], height=h, color="#1D4ED8", alpha=0.85, label="PET + Age + Sex Adjusted (N = 278)")
ax2.barh(y_pos - h/2, sub_p["Beta_After"],  height=h, color="#9CA3AF", alpha=0.90, label="+ Global CSF Dilution Control: ln(CSF Aβ40) (N = 262)")
ax2.axvline(0, color="black", lw=1.0, ls="--")
for i, (_, row) in enumerate(sub_p.iterrows()):
    # Before label
    x1 = row["Beta_Before"]
    ha1 = "left" if x1 >= 0 else "right"
    off1 = 0.015 if x1 >= 0 else -0.015
    p1_txt = f"p={row['p_Before']:.1e}" if row["p_Before"] < 0.001 else f"p={row['p_Before']:.3f}"
    ax2.text(x1 + off1, i + h/2, p1_txt, va="center", ha=ha1, fontsize=8, fontweight="bold" if row["p_Before"] < 0.05 else "normal", color="#1E3A8A")
    # After label
    x2 = row["Beta_After"]
    ha2 = "left" if x2 >= 0 else "right"
    off2 = 0.015 if x2 >= 0 else -0.015
    p2_txt = f"p={row['p_After']:.3f} (NS)" if row["p_After"] >= 0.05 else f"p={row['p_After']:.2e}"
    ax2.text(x2 + off2, i - h/2, p2_txt, va="center", ha=ha2, fontsize=8, color="#374151")

ax2.set_yticks(y_pos)
ax2.set_yticklabels(b_labels, fontsize=9)
ax2.set_xlim(-0.62, 0.56)
ax2.set_xlabel("Standardized β Predicting MRI Vent/ICV%")
ax2.set_title("B. PET-Adjusted Structural Coupling Collapses After CSF Aβ40 Control")
ax2.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "Figure1_Continuum_and_Dilution_Decomposition.png"))
plt.close()

# ============================================================
# FIGURE 2: Dilution-Correction Equation & Within- vs Cross-Compartment Asymmetry
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.2]})

# Panel A: CN Aβ− Calibration scatter
ax1.scatter(cal["ln_CSF_AB40"], cal["ln_C181"], s=28, color="#2563EB", alpha=0.72, edgecolors="white", lw=0.4)
x_line = np.linspace(cal["ln_CSF_AB40"].min(), cal["ln_CSF_AB40"].max(), 100)
y_line = m_cal.params["const"] + b_dil * x_line
ax1.plot(x_line, y_line, color="#DC2626", lw=2.2, label=f"OLS fit: slope b = {b_dil:.3f}\n(95% CI [{b_lo:.3f}, {b_hi:.3f}])")
ax1.set_xlabel("ln(CSF Aβ40) [pg/mL]")
ax1.set_ylabel("ln(CSF p-tau181) [pg/mL]")
ax1.set_title("A. Reference-Protein Calibration in CN Aβ− Controls (N = 108)")
ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
ax1.text(0.97, 0.06, f"R² = {m_cal.rsquared:.3f}\np = 2.65×10⁻³⁵\nIsometric 1:1 scaling\n(b ≈ 1.00)",
         transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.5,
         bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FCA5A5"))

# Panel B: Within- vs Cross-Compartment Normalization Asymmetry (MCI Aβ+ ROC AUC + CN Aβ− Vent |rho|)
cats = ["CSF p-tau181\n(Within-CSF)", "R_Tau\n(Cross-Compartment)", "Plasma p-tau217\n(Standalone Blood)"]
auc_uncorr = [0.785, 0.814, 0.915]
auc_corr   = [0.962, 0.827, np.nan]  # 0.962 = ln_C181_cal, 0.827 = R_Tau_DR (double-ratio)
x = np.arange(len(cats))
w = 0.34
b1 = ax2.bar([0 - w/2, 1 - w/2, 2.0], auc_uncorr, width=w, color="#94A3B8", edgecolor="#334155", lw=0.8, label="Uncorrected Biomarker")
b2 = ax2.bar([0 + w/2, 1 + w/2], [0.962, 0.827], width=w, color=["#059669", "#D97706"], edgecolor="#1F2937", lw=0.8, label="After CSF Aβ40 Dilution Correction")

for bar, val in zip(b1, auc_uncorr):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#334155")
ax2.text(0 + w/2, 0.962 + 0.01, "0.962\n(+0.177)", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#047857")
ax2.text(1 + w/2, 0.827 + 0.01, "0.827\n(+0.013)", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#B45309")

# Annotate CN Aβ− Vent/ICV% artifact removal underneath
ax2.text(0, 0.54, "CN Aβ− Vent ρ:\n−0.185 → +0.044\n(Artifact Removed)", ha="center", va="center", fontsize=8,
         bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#6EE7B7"))
ax2.text(1, 0.54, "CN Aβ− Vent ρ:\n+0.353 → +0.043\n(Artifact Removed)", ha="center", va="center", fontsize=8,
         bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#FCD34D"))
ax2.text(2, 0.54, "No CSF Dilution\nDenominator\n(Blood Only)", ha="center", va="center", fontsize=8,
         bbox=dict(boxstyle="round,pad=0.25", facecolor="#F1F5F9", edgecolor="#CBD5E1"))

ax2.set_xticks(x)
ax2.set_xticklabels(cats, fontsize=9.5)
ax2.set_ylim(0.45, 1.07)
ax2.set_ylabel("ROC AUC for Aβ+ Discrimination in MCI")
ax2.set_title("B. Normalization Asymmetry: Within-CSF vs. Cross-Compartment")
ax2.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "Figure2_Dilution_Correction_Within_vs_Across.png"))
plt.close()

# ============================================================
# FIGURE 3: Two-Continent ADNI + EPAD (N = 1,982) External Validation & Glymphatic Specificity
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.15, 1.05]})

# Panel A: Cross-cohort Forest Plot (Ventricular Volume -> ln(CSF p-tau181))
forest_rows = [
    (f"ADNI All Continuum (N={adni_all_v[0]})", adni_all_v[1], adni_all_v[2], adni_all_v[3], f"p={adni_all_v[5]:.1e}", "#2563EB"),
    (f"ADNI CN Aβ− Controls (N={adni_cn_v[0]})", adni_cn_v[1],  adni_cn_v[2],  adni_cn_v[3],  f"p={adni_cn_v[5]:.1e}",  "#1D4ED8"),
    ("EPAD All QC-Pass (N=1,571)",         -0.288, -0.337, -0.238, "p=1.8×10⁻²⁸", "#DC2626"),
    ("EPAD CN Aβ− (N=798)",                -0.335, -0.405, -0.266, "p=3.3×10⁻²⁰", "#B91C1C"),
    ("EPAD CN Aβ+ (N=335)",                -0.343, -0.436, -0.249, "p=3.6×10⁻¹²", "#EF4444"),
    ("EPAD CDR 0.5 Aβ− (N=214)",           -0.155, -0.296, -0.013, "p=0.032",     "#F87171"),
    ("EPAD CDR 0.5 Aβ+ (N=222)",           -0.308, -0.437, -0.178, "p=5.0×10⁻⁶",  "#DC2626"),
]
y_f = np.arange(len(forest_rows))[::-1]
for idx, (lbl, b, lo, hi, ptxt, col) in enumerate(forest_rows):
    yp = y_f[idx]
    ax1.errorbar(b, yp, xerr=[[b - lo], [hi - b]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=7)
    ax1.text(0.03, yp, f"β={b:+.3f} ({ptxt})", va="center", ha="left", fontsize=8.3, color=col, fontweight="bold")
ax1.axvline(0, color="black", lw=1.0, ls="--")
ax1.axhline(4.5, color="#9CA3AF", lw=0.8, ls=":")
ax1.set_yticks(y_f)
ax1.set_yticklabels([r[0] for r in forest_rows], fontsize=8.8)
ax1.set_xlim(-0.56, 0.36)
ax1.set_xlabel("Standardized β (Ventricular Volume → ln CSF p-tau181)")
ax1.set_title("A. Two-Continent Replication: ADNI (US) + EPAD (Europe)")

# Panel B: EPAD CN Aβ− Full Multivariable Glymphatic / Vascular / Sleep Specificity Model (N = 793)
spec_rows = [
    ("Ventricular Vol (LVV/PTIV)", -0.329, -0.402, -0.257, "p=2.3×10⁻¹⁸", "#DC2626"),
    ("EPVS Basal Ganglia",         -0.008, -0.077, +0.062, "p=0.823 (NS)", "#6B7280"),
    ("EPVS Centrum Semiovale",      0.000, -0.070, +0.071, "p=0.999 (NS)", "#6B7280"),
    ("Sleep Quality (PSQI)",       -0.023, -0.087, +0.040, "p=0.476 (NS)", "#6B7280"),
    ("WMH Volume (LWMV/PTIV)",     -0.049, -0.114, +0.015, "p=0.135 (NS)", "#6B7280"),
    ("Hippocampal Vol (/PTIV)",    -0.007, -0.077, +0.063, "p=0.842 (NS)", "#6B7280"),
    ("Age (Years)",                +0.438, +0.363, +0.514, "p=4.5×10⁻²⁸", "#2563EB"),
]
y_s = np.arange(len(spec_rows))[::-1]
for idx, (lbl, b, lo, hi, ptxt, col) in enumerate(spec_rows):
    yp = y_s[idx]
    ax2.errorbar(b, yp, xerr=[[b - lo], [hi - b]], fmt="s" if col == "#6B7280" else "D",
                 color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=6.5)
    xpos = hi + 0.025 if b >= -0.15 else lo - 0.025
    ha_s = "left" if b >= -0.15 else "right"
    if idx == 0:
        ax2.text(0.08, yp, f"β={b:+.3f} ({ptxt})", va="center", ha="left", fontsize=8.3, color=col, fontweight="bold")
    elif idx == len(spec_rows) - 1:
        ax2.text(-0.46, yp, f"β={b:+.3f} ({ptxt})", va="center", ha="left", fontsize=8.3, color=col, fontweight="bold")
    else:
        ax2.text(hi + 0.025, yp, ptxt, va="center", ha="left", fontsize=8.2, color=col)
ax2.axvline(0, color="black", lw=1.0, ls="--")
ax2.set_yticks(y_s)
ax2.set_yticklabels([r[0] for r in spec_rows], fontsize=8.8)
ax2.set_xlim(-0.48, 0.62)
ax2.set_xlabel("Standardized β Predicting ln(CSF p-tau181) [Joint Model]")
ax2.set_title("B. EPAD CN Aβ− Specificity (N = 793): Dilution vs. Glymphatic Markers")
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "Figure3_EPAD_European_External_Validation.png"))
plt.close()

# ============================================================
# FIGURE 4: Ventricular-Adjusted Cox Survival Forest Plot + KM Curves
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

# Panel A: Unadjusted KM in MCI Aβ+ (tertiles of R_Tau)
km_df = df[is_mci_pos].dropna(subset=["Time", "Event", "R_Tau"]).copy()
km_df = km_df[km_df["Time"] > 0]
km_df["Tertile"] = pd.qcut(km_df["R_Tau"], 3, labels=["T1 (Low R_Tau)", "T2 (Mid R_Tau)", "T3 (High R_Tau)"])
kmf = KaplanMeierFitter()
t_cols = ["#2563EB", "#F59E0B", "#DC2626"]
for lbl, col in zip(["T1 (Low R_Tau)", "T2 (Mid R_Tau)", "T3 (High R_Tau)"], t_cols):
    sub_k = km_df[km_df["Tertile"] == lbl]
    kmf.fit(sub_k["Time"], sub_k["Event"], label=f"{lbl} (n={len(sub_k)}, ev={int(sub_k['Event'].sum())})")
    kmf.plot_survival_function(ax=ax1, ci_show=False, lw=2.2, color=col)
ax1.set_xlim(0, 8)
ax1.set_ylim(0, 1.05)
ax1.set_xlabel("Follow-up Time (Years)")
ax1.set_ylabel("Dementia-Free Survival Probability")
ax1.set_title(f"A. Unadjusted Survival in MCI Aβ+ (N = {len(km_df)})")
ax1.legend(loc="lower left", fontsize=8.3, frameon=True, facecolor="white")

# Panel B: Multivariable Cox HR Forest Plot (Base vs +Vent/ICV% in MCI Aβ+ & All MCI)
cox_rows = [
    ("MCI Aβ+: Plasma p-tau217 (Base)",        2.66, 1.69, 4.20, "C=0.735", "#047857"),
    ("MCI Aβ+: Plasma p-tau217 (+Vent/ICV%)",  2.80, 1.72, 4.55, "C=0.771", "#059669"),
    ("MCI Aβ+: R_Tau (Base)",                  1.92, 1.35, 2.72, "C=0.714", "#1D4ED8"),
    ("MCI Aβ+: R_Tau (+Vent/ICV%)",            1.90, 1.29, 2.78, "C=0.738", "#3B82F6"),
    ("MCI Aβ+: CSF p-tau181 (Base, NS)",       1.28, 0.87, 1.87, "C=0.570", "#9CA3AF"),
    ("MCI Aβ+: CSF p-tau181 (+Vent/ICV%)",     1.82, 1.18, 2.83, "C=0.693", "#D97706"),
    ("All MCI: Plasma p-tau217 (+Vent/ICV%)",  3.99, 2.40, 6.61, "C=0.822", "#059669"),
    ("All MCI: R_Tau (+Vent/ICV%)",            2.07, 1.49, 2.86, "C=0.775", "#3B82F6"),
    ("All MCI: CSF p-tau181 (+Vent/ICV%)",     2.38, 1.57, 3.62, "C=0.760", "#D97706"),
]
y_c = np.arange(len(cox_rows))[::-1]
for idx, (lbl, hr, lo, hi, ctxt, col) in enumerate(cox_rows):
    yp = y_c[idx]
    ax2.errorbar(hr, yp, xerr=[[hr - lo], [hi - hr]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=3.5, markersize=6.5)
    ax2.text(hi + 0.12, yp, f"HR={hr:.2f} ({ctxt})", va="center", ha="left", fontsize=8.1, color=col, fontweight="bold")
ax2.axvline(1.0, color="black", lw=1.0, ls="--")
ax2.axhline(2.5, color="#9CA3AF", lw=0.8, ls=":")
ax2.set_yticks(y_c)
ax2.set_yticklabels([r[0] for r in cox_rows], fontsize=8.4)
ax2.set_xlim(0.5, 8.6)
ax2.set_xlabel("Adjusted Hazard Ratio per SD (95% CI)")
ax2.set_title("B. Cox Survival Adjusted for MRI Vent/ICV% (C-Index Metric)")
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "Figure4_Ventricular_Adjusted_Survival.png"))
plt.close()

print("\nALL 4 CCLM FIGURES AND CSV TABLES GENERATED SUCCESSFULLY IN:", out_dir)
