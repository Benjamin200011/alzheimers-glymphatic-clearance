import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from lifelines import CoxPHFitter
from sklearn.metrics import roc_auc_score

master_path = r"c:\Users\otuya\Downloads\Papers for publication\Under consideration\alzheimers-glymphatic_files\data-20261119T152706Z-1-001\data\MASTER_ADNI_Continuum_Matched.csv"
df = pd.read_csv(master_path, low_memory=False)

# Prepare clean variables
df["R_Tau"]        = df["M2_Damkohler_Tau"]
df["ln_P217"]      = df["B1_Plasma_pT217_only"]
df["ln_C181"]      = df["B2_CSF_pT181_only"]
df["k_AB40"]       = df["M4_SameAnalyte_AB40"]
df["ln_CSF_AB40"]  = np.log(pd.to_numeric(df["ABETA40_CSF"], errors="coerce").where(lambda x: x > 0))
df["ln_P_AB40"]    = np.log(pd.to_numeric(df["AB40_F_clean"], errors="coerce").where(lambda x: x > 0))
df["ln_GFAP"]      = np.log(pd.to_numeric(df["GFAP_Q_clean"], errors="coerce").where(lambda x: x > 0))
df["Vent_ICV"]     = pd.to_numeric(df["Ventricular_ICV_Pct"], errors="coerce")
df["Age"]          = pd.to_numeric(df["AGE_num"], errors="coerce")
df["Educ"]         = pd.to_numeric(df["PTEDUCAT"], errors="coerce")
df["APOE4"]        = pd.to_numeric(df["APOE4_num"], errors="coerce")
sex_col = "PTGENDER" if "PTGENDER" in df.columns else [c for c in df.columns if "gender" in c.lower() or "sex" in c.lower()][0]
df["Sex_Male"]     = df[sex_col].astype(str).str.lower().str.startswith("m").astype(int)

print("Continuum_Group values:", df["Continuum_Group"].value_counts(dropna=False).to_dict())

# Match Continuum_Group labels flexibly (handles unicode β / − or ASCII)
g_str = df["Continuum_Group"].astype(str)
is_cn_neg  = g_str.str.contains("CN", case=False) & (g_str.str.contains("-") | g_str.str.contains("−"))
is_cn_pos  = g_str.str.contains("CN", case=False) & g_str.str.contains(r"\+")
is_mci_neg = g_str.str.contains("MCI", case=False) & (g_str.str.contains("-") | g_str.str.contains("−"))
is_mci_pos = g_str.str.contains("MCI", case=False) & g_str.str.contains(r"\+")
is_ad      = g_str.str.contains("AD", case=False) & ~g_str.str.contains("MCI", case=False) & ~g_str.str.contains("CN", case=False)

# 1. CALIBRATE THE DILUTION-CORRECTION EQUATION IN CN Aβ−
cn_neg = df[is_cn_neg].copy()
cal_df = cn_neg.dropna(subset=["ln_C181", "ln_CSF_AB40"]).copy()
m_cal = sm.OLS(cal_df["ln_C181"], sm.add_constant(cal_df["ln_CSF_AB40"])).fit()
b_dil = m_cal.params["ln_CSF_AB40"]
b_lo, b_hi = m_cal.conf_int().loc["ln_CSF_AB40"]
mu_ab40 = cal_df["ln_CSF_AB40"].mean()
print("=== 1. DILUTION CALIBRATION EQUATION IN CN Aβ− ===")
print(f"  N(CN Aβ− with CSF Aβ40) = {len(cal_df)}")
print(f"  ln(CSF p-tau181) = {m_cal.params['const']:.4f} + {b_dil:.4f} * ln(CSF Aβ40)  (95% CI [{b_lo:.4f}, {b_hi:.4f}], R2={m_cal.rsquared:.3f}, p={m_cal.pvalues['ln_CSF_AB40']:.2e})")
print(f"  Mean ln(CSF Aβ40) in CN Aβ− = {mu_ab40:.4f} (geometric mean = {np.exp(mu_ab40):.1f} pg/mL)")

# Construct dilution-corrected indices
# (a) Regression-calibrated CSF p-tau181 & R_Tau_cal
df["ln_C181_cal"]  = df["ln_C181"] - b_dil * (df["ln_CSF_AB40"] - mu_ab40)
df["R_Tau_cal"]    = df["ln_P217"] - df["ln_C181_cal"]
# (b) Simple unit-slope ratio: ln(Plasma p-tau217 / CSF p-tau181) + ln(CSF Aβ40) [= ln(P217 / (C181/AB40_CSF))]
df["R_Tau_CSFnorm"] = df["R_Tau"] + (df["ln_CSF_AB40"] - mu_ab40)
# (c) Double-ratio (dividing by same-analyte Aβ40 ratio): ln(P217/C181) - ln(P_AB40/C_AB40)
df["R_Tau_DR"]     = df["R_Tau"] - df["k_AB40"]

print("\n=== 2. BEFORE vs AFTER DILUTION CORRECTION: ARTIFACT REMOVAL (Vent/ICV%) & DIAGNOSTIC AUC (Aβ+ vs Aβ−) ===")
df["AB_pos"] = (is_cn_pos | is_mci_pos | is_ad).astype(float)
df.loc[df["Continuum_Group"].isna(), "AB_pos"] = np.nan

for col, label in [
    ("R_Tau",         "Uncorrected R_Tau = ln(P217/C181)"),
    ("R_Tau_cal",     "Calibrated R_Tau_cal (b_CN*ln_CSFAB40)"),
    ("R_Tau_CSFnorm", "Unit-slope R_Tau + ln(CSF Aβ40)"),
    ("R_Tau_DR",      "Double-Ratio R_Tau - κ_Aβ40"),
    ("ln_P217",       "Standalone ln(Plasma p-tau217)"),
    ("ln_C181",       "Standalone ln(CSF p-tau181)"),
    ("ln_C181_cal",   "Dilution-Corrected ln(CSF p-tau181)"),
]:
    # Vent/ICV% correlation in CN Aβ−
    s_cn = df[is_cn_neg].dropna(subset=[col, "Vent_ICV"])
    r_cn, p_cn = stats.spearmanr(s_cn[col], s_cn["Vent_ICV"])
    # Vent/ICV% correlation in ALL
    s_all = df.dropna(subset=[col, "Vent_ICV"])
    r_all, p_all = stats.spearmanr(s_all[col], s_all["Vent_ICV"])
    # AUC for Aβ+ vs Aβ− in Non-Demented (CN + MCI)
    s_nd = df[is_cn_neg | is_cn_pos | is_mci_neg | is_mci_pos].dropna(subset=[col, "AB_pos"])
    auc_nd = roc_auc_score(s_nd["AB_pos"], s_nd[col])
    # AUC within MCI (MCI Aβ+ vs MCI Aβ−)
    s_mci = df[is_mci_neg | is_mci_pos].dropna(subset=[col, "AB_pos"])
    auc_mci = roc_auc_score(s_mci["AB_pos"], s_mci[col])
    print(f"  {label:40s} | CN Aβ− Vent rho={r_cn:+.3f} (p={p_cn:.2e}, N={len(s_cn):3d}) | All Vent rho={r_all:+.3f} | AUC(ND)={auc_nd:.3f} | AUC(MCI)={auc_mci:.3f}")

print("\n=== 3. DECISIVE TEST 1: DOES COX SURVIVAL SURVIVE Vent/ICV% & ln(CSF Aβ40) ADJUSTMENT? ===")
def run_cox_suite(sub_df, cohort_name, predictors):
    print(f"\n--- Cohort: {cohort_name} ---")
    for pred in predictors:
        for mode, extra in [("Base (Age+Sex+APOE+Educ)", []),
                            ("+ Vent/ICV%", ["Vent_ICV"]),
                            ("+ ln(CSF Aβ40)", ["ln_CSF_AB40"]),
                            ("+ Vent/ICV% + ln(CSF Aβ40)", ["Vent_ICV", "ln_CSF_AB40"])]:
            cols = ["Time", "Event", pred, "Age", "Sex_Male", "APOE4", "Educ"] + extra
            d = sub_df[cols].dropna().copy()
            d = d[d["Time"] > 0]
            if len(d) < 30 or d["Event"].sum() < 10:
                print(f"  {pred:15s} | {mode:28s} | N={len(d):3d}, Ev={int(d['Event'].sum()):2d} (underpowered)")
                continue
            for c in [pred, "Age", "Educ"] + extra:
                d[c] = (d[c] - d[c].mean()) / d[c].std()
            cph = CoxPHFitter()
            cph.fit(d, duration_col="Time", event_col="Event")
            hr = np.exp(cph.params_[pred])
            lo = np.exp(cph.confidence_intervals_.loc[pred, "95% lower-bound"])
            hi = np.exp(cph.confidence_intervals_.loc[pred, "95% upper-bound"])
            p  = cph.summary.loc[pred, "p"]
            print(f"  {pred:15s} | {mode:28s} | N={len(d):3d}, Ev={int(d['Event'].sum()):2d} | HR={hr:.2f} ({lo:.2f}-{hi:.2f}), p={p:.2e} | C={cph.concordance_index_:.3f} | AIC={cph.AIC_partial_:.1f}")

nd_df   = df[is_cn_neg | is_cn_pos | is_mci_neg | is_mci_pos].copy()
mci_df  = df[is_mci_neg | is_mci_pos].copy()
mci_pos = df[is_mci_pos].copy()

preds = ["R_Tau", "R_Tau_cal", "R_Tau_DR", "ln_P217", "ln_C181"]
run_cox_suite(nd_df,   "All Non-Demented", preds)
run_cox_suite(mci_df,  "All MCI",          preds)
run_cox_suite(mci_pos, "MCI Aβ+",          preds)

print("\n=== 4. DECISIVE TEST 2: FORMAL PAIRED BOOTSTRAP DIFFERENCE TEST (GFAP & VENT MEDIATION: R_Tau vs ln_P217) ===")
med_cols = ["ADAS13_Slope_Yr", "R_Tau", "ln_P217", "ln_GFAP", "Vent_ICV", "Age", "Sex_Male", "APOE4", "Educ"]
md = df[med_cols].dropna().copy()
print(f"  Paired mediation sample (complete for both R_Tau and ln_P217): N = {len(md)}")
# Standardize continuous variables
for c in ["ADAS13_Slope_Yr", "R_Tau", "ln_P217", "ln_GFAP", "Vent_ICV", "Age", "Educ"]:
    md[c] = (md[c] - md[c].mean()) / md[c].std()

covs = ["Age", "Sex_Male", "APOE4", "Educ"]
def compute_parallel_med(d, xcol):
    # Path a1: X -> GFAP
    a1 = sm.OLS(d["ln_GFAP"], sm.add_constant(d[[xcol] + covs])).fit().params[xcol]
    # Path a2: X -> Vent
    a2 = sm.OLS(d["Vent_ICV"], sm.add_constant(d[[xcol] + covs])).fit().params[xcol]
    # Path b1, b2, c': X + GFAP + Vent -> Y
    my = sm.OLS(d["ADAS13_Slope_Yr"], sm.add_constant(d[[xcol, "ln_GFAP", "Vent_ICV"] + covs])).fit()
    b1, b2, cprime = my.params["ln_GFAP"], my.params["Vent_ICV"], my.params[xcol]
    # Total effect c
    c_tot = sm.OLS(d["ADAS13_Slope_Yr"], sm.add_constant(d[[xcol] + covs])).fit().params[xcol]
    ind1 = a1 * b1
    ind2 = a2 * b2
    return c_tot, ind1, ind2, ind1 + ind2, ind1 / c_tot, (ind1 + ind2) / c_tot

pt_r = compute_parallel_med(md, "R_Tau")
pt_p = compute_parallel_med(md, "ln_P217")
print(f"  Point est R_Tau  : Total={pt_r[0]:+.3f}, ind_GFAP={pt_r[1]:+.3f} ({pt_r[4]*100:.1f}%), ind_Vent={pt_r[2]:+.3f}, ind_Tot={pt_r[3]:+.3f} ({pt_r[5]*100:.1f}%)")
print(f"  Point est ln_P217: Total={pt_p[0]:+.3f}, ind_GFAP={pt_p[1]:+.3f} ({pt_p[4]*100:.1f}%), ind_Vent={pt_p[2]:+.3f}, ind_Tot={pt_p[3]:+.3f} ({pt_p[5]*100:.1f}%)")

rng = np.random.default_rng(42)
n_boot = 2000
arr = md.reset_index(drop=True)
n = len(arr)
diffs_gfap, diffs_tot, diffs_pct_gfap, diffs_pct_tot = [], [], [], []
ind_r_gfap, ind_p_gfap = [], []
for _ in range(n_boot):
    idx = rng.integers(0, n, size=n)
    b = arr.iloc[idx]
    r_res = compute_parallel_med(b, "R_Tau")
    p_res = compute_parallel_med(b, "ln_P217")
    ind_r_gfap.append(r_res[1])
    ind_p_gfap.append(p_res[1])
    diffs_gfap.append(r_res[1] - p_res[1])
    diffs_tot.append(r_res[3] - p_res[3])
    diffs_pct_gfap.append((r_res[4] - p_res[4]) * 100.0)
    diffs_pct_tot.append((r_res[5] - p_res[5]) * 100.0)

def ci_p(vals, name):
    v = np.array(vals)
    lo, hi = np.percentile(v, [2.5, 97.5])
    p_two = 2 * min(np.mean(v <= 0), np.mean(v >= 0))
    print(f"  {name:38s}: mean={v.mean():+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], boot_p={p_two:.4f}")

ci_p(ind_r_gfap,     "ind_GFAP(R_Tau)")
ci_p(ind_p_gfap,     "ind_GFAP(ln_P217)")
ci_p(diffs_gfap,     "DIFF ind_GFAP (R_Tau - ln_P217)")
ci_p(diffs_tot,      "DIFF ind_Total (R_Tau - ln_P217)")
ci_p(diffs_pct_gfap, "DIFF %Med_GFAP (R_Tau - ln_P217) %")
ci_p(diffs_pct_tot,  "DIFF %Med_Total (R_Tau - ln_P217) %")
