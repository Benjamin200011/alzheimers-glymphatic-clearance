"""
EPAD LCS v.IMI External Validation Script (Run inside ADDI AD Workbench)
Dataset DOI: 10.34688/epadlcs_v.imi_20.10.30
Replicates Roche Elecsys CSF p-tau181 / t-tau inverse ventricular dilution (LVV/PTIV)
and tests glymphatic/vascular/sleep specificity (EPSBG, EPSCS, PSQI, WMH, Hipp) in CN Aβ−.
"""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

base = "/home/jovyan/work/EPAD_Dataset/clinical/"
csf  = pd.read_csv(base + "v_imi_epadlcs_csf.csv", low_memory=False)
vol  = pd.read_csv(base + "v_imi_epadlcs_volumetric.csv", low_memory=False)
demo = pd.read_csv(base + "v_imi_epadlcs_socio_demographics.csv", low_memory=False)
cdr  = pd.read_csv(base + "v_imi_epadlcs_cdr.csv", low_memory=False)
apoe = pd.read_csv(base + "v_imi_epadlcs_apoe.csv", low_memory=False)
psqi = pd.read_csv(base + "v_imi_epadlcs_psqi.csv", low_memory=False)
rad  = pd.read_csv(base + "v_imi_epadlcs_radiological_read.csv", low_memory=False)

for col in ["ptau_result", "ttau_result", "abeta_1_42_result"]:
    csf[col + "_num"] = pd.to_numeric(csf[col].astype(str).str.replace(r"[<>]", "", regex=True).str.strip(), errors="coerce")

v1 = (
    csf[csf["visit"] == "V1"][["patient_id", "ptau_result_num", "ttau_result_num", "abeta_1_42_result_num"]]
    .merge(vol[vol["visit"] == "V1"][["patient_id", "LVV", "LVVQC", "PTIV", "PTIVQC", "LBV", "LHVL", "LHVR", "LWMV"]], on="patient_id", how="inner")
    .merge(demo[["patient_id", "age_years", "biological_sex", "years_education"]], on="patient_id", how="left")
    .merge(cdr[cdr["visit"] == "V1"][["patient_id", "cdr_global_score", "cdr_sum_of_box"]], on="patient_id", how="left")
    .merge(apoe[["patient_id", "apoe_result"]], on="patient_id", how="left")
    .merge(psqi[psqi["visit"] == "V1"][["patient_id", "psqi_total"]], on="patient_id", how="left")
    .merge(rad[rad["visit"] == "V1"][["patient_id", "EPSBG", "EPSCS", "FSD", "FSPV"]], on="patient_id", how="left")
)
for c in ["LVV", "PTIV", "LBV", "LHVL", "LHVR", "LWMV", "age_years", "cdr_global_score", "psqi_total", "EPSBG", "EPSCS"]:
    v1[c] = pd.to_numeric(v1[c], errors="coerce")

v1 = v1[(v1["LVVQC"] == "Pass") & (v1["PTIVQC"] == "Pass") & (v1["LVV"] > 0) & (v1["PTIV"] > 0)].copy()
v1["Vent_norm"]  = (v1["LVV"] / v1["PTIV"]) / 1000.0
v1["Hipp_norm"]  = ((v1["LHVL"] + v1["LHVR"]) / v1["PTIV"]) / 1000.0
v1["WMH_norm"]   = (v1["LWMV"] / v1["PTIV"]) / 1000.0
v1["ln_ptau181"] = np.log(v1["ptau_result_num"].where(v1["ptau_result_num"] > 0))
v1["ln_ttau"]    = np.log(v1["ttau_result_num"].where(v1["ttau_result_num"] > 0))
v1["ln_abeta42"] = np.log(v1["abeta_1_42_result_num"].where(v1["abeta_1_42_result_num"] > 0))
v1["sex_male"]   = v1["biological_sex"].astype(str).str.lower().str.startswith("m").astype(int)
v1["apoe4_pos"]  = v1["apoe_result"].astype(str).str.contains("4", na=False).astype(int)
v1["AB_pos"]     = (v1["abeta_1_42_result_num"] < 1000).astype(int)

core = v1.dropna(subset=["ln_ptau181", "Vent_norm", "age_years", "abeta_1_42_result_num", "cdr_global_score"]).copy()
cn_neg = core[(core["cdr_global_score"] == 0) & (core["AB_pos"] == 0)].copy()

for lbl, sub, xcols in [
    ("ALL EPAD (n=1,571)", core, ["Vent_norm", "ln_abeta42", "age_years", "sex_male", "apoe4_pos"]),
    ("CN Aβ− (n=798)", cn_neg, ["Vent_norm", "age_years", "sex_male", "apoe4_pos"]),
    ("CN Aβ− Joint Specificity (n=793)", cn_neg, ["Vent_norm", "EPSBG", "EPSCS", "psqi_total", "WMH_norm", "Hipp_norm", "age_years", "sex_male", "apoe4_pos"]),
]:
    d = sub.dropna(subset=["ln_ptau181"] + xcols).copy()
    X = d[xcols].copy()
    for c in X.columns:
        if X[c].nunique() > 2: X[c] = (X[c] - X[c].mean()) / X[c].std()
    y = (d["ln_ptau181"] - d["ln_ptau181"].mean()) / d["ln_ptau181"].std()
    m = sm.OLS(y, sm.add_constant(X)).fit()
    print(f"{lbl}: N={len(d)}, beta(Vent_norm)={m.params['Vent_norm']:+.3f}, t={m.tvalues['Vent_norm']:+.2f}, p={m.pvalues['Vent_norm']:.2e}")
