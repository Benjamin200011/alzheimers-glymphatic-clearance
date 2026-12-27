# CSF Volumetric Dilution in Cross-Compartmental Plasma-to-CSF Tau Ratios Across the Alzheimer’s Continuum (ADNI + EPAD, N = 1,982)

Reproducible analysis scripts, aggregate statistical tables, and 300-DPI figures for:

> **Otuya BG (2026).** *Cerebrospinal Fluid Volumetric Dilution Confounds Cross-Compartmental Plasma-to-CSF Tau Ratios Across the Alzheimer’s Continuum: Calibration via CSF Aβ40 and External Validation in 1,982 Participants.* (Submitted to *Clinical Chemistry and Laboratory Medicine*).

## Key Findings
1. **Macro-CSF Volumetric Dilution Decomposition (ADNI, n = 411):** PET-adjusted ventricular associations of `R_Tau = ln(Plasma p-tau217 / CSF p-tau181)` (β = +0.301, p = 2.78×10⁻⁶, q_FDR = 3.33×10⁻⁶) collapse completely once global CSF protein dilution (`ln CSF Aβ40`) is controlled (β = +0.012, p = 0.868).
2. **Two-Continent External Replication (EPAD LCS v.IMI, n = 1,571):** Head-size-normalized ventricular volume (`LVV/PTIV`) inversely dilutes Roche Elecsys CSF p-tau181 (β = −0.288, p = 1.76×10⁻²⁸) and CSF t-tau (p = 1.66×10⁻²⁷), with nearly identical `CN Aβ−` slopes across Europe (β = −0.335, p = 3.27×10⁻²⁰, n = 798) and North America (β = −0.341, p = 4.68×10⁻⁵, n = 131). Enlarged perivascular spaces (`EPSBG` p = 0.823; `EPSCS` p = 0.999), sleep quality (`PSQI` p = 0.476), and 1-year longitudinal ventricular change (n = 270, p = 0.912) are all null.
3. **Within- vs. Cross-Compartment CSF Aβ40 Calibration Equation:** In ADNI `CN Aβ−` controls (n = 108), CSF p-tau181 scales 1:1 with CSF Aβ40 (slope *b* = 0.9873, *R*² = 0.767, p = 2.65×10⁻³⁵). Applying `ln(CSF p-tau181)_cal = ln(CSF p-tau181) − 0.9873 × [ln(CSF Aβ40) − 9.7677]` removes ventricular bias and elevates within-CSF MCI Aβ+ ROC AUC from **0.785 to 0.962**, whereas double-ratio correction of `R_Tau` (0.814 → 0.827) remains inferior to standalone plasma p-tau217 (0.915).
4. **Ventricular-Adjusted Cox Survival:** `R_Tau` survives `Vent/ICV%` adjustment in MCI Aβ+ (HR = 1.90, p = 0.001, C = 0.738), ventricular adjustment rescues standalone CSF p-tau181 (HR = 1.28 [p = 0.210] → 1.82 [p = 0.007]), and standalone plasma p-tau217 remains strongest (HR = 2.80, C = 0.771).

## Data Governance
No individual-level patient data are hosted in this repository in compliance with ADNI (https://adni.loni.usc.edu/) and EPAD LCS v.IMI / ADDI (DOI: `10.34688/epadlcs_v.imi_20.10.30`) Data Use Agreements. Only reproducible code, aggregate summary tables, and publication figures are archived.
