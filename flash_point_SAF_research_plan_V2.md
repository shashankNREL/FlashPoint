# Flash Point Prediction for Synthetic Aviation Fuels (SAF)
## Research & Implementation Plan

---

## 1. Context and Motivation

Flash point (FP) is a critical safety and certification property for aviation turbine fuels. For synthetic aviation fuels (SAF), ASTM D7566 governs the specification of turbine fuels containing synthesized hydrocarbons. SAF blending components — produced via Fischer-Tropsch synthesis, hydroprocessed esters and fatty acids (HEFA), alcohol-to-jet (ATJ), or direct sugar-to-hydrocarbon (DSHC) routes — often differ significantly in composition from conventional Jet-A/Jet-A1, and their FP must be verified at batch origination.

Predictive models are valuable because:

- Experimental FP measurement (ASTM D56, D93, D3828, D7094) requires physical samples and is time-consuming.
- During fuel design or formulation screening, hundreds of candidate compositions may need to be evaluated.
- Computational models can pre-screen compositions before synthesis, reducing experimental burden in the ASTM D4054 qualification pathway.

SAF relevant to this effort contains four hydrocarbon classes:

| Class | Examples |
|---|---|
| n-Paraffins | n-C10 to n-C16 (decane, dodecane, tetradecane, hexadecane) |
| iso-Paraffins | 2,2,4-trimethylpentane, isododecane, farnesane (2,6,10-trimethyldodecane) |
| Cycloalkanes (naphthenes) | Decalin, methylcyclohexane, propylcyclohexane |
| Aromatics | Toluene, o/m/p-xylene, naphthalene, trimethylbenzenes |

---

## 2. Theoretical Background

### 2.1 The Flash Point as a Physical Observable

Flash point is the lowest temperature at which the vapor–air mixture above a liquid ignites transiently (closed cup). It is governed by:

1. **Vapor–liquid equilibrium (VLE):** The partial pressures of fuel components must reach the lower flammable limit (LFL) at the liquid surface.
2. **Le Chatelier's mixing rule:** For a multi-component vapor mixture, the flammability condition is:

$$\sum_i \frac{y_i}{\text{LFL}_i} = 1$$

where $y_i$ is the mole fraction of component $i$ in the vapor phase at the FP temperature.

3. **Activity coefficients:** For non-ideal liquid mixtures, $y_i = \gamma_i x_i P_i^{\text{sat}}(T) / P_{\text{total}}$, where $\gamma_i$ is the activity coefficient.

For hydrocarbon-only SAF mixtures (paraffins + cycloalkanes + aromatics), the liquid phase behaves **nearly ideally** (activity coefficients close to 1.0), so Raoult's law is a good first approximation, though UNIFAC corrections improve accuracy.

### 2.2 Taxonomy of FP Models

```
Flash Point Models
├── Empirical / Correlative
│   ├── Boiling point correlations (simple, single-class only)
│   └── Flash point blending index (FPBI) models
├── Molecular Structure-Based (pure component)
│   ├── Group Contribution Methods (GCM)
│   └── QSPR (descriptors → ML/regression → FP)
└── VLE-Based (mixture FP from pure-component data)
    ├── Affens-McLaren (ideal, Raoult's law)
    ├── Gmehling-Rasmussen (UNIFAC activity coefficients)
    ├── Catoire-Naudet (CN) phenomenological equation
    └── Liaw model (general, handles non-ideal liquid phase)
```

The recommended approach for SAF multi-component FP prediction is a **two-layer pipeline**:

```
Layer 1 (per component): QSPR or GCM → pure component FP (or Tb, ΔHvap)
Layer 2 (mixture): VLE model + Le Chatelier → mixture FP
```

---

## 3. Key Models — Literature Review

### 3.1 Pure Component Flash Point Models

#### 3.1.1 Catoire–Naudet (CN) Phenomenological Model (2004, 2006)

**Reference:** Catoire, L.; Naudet, V. *Process Saf. Prog.* **2004**; extended to mixtures in *2006*.

**Concept:** FP correlates with the normal boiling point ($T_b$) and enthalpy of vaporization ($\Delta H_{vap}$) of the pure compound, plus number of carbon atoms $n_C$:

$$T_{fp} = f(T_b,\; \Delta H_{vap},\; n_C)$$

Both $T_b$ and $\Delta H_{vap}$ can be estimated from group contribution (e.g., Joback, Marrero–Gani, or DIPPR correlations), making the CN model **fully predictive** without requiring measured FP data.

**Performance for jet fuels:** When combined with COSMO-SAC for activity coefficients, average absolute deviation (AAD) ≈ 1°C for 9 representative jet fuel compositions containing n-alkanes, decalin, and xylene.

**Strengths for SAF:** Works for any hydrocarbon; inputs (Tb, ΔHvap) are available from reliable GC methods or group contribution; no experimental FP needed per component.

**Limitation:** Requires reliable $T_b$ and $\Delta H_{vap}$ estimates; accuracy degrades slightly for highly branched iso-paraffins if GC boiling point data is unavailable.

---

#### 3.1.2 Saldana et al. QSPR Models (2011)

**Reference:** Saldana, D.A.; Starck, L.; Mougin, P.; Rousseau, B.; Pidol, L.; Jeuland, N.; Creton, B. *Energy & Fuels* **2011**, 25, 3900–3908. DOI: 10.1021/ef200795j

**Concept:** QSPR models using molecular descriptors (2D topological, constitutional, and electronic) computed from SMILES strings. Several ML algorithms were compared:

- Genetic Function Approximation (GFA) — linear
- Partial Least Squares (PLS) — linear
- Feed-forward ANN — nonlinear
- General Regression Neural Network (GRNN) — nonlinear
- Support Vector Machine (SVM)
- Graph Machine (input: SMILES only)

A **consensus model** averaging selected individual models gave the best predictions.

**Scope:** Hydrocarbons, alcohols, esters — directly relevant to alternative jet and diesel fuels including SAF.

**Performance:** Consensus model achieved competitive accuracy on the test set; the database was built from experimental literature data for compounds in the C7–C18 range typical of jet fuel cuts.

**Strength:** No need for thermodynamic properties; pure SMILES → descriptor → FP pipeline; applicable to novel iso-paraffins without measured Tb.

**Limitation:** Black-box ANN models may extrapolate poorly for heavily branched or fused-ring structures outside the training set; requires a diverse, high-quality training database.

---

#### 3.1.3 Albahri Group Contribution Models (2015)

**Reference:** Albahri, T.A. *Process Saf. Environ. Prot.* **2015**, 93, 182–191. DOI: 10.1016/j.psep.2014.03.005

**Concept:** Structural Group Contribution (GCM) using multi-nonlinear regression (MNLR) and ANN with molecular groups as inputs. Focused on transportation fuel-range pure compounds (C5–C20 hydrocarbons).

**Groups defined:** CH3, CH2, CH, C (paraffin backbone groups), cyclohexyl, benzene ring increments, and branching corrections.

**Strength:** Transparent, interpretable; directly applicable to paraffins, iso-paraffins, cycloalkanes, and monoaromatics with a small set of group parameters.

**Performance:** Comparable accuracy to QSPR for saturated hydrocarbons; slightly lower accuracy for polycyclic aromatics.

---

#### 3.1.4 Rowley et al. GCM (2011, DIPPR-Based)

**Reference:** Rowley, R.L. et al., *DIPPR Data Compilation and Group Contribution Methods*, BYU DIPPR, 2011.

**Concept:** Classical Joback/Lydersen-type group contribution to predict $T_b$, $T_c$, $P_c$, $\Delta H_{vap}$; FP is then estimated via the Catoire-Naudet equation using GC-estimated thermodynamic inputs.

**Strength:** Standardized, well-documented; DIPPR database provides experimental validation for over 2000 compounds including the hydrocarbon families of interest.

---

#### 3.1.5 Tetteh et al. Radial Basis Neural Network (1996 — foundational QSPR)

**Reference:** Tetteh, J. et al. *J. Chem. Inf. Comput. Sci.* **1996**; basis for many later QSPR FP models.

**Concept:** 25 molecular group descriptors + connectivity index → radial basis function (RBF) neural network → FP. AAD ≈ 11.9 K on test set of 400 compounds.

**Historical significance:** First systematic QSPR FP model; established that molecular structure encodes sufficient information for accurate FP prediction.

---

### 3.2 Mixture Flash Point Models

#### 3.2.1 Affens–McLaren Model (1972) — Ideal Baseline

**Concept:** Combines Raoult's law, Dalton's law, and Le Chatelier's rule. Assumes ideal liquid phase ($\gamma_i = 1$). Mixture FP is the temperature $T$ satisfying:

$$\sum_i \frac{\gamma_i x_i P_i^{\text{sat}}(T)}{P_i^{\text{sat}}(T_{fp,i})} = 1$$

(simplified form when $\gamma_i = 1$ and LFL$_i$ is temperature-independent)

**Applicability to SAF:** Hydrocarbon-only SAF mixtures (paraffins + cycloalkanes + aromatics) are nearly ideal, so this model is a reasonable first approximation. White et al. used this model successfully for JP-4/JP-8 and JP-5/JP-8 blends.

**Limitation:** Fails for non-ideal mixtures (e.g., alcohol–hydrocarbon blends); may show positive or negative deviations for aromatic–paraffinic mixtures at high aromatic content.

---

#### 3.2.2 Liaw Model (2002, general) — Recommended Core

**Reference:** Liaw, H.-J. et al. *J. Hazard. Mater.* **2002**; extended in multiple follow-up papers through 2022.

**Concept:** Generalization of Affens–McLaren retaining activity coefficients and temperature-dependent LFL:

$$\sum_i \frac{\gamma_i(T) x_i P_i^{\text{sat}}(T)}{\text{LFL}_i(T) P_{\text{total}}} = 1$$

Activity coefficients can be supplied from Wilson, NRTL, UNIQUAC, or UNIFAC.

**Validation:** Successfully applied to linear, cyclic, iso-alkane, and aromatic compounds mixed with JP-5 and n-dodecane as surrogate fuels (Luning Prak et al. 2020).

**Strength for SAF:** Handles both ideal hydrocarbon mixtures and blends with bio-derived oxygenates; the most general and well-validated model for multi-component fuel FP.

---

#### 3.2.3 Gmehling–Rasmussen UNIFAC Model (1982)

**Reference:** Gmehling, J.; Rasmussen, P. *Ind. Eng. Chem. Fundam.* **1982**, 21, 186–188.

**Concept:** Applies UNIFAC group contribution activity coefficients within the Affens–McLaren framework. No binary interaction parameters required — fully predictive from molecular structure.

**Advantage:** Since UNIFAC decomposes molecules into functional groups (CH3, CH2, ACH, ACCH3, etc.), it is inherently compatible with GCM-based molecular representations of SAF components.

**Modified UNIFAC (Dortmund 1993):** The preferred variant for hydrocarbon systems; used by Shcherbakov et al. (2019) for complex 15-component fragrance mixtures (analogous complexity to SAF), achieving good accuracy. Also used in the Catoire et al. (2019) jet fuel study with AAD ~ 1°C.

---

#### 3.2.4 Catoire–Naudet Extended to Mixtures (2006, 2019)

**Reference:** Catoire, L. et al. *Process Saf. Prog.* **2006**; extended to hundreds of components in *Fuel* **2019**.

**Concept:** Replaces pure-component FP inputs with mixture-averaged CN equation parameters, combined with a predictive VLE model (Raoult's law, COSMO-SAC, or COSMO-SAC dsp). The 2019 extension handles jet fuels with hundreds of components and showed AAD ≈ 1°C with CN + COSMO-SAC.

**Strength:** Requires no experimental FP for any component; fully predictive from molecular structure + thermodynamic models.

---

### 3.3 Data Sources for Training and Validation

| Source | Content | Relevance |
|---|---|---|
| DIPPR 801 Database | Experimental Tb, ΔHvap, FP for >2000 pure compounds | Primary thermodynamic input |
| NIST WebBook | Pure component thermodynamic + FP data | Cross-validation |
| Saldana et al. (2011) QsarDB dataset | FP + CN for ~250 fuel compounds (hydrocarbons, alcohols, esters) | QSPR training/validation |
| Luning Prak et al. (2020) | FP measurements for C8 hydrocarbons in JP-5/n-C12 | Mixture validation |
| ASTM D7566 Annex data | Composition + FP for approved SAF blending components | SAF-specific validation |
| Huber et al. (NIST) jet fuel surrogate compositions | Defined surrogate mixtures with measured FP | Multi-component validation |

---

## 4. Recommended Modeling Architecture for SAF

The full pipeline has two layers:

### Layer 1 — Pure Component FP Estimation (per molecular species)

For each molecule $i$ in the SAF composition (specified by SMILES or molecular formula):

**Path A — GCM + CN (preferred for interpretability):**

1. Parse molecular structure into Joback/Marrero–Gani groups.
2. Estimate $T_b$, $\Delta H_{vap}(T_b)$, $n_C$ via group contributions (DIPPR correlations).
3. Apply Catoire–Naudet equation: $T_{fp,i} = f(T_b, \Delta H_{vap}, n_C)$.

**Path B — QSPR (preferred for novel/branched molecules):**

1. Generate SMILES for each component.
2. Compute molecular descriptors (RDKit: topological, constitutional, 2D fingerprints).
3. Apply trained QSPR model (ANN, SVM, or consensus ensemble) → $T_{fp,i}$.

**Path C — Direct thermodynamic (for components with DIPPR data):**

Use tabulated $T_b$ and $P^{\text{sat}}(T)$ from DIPPR 801 directly; bypass GCM entirely.

Priority: Path C > Path A > Path B (in order of expected accuracy).

### Layer 2 — Mixture FP from Pure Component Data

Given composition vector $\{x_i\}$ and pure component data $\{T_{fp,i}\}$ or $\{P_i^{\text{sat}}(T)\}$:

1. **Activity coefficients:** Use Modified UNIFAC (Dortmund) — group contribution-based, no binary parameters needed, directly compatible with the GCM molecular representations in Layer 1.
2. **Flash point calculation:** Apply the Liaw model (most general) with Le Chatelier mixing rule:
   - Iterate on temperature $T$ until $\sum_i \frac{\gamma_i x_i P_i^{\text{sat}}(T)}{\text{LFL}_i P_\text{total}} = 1$.
3. **LFL estimation:** For hydrocarbons, use the Stoichiometric method (LFL ≈ 0.55 × $C_{\text{stoich}}$) or the Jones correlation ($\text{LFL} \approx 0.55 / (1 + n/4.77)$ for CnH(2n+2)).

**For nearly ideal SAF (all-hydrocarbon composition):**
- Raoult's law (Affens–McLaren) can be used as the baseline; the error vs. UNIFAC is typically < 1–2°C.
- UNIFAC is recommended when aromatics exceed ~20 vol% or when comparing against ASTM D56 measured values.

---

## 5. Research Plan

### Phase 1 — Literature Consolidation (Weeks 1–3)

**Objective:** Build a complete bibliography and assess model coverage gaps for SAF-relevant hydrocarbon families.

**Tasks:**

1. Obtain and review primary references:
   - Catoire & Naudet (2004) and (2006) — CN model equations.
   - Catoire et al. (2019) *Fuel* — extension to hundreds of components with COSMO-SAC.
   - Saldana et al. (2011) *Energy & Fuels* — QSPR models for fuel compounds.
   - Albahri (2015) *PSEP* — GCM MNLR/ANN for transportation fuels.
   - Liaw et al. (2002, 2022) — mixture model equations.
   - Luning Prak et al. (2020) *Fuel* — C8 hydrocarbon classes in JP-5/n-C12.
   - Gmehling & Rasmussen (1982) — UNIFAC flash point.
   - Shcherbakov et al. (2019) *Flavour Fragrance J.* — complex multi-component UNIFAC FP.

2. Compile a database of experimental pure component FPs for:
   - n-Paraffins C8–C18 (well-documented in DIPPR/NIST).
   - iso-Paraffins: isooctane, farnesane, isododecane, 2-methylundecane, etc.
   - Cycloalkanes: methylcyclohexane, decalin, propylcyclohexane, bicyclohexyl.
   - Aromatics: toluene, xylenes, trimethylbenzenes, naphthalene, methylnaphthalenes.

3. Identify gaps: which iso-paraffin and cycloalkane species in current SAF Annexes to D7566 lack experimental FP data → these are priority targets for QSPR prediction.

4. Review ASTM D4054 and D7566 Annexes (A1–A7 currently approved pathways) to identify the specific hydrocarbon classes and carbon number ranges in each SAF type:
   - FT-SPK (Annex A1): primarily n- and iso-paraffins C8–C16.
   - HEFA-SPK (Annex A2): n- and iso-paraffins, limited naphthenes.
   - ATJ-SPK (Annex A5): iso-paraffins (C8, C12, C16).
   - CHJ (Annex A6/A7 candidates): cycloalkanes + aromatics possible.

**Deliverable:** Annotated bibliography + gap analysis table.

---

### Phase 2 — Model Selection and Benchmarking (Weeks 4–7)

**Objective:** Identify the best-performing model(s) for each sub-problem using available data.

**Tasks:**

1. **Benchmark CN model (Layer 1) for pure hydrocarbons:**
   - Collect Tb and ΔHvap from DIPPR for 50–100 compounds (n-paraffins, iso-paraffins, cycloalkanes, aromatics).
   - Apply CN equation; compare predicted FP to DIPPR/NIST experimental values.
   - Report AAD (°C) by hydrocarbon class.

2. **Benchmark Albahri GCM for the same compound set.**

3. **Benchmark Saldana QSPR** (use published model if available in QsarDB or reproduce from paper).

4. **Compare models by class:**
   - Expected ranking: n-paraffins (all models excellent), cycloalkanes (CN + GCM good), iso-paraffins (QSPR may outperform CN for heavily branched), aromatics (CN slightly lower accuracy due to resonance effects on ΔHvap estimation).

5. **Benchmark mixture models (Layer 2):**
   - Use Luning Prak et al. (2020) binary and ternary mixture data (linear + cyclic + iso-alkane + aromatic / n-C12 or JP-5).
   - Compare Affens–McLaren (ideal), Liaw + UNIFAC, Liaw + Modified UNIFAC-Dortmund.
   - Compute AAD for each model variant.

**Deliverable:** Benchmark table; recommended model configuration for each hydrocarbon class.

---

### Phase 3 — SAF-Specific Composition Analysis (Weeks 5–8, parallel)

**Objective:** Characterize the chemical space of current and candidate SAF compositions to ensure model applicability.

**Tasks:**

1. Collect or construct representative compositions for approved SAF Annexes (from published surrogate models: Mensch et al., Dooley et al., Huber et al., NIST AMF):
   - Use published jet fuel surrogate compositions as proxies.
   - Map each component to the four hydrocarbon classes.

2. Assess carbon number distribution: most SAF components fall in C8–C16; verify training data coverage of QSPR/GCM models in this range.

3. Identify "edge case" molecules:
   - Highly branched iso-paraffins (farnesane, 2,2,4,4,6,8,8-heptamethylnonane).
   - Polycyclic naphthenes (decalin, perhydrophenanthrene — present in some cycloparaffinic SAF candidates).
   - Alkyl-substituted benzenes beyond toluene/xylene (C9–C11 aromatics in some co-processing pathways).

4. Check UNIFAC group availability: confirm all molecular groups in SAF components are parameterized in Modified UNIFAC (Dortmund 1993) interaction parameter tables.

**Deliverable:** Composition coverage report; list of out-of-domain molecules requiring extrapolation or experimental measurement.

---

### Phase 4 — Model Development / Extension (Weeks 8–14)

**Objective:** Develop or refine models to fill identified gaps, particularly for iso-paraffins and polycyclic naphthenes.

**Sub-task 4A — GCM Regression for SAF-Specific Groups**

If the Albahri or standard Joback GCM shows inadequate accuracy for branched structures:

1. Define extended group set capturing branching: quaternary carbons (C), tertiary carbons (CH), ring-junction carbons for decalin/bicyclics.
2. Assemble a regression dataset of 80–150 pure component FP values (from DIPPR + NIST + literature), split 70/15/15 train/validation/test.
3. Fit multi-nonlinear regression (MNLR) or ANN with group counts as inputs.
4. Evaluate: RMSE, AAD, max error, class-wise breakdown.

**Sub-task 4B — QSPR Model for Pure Component FP**

Following the Saldana et al. methodology:

1. Collect SMILES for all compounds in the expanded database.
2. Compute descriptors using RDKit (no code required here — descriptor calculation is a tool step):
   - Constitutional: MW, C count, H count, ring count.
   - Topological: Wiener index, Balaban J, Zagreb indices.
   - 2D fingerprints: Morgan circular fingerprints.
3. Feature selection: genetic algorithm or LASSO to select the most predictive descriptor subset (~10–25 descriptors).
4. Train and validate models: linear regression, SVM (RBF kernel), feed-forward ANN (2–3 hidden layers), and a consensus ensemble.
5. Assess applicability domain: leverage/hat matrix or Euclidean distance in descriptor space.

**Sub-task 4C — Mixture Model Parameterization**

1. Implement the Liaw mixture FP equation with Modified UNIFAC-Dortmund for activity coefficients.
2. Use LFL values from either:
   - Jones correlation (direct computation from molecular formula).
   - Le Chatelier estimate from stoichiometry.
3. Use Antoine equation parameters (from DIPPR or NIST TDE) for vapor pressure $P_i^{\text{sat}}(T)$.
4. For components lacking Antoine parameters, use the Clausius–Clapeyron equation with DIPPR-estimated $\Delta H_{vap}$ and $T_b$.

**Deliverable:** Fitted model coefficients; uncertainty quantification (prediction intervals by hydrocarbon class); applicability domain boundaries.

---

### Phase 5 — Validation Against SAF Experimental Data (Weeks 14–18)

**Objective:** Validate the complete two-layer pipeline against measured FP data for real SAF blends or well-defined surrogates.

**Tasks:**

1. Identify experimental datasets:
   - Published jet fuel surrogate FP data (NIST, AFRL).
   - ASTM D7566 SAF proficiency testing program data (if accessible).
   - Luning Prak et al. (2020) multi-component mixture data.
   - IFP Energies Nouvelles (Saldana, Creton et al.) SAF surrogate data.

2. Run the full pipeline (Layer 1 → Layer 2) for each composition.

3. Compare predicted FP to measured ASTM D56 (closed cup) or ASTM D93 values.

4. Compute metrics: MAE, RMSE, max error, bias.

5. Sensitivity analysis: quantify how FP changes with ±1 mol% composition perturbation in each hydrocarbon class — critical for understanding certification margins.

6. Uncertainty propagation: combine Layer 1 prediction uncertainty with Layer 2 mixture model uncertainty to produce a total FP prediction interval.

**Target accuracy:** MAE < 3°C for all-hydrocarbon SAF compositions; MAE < 5°C for blends with oxygenates.

**Deliverable:** Validation report; parity plots (predicted vs. measured); error breakdown by SAF type and composition.

---

### Phase 6 — Documentation and Tool Specification (Weeks 18–22)

**Objective:** Package findings into a usable specification for software implementation.

**Tasks:**

1. Write model equations for both layers with all parameters.
2. Document data sources and preprocessing steps.
3. Define the input/output interface:
   - Input: list of (SMILES, mole_fraction) pairs.
   - Output: predicted FP (°C) ± uncertainty interval; LFL warning flag if near ASTM D7566 minimum (38°C).
4. Specify the decision logic for Path A vs. Path B vs. Path C in Layer 1.
5. Define the validation test suite (canonical pure component and mixture cases).

**Deliverable:** Model specification document; test suite definition.

---

## 6. Implementation Plan

### 6.1 Software Stack (No Code at This Stage — Specification Only)

| Component | Recommended Tool |
|---|---|
| Molecular representation | SMILES strings; RDKit for descriptor generation |
| Group contribution (Layer 1) | Custom GCM table (Joback groups + Albahri extensions) |
| QSPR descriptor computation | RDKit (2D, topological, fingerprint descriptors) |
| QSPR model | Scikit-learn (SVR, ANN) or PyTorch; consensus ensemble |
| Antoine / vapor pressure | DIPPR 801 parameters; fallback: Clausius–Clapeyron |
| Activity coefficients (Layer 2) | UNIFAC Dortmund (thermo library in Python: `thermo`, `chemicals`, or `ActivitySim`) |
| LFL estimation | Jones correlation (analytical formula) |
| Mixture FP solver | Newton–Raphson iteration on Liaw equation |
| Validation / benchmarking | Pandas + NumPy + Matplotlib; all experimental data in structured CSV |

### 6.2 Module Architecture

```
flash_point_SAF/
├── data/
│   ├── pure_component_fp_database.csv     # Experimental FP, Tb, ΔHvap
│   ├── saf_surrogate_compositions.csv     # Literature surrogate mixtures
│   └── unifac_groups_saf.csv             # Group assignments for SAF molecules
│
├── layer1_pure_component/
│   ├── gcm_catoire_naudet.py             # Path A: GCM + CN equation
│   ├── qspr_model.py                    # Path B: descriptor-based ML model
│   └── dippr_lookup.py                  # Path C: direct DIPPR data lookup
│
├── layer2_mixture/
│   ├── unifac_dortmund.py               # Modified UNIFAC activity coefficients
│   ├── vapor_pressure.py                # Antoine equation + fallback
│   ├── lfl_jones.py                     # Jones correlation for LFL
│   └── liaw_mixture_fp.py              # Liaw model solver (Le Chatelier + VLE)
│
├── validation/
│   ├── benchmark_pure.py                # Phase 2 benchmarks
│   ├── benchmark_mixture.py             # Mixture model validation
│   └── sensitivity_analysis.py         # Phase 5 sensitivity / uncertainty
│
└── main.py                              # CLI: (SMILES, xi) list → FP prediction
```

### 6.3 Implementation Milestones

| Milestone | Deliverable | Timeline |
|---|---|---|
| M1 | Pure component FP database (≥150 compounds, 4 classes) | End Phase 1 |
| M2 | CN model benchmarked for all 4 hydrocarbon classes | End Phase 2 |
| M3 | QSPR model trained and validated | End Phase 4B |
| M4 | Layer 2 mixture solver implemented and validated against binary/ternary data | End Phase 4C |
| M5 | Full pipeline validated against SAF compositions | End Phase 5 |
| M6 | Model specification document finalized | End Phase 6 |

### 6.4 Key Input Requirements Per Molecule

For each molecular species in the SAF blend:

```
Required (minimum):
  - SMILES string (or molecular formula + carbon number)
  - Mole fraction xi in the blend

Preferred (improves accuracy):
  - Normal boiling point Tb (K) — from DIPPR or literature
  - Antoine parameters (A, B, C) for Psat(T)
  - Enthalpy of vaporization ΔHvap at Tb (kJ/mol)

Derived automatically (if not provided):
  - Tb → GCM (Joback method)
  - ΔHvap → GCM (Vetere or Joback method)
  - LFL → Jones correlation from molecular formula
  - Activity coefficients → Modified UNIFAC-Dortmund from group assignments
```

### 6.5 Expected FP Ranges for SAF Hydrocarbon Classes

| Class | Carbon Range | Approx. Pure FP Range (°C) |
|---|---|---|
| n-Paraffins | C10–C16 | 46°C (n-C10) to 135°C (n-C16) |
| iso-Paraffins | C10–C16 | ~20–120°C (varies with branching) |
| Cycloalkanes | C9–C14 | ~40–110°C |
| Monoaromatics | C8–C11 | 4°C (xylene) to ~60°C (C11 benzenes) |
| Polyaromatics | C10–C12 | ~79°C (naphthalene) to ~100°C |

**ASTM D7566 minimum flash point for aviation turbine fuel: 38°C (100°F).**

Low-FP aromatics (xylenes, trimethylbenzenes) are the most critical components for understanding the lower bound of blend FP, even at small mole fractions.

---

## 7. Risk Register

| Risk | Impact | Mitigation |
|---|---|---|
| QSPR extrapolation for novel iso-paraffins | Medium | Use applicability domain checks; flag out-of-domain predictions; fall back to CN + GCM |
| Missing UNIFAC interaction parameters for fused cycloalkane groups (e.g., decalin) | Medium | Use COSMO-SAC as alternative; or Raoult's law (validated near-ideal for SAF hydrocarbons) |
| Limited experimental FP data for polycyclic SAF components | High | Prioritize measurement for out-of-domain molecules; use NIST TDE uncertainty estimates |
| Activity coefficient non-ideality underestimated for aromatic–paraffinic blends at high aromatic content | Low–Medium | Validate at high aromatic fraction; SAF is typically ≤ 20 vol% aromatics |
| LFL temperature dependence neglected | Low | Jones correlation assumes constant LFL; error < 1°C for hydrocarbon-only fuels at near-ambient FP temperatures |

---

## 8. Key References

1. Catoire, L.; Naudet, V. *Process Saf. Prog.* **2004**, 23, 81–87.
2. Catoire, L.; Paulmier, S.; Naudet, V. *Process Saf. Prog.* **2006**, 25, 33–39.
3. Catoire, L. et al. *Fuel* **2019**. (CN model + COSMO-SAC for jet fuels, AAD ~ 1°C)
4. Saldana, D.A.; Starck, L.; Mougin, P.; Rousseau, B.; Pidol, L.; Jeuland, N.; Creton, B. *Energy & Fuels* **2011**, 25, 3900–3908. DOI: 10.1021/ef200795j
5. Albahri, T.A. *Process Saf. Environ. Prot.* **2015**, 93, 182–191. DOI: 10.1016/j.psep.2014.03.005
6. Liaw, H.-J. et al. *J. Hazard. Mater.* **2002** (original model); *J. Chem. Eng. Data* **2022** (extensions).
7. Gmehling, J.; Rasmussen, P. *Ind. Eng. Chem. Fundam.* **1982**, 21, 186–188.
8. Affens, W.A.; McLaren, G.W. *J. Chem. Eng. Data* **1972**, 17, 482–488.
9. Luning Prak, D.J. et al. *Fuel* **2020**. (C8 hydrocarbons in JP-5/n-C12 — mixture FP validation across 4 classes)
10. Shcherbakov, N. et al. *Flavour Fragrance J.* **2019**, 34, 5–17. (Modified UNIFAC-Dortmund for 15-component mixtures)
11. ASTM D7566-25 *Standard Specification for Aviation Turbine Fuel Containing Synthesized Hydrocarbons*.
12. ASTM D4054 *Standard Practice for Qualification and Approval of New Aviation Turbine Fuels*.
13. DIPPR Project 801, AIChE, BYU DIPPR. (Primary thermodynamic database)
14. Tetteh, J. et al. *J. Chem. Inf. Comput. Sci.* **1996** (foundational QSPR FP model).
15. Rowley, R.L. et al. DIPPR Data Compilation and Group Contribution Methods, BYU DIPPR, 2011.

---

## 9. Summary Decision Matrix

| Scenario | Recommended Layer 1 | Recommended Layer 2 |
|---|---|---|
| All components have DIPPR Tb + Antoine params | Path C (direct DIPPR) | Liaw + Modified UNIFAC-Dortmund |
| Most components known; a few novel iso-paraffins | Path C for known; Path A (CN+GCM) for novel | Liaw + Modified UNIFAC-Dortmund |
| Heavily novel composition (new SAF Annex candidate) | Path B (QSPR consensus) validated by Path A | Liaw + Modified UNIFAC-Dortmund |
| Quick screening / FP blending index estimate | Path A (CN+GCM) | Affens–McLaren (ideal; faster) |
| Aromatic content > 20 vol% | Path A or B | Liaw + UNIFAC mandatory (non-ideal correction significant) |

---

---

## 10. Modified UNIFAC (Dortmund) — Implementability Assessment for SAF

### 10.1 Model Equations: Fully Defined and Stable

The mathematical framework of Modified UNIFAC (Dortmund) is completely and unambiguously published. The equations have not changed since Weidlich & Gmehling (1987) introduced the modified combinatorial term. What continues to evolve are only the parameter tables, not the equations themselves. A complete implementation requires:

**Equation components — all fully defined in open literature:**

| Component | Source | Status |
|---|---|---|
| Modified combinatorial term (r^(3/4) form) | Weidlich & Gmehling, *Ind. Eng. Chem. Res.* 1987, 26, 1372 | ✅ Fully defined |
| Residual term (group activity coefficients) | Fredenslund et al. 1975 + Dortmund modifications | ✅ Fully defined |
| Temperature-dependent interaction: ψₘₙ = exp(−(aₘₙ + bₘₙT + cₘₙT²)/T) | Gmehling et al. 1993 | ✅ Fully defined |
| Subgroup R_k, Q_k values | DDBST published tables; 125 subgroups all defined | ✅ Complete for all 125 subgroups |

The three interaction parameter types (aₘₙ, bₘₙ, cₘₙ) are asymmetric — aₘₙ ≠ aₙₘ. All three are required for temperature-dependent calculations across the flash point range (−40°C to +100°C for SAF).

---

### 10.2 The Group Parameter Matrix: The Real Constraint

The fundamental limitation of Mod. UNIFAC 1.0 (the publicly available version) is **not the equations** — it is the **sparsity of the interaction parameter matrix**.

**Key facts:**
- Mod. UNIFAC 1.0 defines **63 main groups**, subdivided into **125 subgroups**
- R_k and Q_k are published for **all 125 subgroups** ✅
- Pair-interaction parameters (aₘₙ, bₘₙ, cₘₙ) exist for only **~39% of all possible main group pairs** ❌
- A single missing pair interaction in a mixture **prevents use of the model for that mixture**

For SAF hydrocarbons specifically, the relevant main groups and their published interaction status:

| Main Group # | Name | Subgroups | Interactions with other SAF groups |
|---|---|---|---|
| 1 | CH₂ (alkane) | CH₃, CH₂, CH, C | ✅ Well-parameterized with MG3, MG4, MG42 |
| 3 | ACH (aromatic CH) | ACH | ✅ Parameterized with MG1, MG4, MG42 |
| 4 | ACCH₂ (aromatic C-CH₂) | ACCH₃, ACCH₂, ACCH | ✅ Parameterized with MG1, MG3, MG42 |
| 42 | CY-CH₂ (cycloalkane) | CY-CH₂, CY-CH, CY-C | ⚠️ Partially parameterized — see below |

---

### 10.3 Group Assignments for SAF Molecule Classes

#### n-Paraffins (e.g., n-decane, n-dodecane, n-tetradecane)
**Groups:** CH₃ (×2) + CH₂ (×n−2) — all from Main Group 1  
**Status:** ✅ Trivially fragmented. No inter-group interactions needed (all same main group → self-interaction = 0 by definition). Activity coefficients for n-paraffin/n-paraffin mixtures are γ ≈ 1.0 analytically.

#### iso-Paraffins (e.g., isooctane, farnesane, isododecane)
**Groups:** CH₃ + CH₂ + CH + C — all from Main Group 1  
**Farnesane (2,6,10-trimethyldodecane) fragmentation:**
- 4× CH₃ (terminal + branch methyls) [MG1, SG1]
- 9× CH₂ [MG1, SG2]
- 3× CH (at branch points, C-2, C-6, C-10) [MG1, SG3]

**Status:** ✅ All fragments are Main Group 1. No cross-group interactions needed for iso-paraffin/iso-paraffin or iso-paraffin/n-paraffin mixtures. For iso-paraffin/aromatic mixtures, only MG1↔MG3 and MG1↔MG4 interactions are needed — **these are fully parameterized**.

**Caveat — quaternary carbons (C group, SG4):** Molecules like 2,2,4-trimethylpentane (isooctane) contain a quaternary carbon. This is still MG1 (SG4 = C). The R_k and Q_k for the quaternary C subgroup are defined. However, the **combinatorial term** is less accurate for highly branched structures because the r^(3/4) Weidlich-Gmehling correction was calibrated primarily on linear and mildly branched alkanes. For heavily branched species (e.g., 2,2,4,4,6,8,8-heptamethylnonane used in some ATJ-SPK fuels), the combinatorial contribution can introduce systematic error of a few percent in γᶜᵒᵐᵇ.

#### Cycloalkanes (e.g., methylcyclohexane, propylcyclohexane, decalin)
**Groups:** CY-CH₂ / CY-CH from Main Group 42, plus CH₃/CH₂ from Main Group 1 for side chains

**Methylcyclohexane fragmentation:**
- 5× CY-CH₂ [MG42, SG42]
- 1× CY-CH [MG42, SG43] (ring junction with side chain)
- 1× CH₃ [MG1, SG1]

**Decalin (decahydronaphthalene) fragmentation:**
- 8× CY-CH₂ [MG42, SG42]
- 2× CY-CH [MG42, SG43] (ring junction carbons)

**Status for MG42 (CY-CH₂):**
- MG42 ↔ MG1 (alkane): ✅ Published (Gmehling et al., Revision 3, 1998)
- MG42 ↔ MG3 (ACH): ✅ Published
- MG42 ↔ MG4 (ACCH₂): ✅ Published
- MG42 ↔ MG42 (cycloalkane self): 0 by definition ✅

**For the four SAF hydrocarbon classes, all pairwise main group interactions are published and available.** The critical pairs (MG1↔MG42, MG1↔MG3, MG1↔MG4, MG3↔MG4, MG42↔MG3, MG42↔MG4) are all present in the Dortmund parameter set.

**Notable improvement in UNIFAC 2.0:** The MG42 (CY-CH₂) parameters showed among the largest improvements in the 2.0 reparameterization using ML matrix completion, suggesting the published 1.0 parameters for cycloalkane interactions had non-trivial fitting uncertainty.

#### Aromatics (toluene, xylenes, trimethylbenzenes, naphthalene)
**Groups:** ACH [MG3] + ACCH₂/ACCH₃ [MG4] for alkyl-substituted benzenes; for naphthalene, only ACH groups

**Toluene:** 5× ACH [MG3, SG9] + 1× ACCH₃ [MG4, SG11]  
**o-Xylene:** 4× ACH [MG3, SG9] + 2× ACCH₃ [MG4, SG11]  
**Naphthalene:** 8× ACH [MG3, SG9] + 2× AC (fused ring junction) [MG3, SG9]  
**1-methylnaphthalene:** 7× ACH + 1× ACCH₃ [MG4, SG11] + 1× AC [MG3]

**Status:** ✅ All aromatic groups (MG3, MG4) are fully parameterized with MG1 and MG42. Naphthalene fused-ring junctions use the standard ACH assignment.

---

### 10.4 Known Limitations and Gaps for SAF

#### Issue 1 — Bicyclic naphthenes (decalin, bicyclohexyl)
Decalin uses CY-CH and CY-CH₂ groups (both MG42). The ring-junction CY-CH groups in decalin have been assigned to MG42 in standard implementations, which treats them identically to ring-junction carbons in monocyclic systems. This is an approximation — the electronic environment of a fused-ring junction differs from a simple cyclohexyl CH. There are no separately defined bicyclic-specific groups in Mod. UNIFAC 1.0. Validation data for decalin mixtures with paraffins and aromatics is sparse in the Dortmund parameter regression set, meaning the MG42 parameters are predominantly calibrated on monocyclic systems (cyclohexane, methylcyclohexane).

**Practical consequence:** Expect slightly higher error for decalin-containing mixtures compared to methylcyclohexane-containing mixtures. Literature suggests errors of 3–6°C in FP prediction for decalin blends versus 1–3°C for simple cycloalkanes.

#### Issue 2 — Highly branched iso-paraffins (quaternary C groups)
The C subgroup (SG4, quaternary carbon) R_k = 0.2195, Q_k = 0.0000. The zero Q_k means the quaternary carbon contributes no surface area — correct geometrically, but the combinatorial term becomes sensitive to the r^(3/4) correction for molecules with multiple quaternary carbons. Molecules like 2,2,4,4,6,8,8-heptamethylnonane (C16 iso-paraffin in some ATJ-SPK) have two quaternary carbons; the combinatorial term for such species in mixture with n-paraffins or cycloalkanes may carry 1–3% error in γᶜᵒᵐᵇ, translating to ~1–2°C FP error.

#### Issue 3 — Sparse matrix in published Mod. UNIFAC 1.0 (39% coverage)
Only ~39% of all main group pair interactions are published in Mod. UNIFAC 1.0. For pure hydrocarbon SAF (MG1 + MG3 + MG4 + MG42 only), the relevant pairs are all covered. However, if SAF formulations include:
- Oxygenates (bio-derived esters, alcohols, ethers from co-processing): additional main groups (MG5 OH, MG11 CCOO, MG13 CH₂O) are needed, and some cross-interactions with MG42 are missing
- Sulfur-containing species (trace thiophenes from some FT routes): MG44 (CS₂) interactions with MG42 are absent in published tables

**For clean all-hydrocarbon SAF (ASTM D7566 Annex A1–A5 fuels):** This gap is not a problem — all needed pairs are covered.

#### Issue 4 — Temperature range of parameter regression
The Dortmund parameters were largely regressed between 1985 and 1993 over a moderate temperature range. Extended to the FP range of interest (−40°C to +100°C), the polynomial ψₘₙ = exp(−(aₘₙ + bₘₙT + cₘₙT²)/T) is used to extrapolate. For hydrocarbons in the VLE-relevant range near FP temperatures, this extrapolation is mild and introduces negligible additional error. The cₘₙ (quadratic) term was introduced precisely to improve temperature extrapolation.

---

### 10.5 The UNIFAC 2.0 Option (2024)

A major development reported in late 2024 (Hayer, Wendel, Mandt, Hasse, Jirasek — RPTU Kaiserslautern): **Modified UNIFAC 2.0** uses machine learning matrix completion to fill all gaps in the interaction parameter matrix simultaneously.

**Key properties of UNIFAC 2.0:**
- Uses **identical equations** to Mod. UNIFAC 1.0 — drop-in replacement, only parameter tables change
- Trained on >500,000 data points from 27,035 binary systems (Dortmund Data Bank)
- **Complete parameter matrix** — all pairwise interactions filled (0% gaps vs. 61% gaps in 1.0)
- R_k and Q_k are identical to 1.0 (no change)
- Parameter tables freely available in Supporting Information of the arXiv paper (DOI: 10.48550/arXiv.2412.12962)
- Notable improvements specifically for MG42 (CY-CH₂) — directly relevant to SAF cycloalkanes
- Overall accuracy comparable to or better than 1.0 for pairs where 1.0 had fitted data; significantly better for pairs where 1.0 had no data

**Recommendation for SAF implementation:** Use UNIFAC 2.0 parameter tables with the standard Mod. UNIFAC (Dortmund) equations. This resolves the sparsity issue entirely and improves cycloalkane predictions. The implementation code changes are zero — only the aₘₙ, bₘₙ, cₘₙ tables need updating.

---

### 10.6 Implementation Checklist

To fully implement Mod. UNIFAC (Dortmund) for SAF flash point:

**Equations (implement once, never changes):**
- [ ] Modified combinatorial term with r^(3/4) exponent
- [ ] Residual group activity coefficient (standard UNIFAC form)
- [ ] Temperature-dependent ψₘₙ with three parameters (aₘₙ, bₘₙ, cₘₙ)
- [ ] Summation over all groups and subgroups per component

**R_k / Q_k tables (125 subgroups, all published):**
- [ ] MG1 subgroups: SG1 (CH₃), SG2 (CH₂), SG3 (CH), SG4 (C)
- [ ] MG3 subgroup: SG9 (ACH)
- [ ] MG4 subgroups: SG11 (ACCH₃), SG12 (ACCH₂), SG13 (ACCH)
- [ ] MG42 subgroups: SG42 (CY-CH₂), SG43 (CY-CH), SG44 (CY-C)

**Interaction parameter tables (use UNIFAC 2.0 for complete coverage):**
- [ ] aₘₙ, bₘₙ, cₘₙ for pairs: MG1↔MG3, MG1↔MG4, MG1↔MG42, MG3↔MG4, MG3↔MG42, MG4↔MG42
- [ ] Self-interactions (MG_n ↔ MG_n) = 0 by definition

**Fragmentation rules (SMARTS-based, implement via RDKit):**
- [ ] n-Paraffins: terminal CH₃ + interior CH₂
- [ ] iso-Paraffins: CH₃ + CH₂ + CH + C by connectivity
- [ ] Cycloalkanes: ring CH₂ → CY-CH₂; ring CH → CY-CH; acyclic tail → MG1
- [ ] Alkyl benzenes: aromatic C-H → ACH; aromatic C-alkyl → ACCH₃/ACCH₂/ACCH
- [ ] Naphthalene / methylnaphthalene: ring fusion carbons → AC (SG9)
- [ ] Validate: atom count must equal sum of group atom counts

**Validation cases (minimum):**
- [ ] Methylcyclohexane + n-heptane: γ₁ at infinite dilution vs. DIPPR
- [ ] Toluene + n-heptane: γ₁ vs. literature VLE data
- [ ] Decalin + n-decane: γ₁ vs. available data
- [ ] n-Dodecane + xylene binary FP vs. Luning Prak (2020) data

---

### 10.7 Summary Verdict

| Question | Answer |
|---|---|
| Are the equations fully defined and published? | ✅ Yes — completely stable since 1993 |
| Are R_k / Q_k available for all SAF-relevant groups? | ✅ Yes — all 125 subgroups published |
| Are interaction parameters available for all SAF hydrocarbon pairs? | ✅ Yes — MG1/3/4/42 cross-pairs all published in Mod. UNIFAC 1.0 |
| Are there gaps if oxygenates are added to the blend? | ⚠️ Some gaps exist in 1.0; use UNIFAC 2.0 for full coverage |
| Is bicyclic naphthene (decalin) parameterization accurate? | ⚠️ Approximate — uses monocyclic MG42 assignment; validate carefully |
| Is UNIFAC 2.0 a better choice for a new implementation? | ✅ Yes — same equations, complete matrix, freely available parameters |
| Is UNIFAC the right tool for all-hydrocarbon SAF blends? | ✅ Yes — near-ideal behavior means γ ≈ 1, so model error is small in absolute FP terms |

*Section added: May 2026*
