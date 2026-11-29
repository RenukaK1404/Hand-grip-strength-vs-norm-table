"""
Reproducible analysis for the revised manuscript.
Run:  python revision_analysis.py  path/to/dataset.xlsx   (or .csv)

EVERY number you put in the manuscript must be copied from this script's output
(console + the /outputs_revision folder). Nothing is typed by hand.

STEP 0 (mandatory): look at the "VARIABLE SANITY CHECK" printed first. It shows how each
candidate column behaves with age. A grip-STRENGTH variable must DECLINE with age;
a reaction-TIME variable (ms) RISES with age.
"""
import sys, os, warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import (GridSearchCV, KFold, RepeatedKFold,
                                     train_test_split)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
SEED = 42
N_REPEATS = int(os.environ.get("N_REPEATS", 10))   # 10 for the paper; use 2 for a quick test
OUT = "outputs_revision"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)

class _Tee:                      # everything printed is also saved to outputs_revision/results_log.txt
    def __init__(self, *f): self.f = f
    def write(self, x):
        for h in self.f: h.write(x)
    def flush(self):
        for h in self.f: h.flush()
_log = open(os.path.join(OUT, "results_log.txt"), "w", encoding="utf-8")
sys.stdout = _Tee(sys.__stdout__, _log)

# ----------------------------------------------------------------------------
# CONFIG - edit ONLY these names to match your file's column headers
# ----------------------------------------------------------------------------
COLS = dict(
    age="Age (years)",
    sex="Gender (M/F)",                 # raw coding in dataset: 1 = male, 2 = female
    packyears="Packyears",
    work="Activitylevel work (1-4)",
    spare="Activitylevel sparetime (1-4)",
    target="SHD",                       # CANDIDATE: dominant hand grip strength - VERIFY
    target_nd="SHND",                   # non-dominant hand grip strength - VERIFY
)
SMOKE_COL = "Smokingstatus (Yes=1, No=2, previously=3)"   # used only for the missing-data check
FIX_PACKYEARS_FROM_STATUS = True    # Run 2 diagnostics: 112 of 120 blank pack-years are never-smokers (status 2) -> set to 0
DROP_WORK_ACTIVITY = True           # work activity is blank for ~75% of people aged 61+ (retired): structural, so not a predictor
                                    # (it is still reported descriptively and as a sensitivity analysis)
EXTRA_PREDICTORS = []                   # e.g. ["Weight", "Height"] if present in your file
CANDIDATES_FOR_CHECK = ["SHD", "SHND", "S1D", "S1ND", "RHD", "RHND", "RFD", "RFND"]

path = sys.argv[1] if len(sys.argv) > 1 else "dataset.xlsx"
df = pd.read_csv(path) if path.endswith(".csv") else pd.read_excel(path)
df.columns = [str(c).strip() for c in df.columns]
print("\nColumns found:\n", list(df.columns))

# ----------------------------------------------------------------------------
# 0. VARIABLE SANITY CHECK  (answers reviewer comment 4)
# ----------------------------------------------------------------------------
print("\n=== VARIABLE SANITY CHECK ===")
print("variable | n | mean | SD | min | max | Spearman rho with age | reading")
for c in CANDIDATES_FOR_CHECK:
    if c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce")
        rho = stats.spearmanr(df[COLS["age"]], s, nan_policy="omit")[0]
        reading = ("declines with age -> strength-like" if rho < -0.2 else
                   "RISES with age -> time/latency-like (NOT a force)" if rho > 0.2 else "flat")
        print(f"{c:6s} | {s.notna().sum():3d} | {s.mean():8.2f} | {s.std():7.2f} | "
              f"{s.min():8.2f} | {s.max():8.2f} | {rho:+.2f} | {reading}")
print("Check units/definitions against the dataset documentation and Eika et al. (2019) "
      "before continuing.\n")

# ----------------------------------------------------------------------------
# 1. Build analysis frame
# ----------------------------------------------------------------------------
d = pd.DataFrame({
    "age": pd.to_numeric(df[COLS["age"]], errors="coerce"),
    "male": (pd.to_numeric(df[COLS["sex"]], errors="coerce") == 1).astype(float),
    "packyears": pd.to_numeric(df[COLS["packyears"]], errors="coerce"),
    "work": pd.to_numeric(df[COLS["work"]], errors="coerce"),
    "spare": pd.to_numeric(df[COLS["spare"]], errors="coerce"),
    "y": pd.to_numeric(df[COLS["target"]], errors="coerce"),
    "y_nd": pd.to_numeric(df[COLS["target_nd"]], errors="coerce"),
})
if SMOKE_COL in df.columns:
    d["smoke_status"] = pd.to_numeric(df[SMOKE_COL], errors="coerce")
for e in EXTRA_PREDICTORS:
    d[e] = pd.to_numeric(df[e], errors="coerce")
PRED = ["age", "male", "packyears", "work", "spare"] + EXTRA_PREDICTORS
if DROP_WORK_ACTIVITY:
    PRED = [p for p in PRED if p != "work"]
print("Predictors used in the models:", PRED)

print("=== MISSING-DATA DIAGNOSTICS (read before trusting any model) ===")
if "smoke_status" in d:
    print("Smoking status (1=yes, 2=no, 3=previously) vs pack-years missing:")
    print(pd.crosstab(d.smoke_status, d.packyears.isna(), rownames=["status"], colnames=["packyears missing"]))
    print("Pack-years by smoking status:"); print(d.groupby("smoke_status").packyears.describe().round(1).to_string())
print("Work activity value counts (incl. missing):", d.work.value_counts(dropna=False).sort_index().to_dict())
print("Work activity missing by age group:")
print(pd.crosstab(pd.cut(d.age, [0, 40, 60, 200], labels=["20-40", "41-60", "61+"]), d.work.isna()).to_string())
if FIX_PACKYEARS_FROM_STATUS and "smoke_status" in d:
    m_ = d.packyears.isna() & (d.smoke_status == 2)
    d.loc[m_, "packyears"] = 0
    print(f"FIX APPLIED: pack-years set to 0 for {int(m_.sum())} never-smokers with a blank value")
print("\n=== MISSINGNESS (before imputation; after the optional fix) ===")
print(d.isna().sum().to_string())
d = d.dropna(subset=["y"]).reset_index(drop=True)      # target must be observed
print(f"\nAnalysis n = {len(d)}")

# ----------------------------------------------------------------------------
# 2. Descriptives (Table 1 of the Results)
# ----------------------------------------------------------------------------
print("\n=== DESCRIPTIVES ===")
print(f"Age: mean {d.age.mean():.1f} SD {d.age.std():.1f}, range {d.age.min():.0f}-{d.age.max():.0f}")
print(f"Male: {int(d.male.sum())} ({100*d.male.mean():.1f}%)")
print(f"Target: mean {d.y.mean():.2f} SD {d.y.std():.2f} median {d.y.median():.2f} "
      f"IQR {d.y.quantile(.25):.2f}-{d.y.quantile(.75):.2f}")
print("Pack-years: median", d.packyears.median(), " non-smokers (0):",
      int((d.packyears == 0).sum()))
print("Work activity counts:", d.work.value_counts().sort_index().to_dict())
print("Spare activity counts:", d.spare.value_counts().sort_index().to_dict())

# ----------------------------------------------------------------------------
# 3. Outliers: report count, retain, sensitivity (minor comment 5)
# ----------------------------------------------------------------------------
q1, q3 = d.y.quantile([.25, .75]); iqr = q3 - q1
mask_out = (d.y < q1 - 1.5 * iqr) | (d.y > q3 + 1.5 * iqr)
print(f"\n=== OUTLIERS (target, 1.5xIQR rule) ===\nflagged: {int(mask_out.sum())} "
      f"of {len(d)}; all RETAINED in the primary analysis (sensitivity below)")

# ----------------------------------------------------------------------------
# 4. Group statistics with assumptions, post hoc, effect sizes, CIs (minor 3, 4)
# ----------------------------------------------------------------------------
print("\n=== AGE-GROUP ANOVA ===")
d["age_group"] = pd.cut(d.age, [0, 40, 60, 200], labels=["Young 20-40", "Middle 41-60", "Older 61+"])
groups = [g.y.values for _, g in d.groupby("age_group", observed=True)]
for name, g in d.groupby("age_group", observed=True):
    p_sw = stats.shapiro(g.y)[1]
    print(f"{name}: n={len(g)}, mean {g.y.mean():.2f} SD {g.y.std():.2f}, Shapiro p={p_sw:.3f}")
print("Levene p =", round(stats.levene(*groups)[1], 4))
F, p = stats.f_oneway(*groups)
grand = d.y.mean()
ss_b = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
ss_t = ((d.y - grand) ** 2).sum()
print(f"ANOVA F={F:.2f}, p={p:.2g}, eta^2={ss_b/ss_t:.3f}")
print("Welch/robust check: Kruskal-Wallis p =", round(stats.kruskal(*groups)[1], 4))
tk = stats.tukey_hsd(*groups)
labels = list(d.age_group.cat.categories)
ci = tk.confidence_interval(0.95)
for i in range(3):
    for j in range(i + 1, 3):
        print(f"Tukey {labels[i]} vs {labels[j]}: diff {tk.statistic[i,j]:+.2f} "
              f"95%CI [{ci.low[i,j]:.2f}, {ci.high[i,j]:.2f}], p={tk.pvalue[i,j]:.3g}")

print("\n=== SEX DIFFERENCE ===")
m, f_ = d[d.male == 1].y, d[d.male == 0].y
t = stats.ttest_ind(m, f_, equal_var=False)
sp = np.sqrt(((len(m)-1)*m.var()+(len(f_)-1)*f_.var())/(len(m)+len(f_)-2))
dcoh = (m.mean() - f_.mean()) / sp
dif = m.mean() - f_.mean()
se = np.sqrt(m.var()/len(m) + f_.var()/len(f_))
print(f"male {m.mean():.2f}+/-{m.std():.2f} (n={len(m)}); female {f_.mean():.2f}+/-{f_.std():.2f} (n={len(f_)})")
print(f"Welch t={t.statistic:.2f}, p={t.pvalue:.2g}, diff {dif:.2f} "
      f"95%CI [{dif-1.96*se:.2f}, {dif+1.96*se:.2f}], Cohen d={dcoh:.2f}")

print("\n=== ORDINAL ACTIVITY (treated as ordinal: Spearman; entered as numeric scores in models) ===")
for v in ["work", "spare"]:
    r, pv = stats.spearmanr(d[v], d.y, nan_policy="omit")
    print(f"{v}: Spearman rho={r:+.2f}, p={pv:.3g}")
r, pv = stats.spearmanr(d.packyears, d.y, nan_policy="omit")
print(f"packyears: Spearman rho={r:+.2f}, p={pv:.3g}")
r, pv = stats.spearmanr(d.age, d.y, nan_policy="omit")
print(f"age: Spearman rho={r:+.2f}, p={pv:.3g}")

# ----------------------------------------------------------------------------
# 5. Models: preprocessing INSIDE the pipeline, nested repeated CV (major 5)
# ----------------------------------------------------------------------------
X, y = d[PRED].values, d.y.values

def make(name):
    imp = ("imp", SimpleImputer(strategy="median"))
    if name == "Linear regression":
        return Pipeline([imp, ("sc", StandardScaler()), ("m", LinearRegression())]), {}
    if name == "SVR (RBF)":
        return (Pipeline([imp, ("sc", StandardScaler()), ("m", SVR())]),
                {"m__C": [1, 10, 100], "m__gamma": ["scale", 0.1]})
    if name == "Gradient boosting":
        return (Pipeline([imp, ("m", GradientBoostingRegressor(random_state=SEED))]),
                {"m__n_estimators": [100, 250], "m__max_depth": [2, 3], "m__learning_rate": [0.05]})
    if name == "Random forest":
        return (Pipeline([imp, ("m", RandomForestRegressor(random_state=SEED, n_jobs=-1))]),
                {"m__n_estimators": [200], "m__max_depth": [4, None], "m__min_samples_leaf": [3, 8]})

MODELS = ["Linear regression", "SVR (RBF)", "Gradient boosting", "Random forest"]
outer = RepeatedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=SEED)
fold_scores = {m: {"mae": [], "rmse": [], "r2": []} for m in MODELS}
fold_pred = {m: [] for m in MODELS}
splits = list(outer.split(X))
print(f"\n=== NESTED CV: outer 5-fold x {N_REPEATS} repeats = {len(splits)} folds; inner 3-fold tuning ===")
for name in MODELS:
    for tr, te in splits:
        pipe, grid = make(name)
        est = (GridSearchCV(pipe, grid, cv=KFold(3, shuffle=True, random_state=SEED),
                            scoring="neg_mean_absolute_error") if grid else pipe)
        est.fit(X[tr], y[tr])
        p_ = est.predict(X[te])
        fold_scores[name]["mae"].append(mean_absolute_error(y[te], p_))
        fold_scores[name]["rmse"].append(np.sqrt(mean_squared_error(y[te], p_)))
        fold_scores[name]["r2"].append(r2_score(y[te], p_))
        fold_pred[name].append((te, p_))
    print("done:", name)

def ci95(a):
    a = np.asarray(a); n = len(a)
    # per-repeat means -> t-interval; fold scores are correlated, so use repeats
    rep = a.reshape(N_REPEATS, 5).mean(axis=1)
    h = stats.t.ppf(.975, len(rep) - 1) * rep.std(ddof=1) / np.sqrt(len(rep))
    return a.mean(), a.mean() - h, a.mean() + h

rows = []
for name in MODELS:
    r = {"Model": name}
    for k, lab in [("mae", "MAE"), ("rmse", "RMSE"), ("r2", "R2")]:
        mu, lo, hi = ci95(fold_scores[name][k]); r[lab] = f"{mu:.2f} [{lo:.2f}, {hi:.2f}]"
    rows.append(r)
tab = pd.DataFrame(rows)
print("\n=== TABLE: nested repeated-CV performance, mean [95% CI over repeats] ===")
print(tab.to_string(index=False)); tab.to_csv(f"{OUT}/table_model_comparison.csv", index=False)

# Nadeau-Bengio corrected resampled t-test (RF vs every other model)
n_tr = len(splits[0][0]); n_te = len(splits[0][1]); k = len(splits)
print("\n=== PAIRED COMPARISON (corrected resampled t-test, MAE; negative diff favours RF) ===")
for other in MODELS:
    if other == "Random forest":
        continue
    diff = np.array(fold_scores["Random forest"]["mae"]) - np.array(fold_scores[other]["mae"])
    tstat = diff.mean() / np.sqrt((1 / k + n_te / n_tr) * diff.var(ddof=1))
    pval = 2 * (1 - stats.t.cdf(abs(tstat), k - 1))
    print(f"RF - {other}: mean MAE diff {diff.mean():+.3f}, t={tstat:.2f}, p={pval:.3f}")

# ---- Norm-table baseline: sex-specific age-band mean (what a published norm table does) ----
age_i, male_i = PRED.index("age"), PRED.index("male")
AGE_BANDS = [0, 30, 40, 50, 60, 70, 80, 200]
def norm_table_predict(Xtr, ytr, Xte):
    out = np.zeros(len(Xte))
    btr = np.digitize(Xtr[:, age_i], AGE_BANDS); bte = np.digitize(Xte[:, age_i], AGE_BANDS)
    for i, (b, sx) in enumerate(zip(bte, Xte[:, male_i])):
        m = (btr == b) & (Xtr[:, male_i] == sx)
        out[i] = ytr[m].mean() if m.sum() >= 3 else ytr[Xtr[:, male_i] == sx].mean()
    return out
nt_mae = np.array([mean_absolute_error(y[te], norm_table_predict(X[tr], y[tr], X[te])) for tr, te in splits])
nt_r2 = np.array([r2_score(y[te], norm_table_predict(X[tr], y[tr], X[te])) for tr, te in splits])
nt_rmse = np.array([np.sqrt(mean_squared_error(y[te], norm_table_predict(X[tr], y[tr], X[te]))) for tr, te in splits])
print("\n=== NORM-TABLE BASELINE (sex x age-band mean, same 50 outer folds) ===")
print(f"MAE {nt_mae.mean():.2f}   R2 {nt_r2.mean():.3f}")
print("TABLE 2 ROW (mean [95% CI over repeats]):")
for _lab, _arr in [("MAE", nt_mae), ("RMSE", nt_rmse), ("R2", nt_r2)]:
    _mu, _lo, _hi = ci95(_arr); print(f"  Norm table {_lab}: {_mu:.2f} [{_lo:.2f}, {_hi:.2f}]")
for other in ["Random forest", "Linear regression"]:
    diff = np.array(fold_scores[other]["mae"]) - nt_mae
    tstat = diff.mean() / np.sqrt((1 / k + n_te / n_tr) * diff.var(ddof=1))
    pval = 2 * (1 - stats.t.cdf(abs(tstat), k - 1))
    print(f"{other} - norm table: mean MAE diff {diff.mean():+.3f}, t={tstat:.2f}, p={pval:.3f}  (negative = model better)")

# Do lifestyle variables add anything? (RF with fixed hyperparameters, pipeline keeps imputation inside folds)
from sklearn.model_selection import cross_val_score
rf_fixed = Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("m", RandomForestRegressor(n_estimators=200, min_samples_leaf=8, random_state=SEED, n_jobs=-1))])
cvr = RepeatedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=SEED)
print("\n=== REDUCED MODELS: does lifestyle add anything? (RF, fixed hyperparameters, R2 mean over folds) ===")
for lab, cols in {"age only": ["age"], "age + sex": ["age", "male"],
                  "age + sex + leisure": ["age", "male", "spare"], "all predictors": PRED}.items():
    sc = cross_val_score(rf_fixed, d[cols].values, d.y.values, cv=cvr, scoring="r2")
    print(f"{lab:22s} R2 = {sc.mean():.3f}  (SD across folds {sc.std():.3f})")
if DROP_WORK_ACTIVITY:
    tmp = d[PRED].copy(); tmp["work"] = d.work.fillna(0); tmp["work_missing"] = d.work.isna().astype(float)
    sc = cross_val_score(rf_fixed, tmp.values, d.y.values, cv=cvr, scoring="r2")
    print(f"{'+ work (blank=0, + flag)':22s} R2 = {sc.mean():.3f}  (SD across folds {sc.std():.3f})   <- sensitivity only")
cc = d[PRED + ["y"]].dropna()
sc = cross_val_score(rf_fixed, cc[PRED].values, cc.y.values, cv=cvr, scoring="r2")
print(f"Complete cases only (n={len(cc)}): R2 = {sc.mean():.3f}")

# Sensitivity: refit RF/GBR without flagged outliers
Xs, ys = d.loc[~mask_out, PRED].values, d.loc[~mask_out, "y"].values
pipe, grid = make("Random forest")
gs = GridSearchCV(pipe, grid, cv=KFold(5, shuffle=True, random_state=SEED), scoring="r2").fit(Xs, ys)
print(f"\nOutlier sensitivity (RF, outliers removed, 5-fold CV R2): {gs.best_score_:.3f}")

# ----------------------------------------------------------------------------
# 6. Final model on a held-out test set + bootstrap CIs
# ----------------------------------------------------------------------------
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
pipe, grid = make("Random forest")
final = GridSearchCV(pipe, grid, cv=KFold(5, shuffle=True, random_state=SEED),
                     scoring="neg_mean_absolute_error").fit(Xtr, ytr)
pte = final.predict(Xte)
rng = np.random.default_rng(SEED)
bs = {"mae": [], "rmse": [], "r2": []}
for _ in range(2000):
    i = rng.integers(0, len(yte), len(yte))
    bs["mae"].append(mean_absolute_error(yte[i], pte[i]))
    bs["rmse"].append(np.sqrt(mean_squared_error(yte[i], pte[i])))
    bs["r2"].append(r2_score(yte[i], pte[i]))
print(f"\n=== HELD-OUT TEST SET (n={len(yte)}), best params {final.best_params_} ===")
print(f"MAE  {mean_absolute_error(yte,pte):.2f} 95%CI [{np.percentile(bs['mae'],2.5):.2f}, {np.percentile(bs['mae'],97.5):.2f}]")
print(f"RMSE {np.sqrt(mean_squared_error(yte,pte)):.2f} 95%CI [{np.percentile(bs['rmse'],2.5):.2f}, {np.percentile(bs['rmse'],97.5):.2f}]")
print(f"R2   {r2_score(yte,pte):.3f} 95%CI [{np.percentile(bs['r2'],2.5):.3f}, {np.percentile(bs['r2'],97.5):.3f}]")
print(f"MAE as % of mean target: {100*mean_absolute_error(yte,pte)/d.y.mean():.1f}%")

# ----------------------------------------------------------------------------
# 7. Feature importance: permutation on held-out data (+ MDI for comparison) (major 6)
# ----------------------------------------------------------------------------
pi = permutation_importance(final.best_estimator_, Xte, yte, n_repeats=50,
                            random_state=SEED, scoring="neg_mean_absolute_error")
mdi = final.best_estimator_.named_steps["m"].feature_importances_
imp = pd.DataFrame({"feature": PRED,
                    "permutation_dMAE_mean": pi.importances_mean,
                    "permutation_dMAE_sd": pi.importances_std,
                    "MDI": mdi}).sort_values("permutation_dMAE_mean", ascending=False)
print("\n=== FEATURE IMPORTANCE (permutation on held-out test set; MDI shown for contrast) ===")
print(imp.to_string(index=False)); imp.to_csv(f"{OUT}/feature_importance.csv", index=False)
fig, ax = plt.subplots(figsize=(6, 3.6))
imp2 = imp.iloc[::-1]
ax.barh(imp2.feature, imp2.permutation_dMAE_mean, xerr=imp2.permutation_dMAE_sd, color="#2E5597")
ax.set_xlabel("Increase in test MAE when feature is permuted"); plt.tight_layout()
plt.savefig(f"{OUT}/fig_permutation_importance.png", dpi=300); plt.close()
print("Predictor correlations (|rho| > 0.5 means importance is shared):")
print(pd.DataFrame(X, columns=PRED).corr(method="spearman").round(2).to_string())

# ----------------------------------------------------------------------------
# 8. Predicted vs observed plot + out-of-fold residual spread for intervals
# ----------------------------------------------------------------------------
oof = np.zeros(len(y)); cnt = np.zeros(len(y))
for te, p_ in fold_pred["Random forest"]:
    oof[te] += p_; cnt[te] += 1
oof /= cnt
res = y - oof
lo90, hi90 = np.percentile(res, [5, 95]); sd_res = res.std(ddof=1)
print(f"\nOut-of-fold residual SD = {sd_res:.2f}; empirical 90% residual band [{lo90:.2f}, {hi90:.2f}]")
d["oof"] = oof; d["res"] = res
print("\n=== ERROR BY GROUP (out-of-fold) ===")
band = {}
for nm, g in [("female", d[d.male == 0]), ("male", d[d.male == 1])]:
    lo_, hi_ = np.percentile(g.res, [5, 95]); band[nm] = (lo_, hi_, g.res.std(ddof=1))
    print(f"{nm}: n={len(g)}, MAE {g.res.abs().mean():.2f}, residual SD {g.res.std(ddof=1):.2f}, 90% band [{lo_:.2f}, {hi_:.2f}]")
print(d.groupby("age_group", observed=True)["res"].agg(["mean", "std", lambda r: r.abs().mean()]).round(2).to_string())
fig, ax = plt.subplots(figsize=(4.6, 4.4))
ax.scatter(y, oof, s=10, alpha=.6, color="#2E5597")
lim = [min(y.min(), oof.min()), max(y.max(), oof.max())]
ax.plot(lim, lim, "k--", lw=1); ax.set_xlabel("Observed"); ax.set_ylabel("Predicted (out-of-fold)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_pred_vs_obs.png", dpi=300); plt.close()

# ----------------------------------------------------------------------------
# 9. Illustrative profiles: model output + screening flag (z of residual)
#    No clinical safety claim: the flag is statistical ("below expected for profile")
# ----------------------------------------------------------------------------
final_all = make("Random forest")
fa = GridSearchCV(final_all[0], final_all[1], cv=KFold(5, shuffle=True, random_state=SEED),
                  scoring="neg_mean_absolute_error").fit(X, y)
profiles = pd.DataFrame([
    # age, male, packyears, work, spare  (+ extras if you added them)
    [25, 1, 0, 3, 3], [45, 1, 0, 2, 3], [63, 0, 5, 2, 1]], columns=["age", "male", "packyears", "work", "spare"])
for e in EXTRA_PREDICTORS:
    profiles[e] = d[e].median()
pr = fa.predict(profiles[PRED].values)
out = profiles.drop(columns=["work"]) if DROP_WORK_ACTIVITY else profiles.copy()
out["predicted"] = pr.round(2)
out["90%_band_low"] = (pr + lo90).round(2)
out["90%_band_high"] = (pr + hi90).round(2)
out["flag_if_measured_below"] = (pr - 1.0 * sd_res).round(2)   # < -1 SD of residuals
sx = profiles["male"].map({1: "male", 0: "female"})
out["band_low_sex_specific"] = [round(p_ + band[k][0], 2) for p_, k in zip(pr, sx)]
out["band_high_sex_specific"] = [round(p_ + band[k][1], 2) for p_, k in zip(pr, sx)]
out["flag_below_sex_specific"] = [round(p_ - band[k][2], 2) for p_, k in zip(pr, sx)]
print("\n=== ILLUSTRATIVE PROFILES (copy into the case table) ===")
print(out.to_string(index=False)); out.to_csv(f"{OUT}/table_illustrative_profiles.csv", index=False)

# ----------------------------------------------------------------------------
# 10. Exponential decay: analytic facts only (major comments 2, 3, 7)
#     F(t) = F0*exp(-k t);  time to 50% of F0:  T50 = ln2/k  (F0 cancels)
#     k is NOT estimable from this cross-sectional dataset -> scenario values only.
# ----------------------------------------------------------------------------
print("\n=== EXPONENTIAL MODEL (analytic; k values are HYPOTHETICAL scenarios, not estimates) ===")
for kk in [0.004, 0.006, 0.008, 0.010, 0.014]:
    print(f"k={kk:.3f} 1/s -> T50 = ln2/k = {np.log(2)/kk:6.1f} s  (identical for every F0)")
print("\nForce remaining after 30 s for the illustrative profiles (scenario k only):")
for _, r_ in out.iterrows():
    print(f"profile age={int(r_['age'])}: predicted F0={r_['predicted']:.2f} -> "
          f"F(30s) = {r_['predicted']*np.exp(-0.005*30):.2f} (k=0.005), "
          f"{r_['predicted']*np.exp(-0.010*30):.2f} (k=0.010)")
print("\nDONE. Figures and CSV tables are in:", OUT)