"""
make_figures.py - publication figures with CORRECT labels for the revised manuscript.

Run:   python make_figures.py rawdata.xlsx
Output: folder  figures/  (PNG, 300 dpi) + figures/figures_log.txt

Uses the same data handling and model settings as revision_analysis.py, so the numbers on
the figures match the paper:
  - dominant-hand grip strength (SHD, kg) is the target
  - blank pack-years set to 0 for never-smokers (smoking status = 2)
  - work activity is NOT a predictor (structurally missing in retirees)
  - random forest: 200 trees, no depth limit, minimum leaf size 8 (the settings chosen in the final run)
"""
import sys, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold, train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
SEED = 42
OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# ----------------------------------------------------------------------------
# LABELS - change here once, applies to every figure
# ----------------------------------------------------------------------------
UNIT = "kg"
GRIP = f"Dominant-hand grip strength ({UNIT})"
GRIP_ND = f"Non-dominant-hand grip strength ({UNIT})"
SEX_LABEL = "Sex"
AGE_LABEL = "Age (years)"
FEATURE_NAMES = {"age": "Age", "male": "Sex (male = 1)", "packyears": "Pack-years", "spare": "Leisure activity (1-4)"}
COLOR = "#2E5597"; COL_M = "#2E5597"; COL_F = "#C0504D"

COLS = dict(age="Age (years)", sex="Gender (M/F)", packyears="Packyears",
            work="Activitylevel work (1-4)", spare="Activitylevel sparetime (1-4)",
            target="SHD", target_nd="SHND")
SMOKE_COL = "Smokingstatus (Yes=1, No=2, previously=3)"

sns.set_style("whitegrid")
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "figure.dpi": 100})

path = sys.argv[1] if len(sys.argv) > 1 else "rawdata.xlsx"
df = pd.read_csv(path) if path.endswith(".csv") else pd.read_excel(path)
df.columns = [str(c).strip() for c in df.columns]

d = pd.DataFrame({
    "age": pd.to_numeric(df[COLS["age"]], errors="coerce"),
    "male": (pd.to_numeric(df[COLS["sex"]], errors="coerce") == 1).astype(float),
    "packyears": pd.to_numeric(df[COLS["packyears"]], errors="coerce"),
    "work": pd.to_numeric(df[COLS["work"]], errors="coerce"),
    "spare": pd.to_numeric(df[COLS["spare"]], errors="coerce"),
    "grip": pd.to_numeric(df[COLS["target"]], errors="coerce"),
    "grip_nd": pd.to_numeric(df[COLS["target_nd"]], errors="coerce"),
})
if SMOKE_COL in df.columns:
    status = pd.to_numeric(df[SMOKE_COL], errors="coerce")
    d.loc[d.packyears.isna() & (status == 2), "packyears"] = 0
d = d.dropna(subset=["grip"]).reset_index(drop=True)
d["Sex"] = d.male.map({1.0: "Male", 0.0: "Female"})
d["Age group"] = pd.cut(d.age, [0, 40, 60, 200], labels=["20-40 y", "41-60 y", "61+ y"])
PRED = ["age", "male", "packyears", "spare"]
log = open(os.path.join(OUT, "figures_log.txt"), "w", encoding="utf-8")
def say(*a):
    msg = " ".join(str(x) for x in a); print(msg); log.write(msg + "\n")
def save(name):
    plt.tight_layout(); plt.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight"); plt.close(); say("saved", name)

say(f"n = {len(d)}")

# ---- Fig 3: distribution of grip strength --------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4.4))
sns.histplot(d.grip, bins=28, kde=True, color=COLOR, ax=ax)
ax.set_xlabel(GRIP); ax.set_ylabel("Number of participants")
ax.set_title("Distribution of dominant-hand grip strength")
save("fig3_distribution_grip_strength.png")

# ---- correlation heatmap (only variables that matter, correctly named) --------------------
cm = d[["age", "male", "packyears", "spare", "work", "grip", "grip_nd"]].rename(columns={
    "age": "Age", "male": "Sex (male = 1)", "packyears": "Pack-years", "spare": "Leisure activity",
    "work": "Work activity", "grip": "Grip, dominant", "grip_nd": "Grip, non-dominant"}).corr(method="spearman")
fig, ax = plt.subplots(figsize=(6.6, 5.4))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, linewidths=.5,
            cbar_kws={"label": "Spearman correlation"}, ax=ax)
ax.set_title("Correlation between predictors and grip strength")
save("fig_correlation_heatmap.png")

# ---- grip by age group -------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.0, 4.8))
sns.boxplot(data=d, x="Age group", y="grip", color="#9DB7DD", fliersize=0, ax=ax)
sns.stripplot(data=d, x="Age group", y="grip", color="black", size=2.6, alpha=.55, jitter=.25, ax=ax)
ax.set_xlabel("Age group"); ax.set_ylabel(GRIP); ax.set_title("Grip strength across age groups")
save("fig_grip_by_age_group.png")

# ---- grip by sex -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(4.8, 4.8))
sns.boxplot(data=d, x="Sex", y="grip", order=["Male", "Female"], palette=[COL_M, COL_F], fliersize=0, boxprops=dict(alpha=.5), ax=ax)
sns.stripplot(data=d, x="Sex", y="grip", order=["Male", "Female"], color="black", size=2.6, alpha=.55, jitter=.25, ax=ax)
ax.set_xlabel(SEX_LABEL); ax.set_ylabel(GRIP); ax.set_title("Grip strength by sex")
save("fig_grip_by_sex.png")

# ---- grip by leisure activity -------------------------------------------------------------
dl = d.dropna(subset=["spare"]).copy(); dl["spare"] = dl.spare.astype(int)
fig, ax = plt.subplots(figsize=(6.0, 4.8))
sns.boxplot(data=dl, x="spare", y="grip", color="#9DB7DD", fliersize=0, ax=ax)
sns.stripplot(data=dl, x="spare", y="grip", color="black", size=2.6, alpha=.55, jitter=.25, ax=ax)
ax.set_xticklabels([f"{k}\n(n={int((dl.spare==k).sum())})" for k in sorted(dl.spare.unique())])
ax.set_xlabel("Leisure activity level (1 = least active, 4 = most active)"); ax.set_ylabel(GRIP)
ax.set_title("Grip strength by leisure activity")
save("fig_grip_by_leisure_activity.png")

# ---- grip by work activity (descriptive only; NOT a model predictor) -----------------------
dw = d.dropna(subset=["work"]).copy(); dw["work"] = dw.work.astype(int)
fig, ax = plt.subplots(figsize=(6.4, 4.8))
sns.boxplot(data=dw, x="work", y="grip", color="#C9C9C9", fliersize=0, ax=ax)
sns.stripplot(data=dw, x="work", y="grip", color="black", size=2.6, alpha=.55, jitter=.25, ax=ax)
ax.set_xticklabels([f"{k}\n(n={int((dw.work==k).sum())})" for k in sorted(dw.work.unique())])
ax.set_xlabel("Work activity level (as recorded in the file)"); ax.set_ylabel(GRIP)
ax.set_title("Grip strength by work activity (descriptive; not a model predictor)")
save("fig_supplementary_grip_by_work_activity.png")

# ---- age vs grip, by sex -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.6, 4.8))
for lab, col in [("Male", COL_M), ("Female", COL_F)]:
    g = d[d.Sex == lab]
    ax.scatter(g.age, g.grip, s=14, alpha=.6, color=col, label=lab)
    xs = np.linspace(g.age.min(), g.age.max(), 100)
    ax.plot(xs, np.polyval(np.polyfit(g.age, g.grip, 2), xs), color=col, lw=2)
ax.set_xlabel(AGE_LABEL); ax.set_ylabel(GRIP); ax.set_title("Grip strength versus age (lines: quadratic fit by sex)"); ax.legend(title=SEX_LABEL)
save("fig_age_vs_grip_by_sex.png")

# ---- models: held-out split, permutation importance, out-of-fold predictions -------------
def rf_pipe(**kw):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("m", RandomForestRegressor(random_state=SEED, n_jobs=-1, **kw))])
GRID = {"m__n_estimators": [200], "m__max_depth": [4, None], "m__min_samples_leaf": [3, 8]}
X, y = d[PRED].values, d.grip.values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
final = GridSearchCV(rf_pipe(), GRID, cv=KFold(5, shuffle=True, random_state=SEED),
                     scoring="neg_mean_absolute_error").fit(Xtr, ytr)
pte = final.predict(Xte)
say(f"held-out: MAE {mean_absolute_error(yte, pte):.2f}, R2 {r2_score(yte, pte):.3f}  (paper: MAE 3.86, R2 0.712)")

pi = permutation_importance(final.best_estimator_, Xte, yte, n_repeats=50, random_state=SEED,
                            scoring="neg_mean_absolute_error")
imp = pd.DataFrame({"f": [FEATURE_NAMES[p] for p in PRED], "m": pi.importances_mean, "s": pi.importances_std}).sort_values("m")
fig, ax = plt.subplots(figsize=(6.6, 3.6))
ax.barh(imp.f, imp.m, xerr=imp.s, color=COLOR, capsize=3)
ax.axvline(0, color="black", lw=.8)
ax.set_xlabel(f"Increase in held-out MAE when the predictor is permuted ({UNIT})")
ax.set_title("Permutation importance for grip-strength prediction (random forest)")
save("fig4_permutation_importance.png")
say("importance:", {r.f: round(r.m, 2) for r in imp.itertuples()}, " (paper: sex 3.89, age 2.82, leisure 0.05, pack-years -0.03)")

# out-of-fold predictions for all participants (5-fold x 10 repeats, averaged per person)
oof = np.zeros(len(y)); cnt = np.zeros(len(y))
for tr, te in RepeatedKFold(n_splits=5, n_repeats=10, random_state=SEED).split(X):
    m = rf_pipe(n_estimators=200, min_samples_leaf=8).fit(X[tr], y[tr])
    oof[te] += m.predict(X[te]); cnt[te] += 1
oof /= cnt; res = y - oof
d["oof"] = oof; d["res"] = res
say(f"out-of-fold: MAE {np.abs(res).mean():.2f}, R2 {r2_score(y, oof):.3f}")

fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
lim = [min(y.min(), oof.min(), pte.min()) - 1, max(y.max(), oof.max(), pte.max()) + 1]
sex_te = np.where(Xte[:, 1] == 1, "Male", "Female")
for lab, col in [("Male", COL_M), ("Female", COL_F)]:
    axes[0].scatter(yte[sex_te == lab], pte[sex_te == lab], s=22, alpha=.8, color=col, label=lab)
    g = d[d.Sex == lab]; axes[1].scatter(g.grip, g.oof, s=10, alpha=.55, color=col, label=lab)
for ax, t in zip(axes, [f"(a) Held-out test set (n = {len(yte)})", f"(b) Out-of-fold, all participants (n = {len(y)})"]):
    ax.plot(lim, lim, "k--", lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(f"Observed grip strength ({UNIT})"); ax.set_ylabel(f"Predicted grip strength ({UNIT})")
    ax.set_title(t); ax.legend(title=SEX_LABEL)
save("fig_predicted_vs_observed.png")

# residuals by sex (shows larger error in men)
fig, ax = plt.subplots(figsize=(4.8, 4.6))
sns.boxplot(data=d, x="Sex", y="res", order=["Male", "Female"], palette=[COL_M, COL_F], fliersize=2, boxprops=dict(alpha=.5), ax=ax)
ax.axhline(0, color="black", lw=.8); ax.set_xlabel(SEX_LABEL); ax.set_ylabel(f"Prediction error: observed - predicted ({UNIT})")
ax.set_title("Out-of-fold prediction error by sex")
save("fig_prediction_error_by_sex.png")
for lab in ["Female", "Male"]:
    g = d[d.Sex == lab]; say(f"{lab}: MAE {g.res.abs().mean():.2f}, residual SD {g.res.std(ddof=1):.2f}  (paper: female 2.88/3.78, male 5.49/7.02)")

# ---- illustrative exponential decay (hypothetical k; NOT estimated from data) --------------
fa = GridSearchCV(rf_pipe(), GRID, cv=KFold(5, shuffle=True, random_state=SEED),
                  scoring="neg_mean_absolute_error").fit(X, y)
prof = pd.DataFrame([[25, 1, 0, 3], [45, 1, 0, 3], [63, 0, 5, 1]], columns=PRED)
pr = fa.predict(prof[PRED].values)
names = ["25-year-old man", "45-year-old man", "63-year-old woman"]
say("illustrative predictions:", dict(zip(names, np.round(pr, 2))), " (paper Table 3: 34.70, 37.48, 17.74)")
t = np.linspace(0, 200, 400)
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
for ax, k in zip(axes, [0.005, 0.010]):
    for nm, f0, c in zip(names, pr, ["#2E5597", "#4F9D69", "#C0504D"]):
        ax.plot(t, f0 * np.exp(-k * t), color=c, label=f"{nm} (F0 = {f0:.1f} {UNIT})")
        ax.plot([np.log(2) / k], [f0 / 2], "o", color=c, ms=5)
    ax.axvline(np.log(2) / k, color="grey", ls=":", lw=1)
    ax.text(np.log(2) / k + 3, ax.get_ylim()[1] * .92 if ax.get_ylim()[1] > 1 else 30, f"T50 = ln2/k = {np.log(2)/k:.1f} s\n(same for every profile)", fontsize=8.5, va="top")
    ax.set_title(f"Hypothetical k = {k:.3f} per s"); ax.set_xlabel("Time (s)"); ax.set_xlim(-5, 235)
axes[0].set_ylabel(f"Illustrative force F(t) ({UNIT})"); axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("Illustrative exponential decay F(t) = F0 e^(-kt); k is hypothetical, not estimated from these data", fontsize=11, y=1.02)
save("fig5_illustrative_exponential_decay.png")

say("DONE. Figures are in the folder:", OUT)
log.close()
