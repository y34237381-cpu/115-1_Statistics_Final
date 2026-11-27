# -*- coding: utf-8 -*-
"""
Soil respiration (Rs) in forests vs. grasslands -- SRDB v5
=============================================================
Statistics final project:
  Q1. Within the overlapping MAT range, does annual Rs differ between Forest and Grassland?
  Q2. Do sites with higher mean annual temperature (MAT) have higher annual Rs?
  Q3. Is the strength of the MAT-Rs relationship different between Forest and Grassland?

Usage (VS Code, .py or .ipynb):
  Put this file and `srdb-data-V5.csv` in the same folder, then run it from that folder.
  Figures are saved to ./output_figures/ (PNG, 300 dpi); all results are printed to the console.
"""

import os
import re
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

# --------------------------------------------------------------------------
# 0. Global settings
# --------------------------------------------------------------------------
ALPHA = 0.05
OUT_DIR = "output_figures"
os.makedirs(OUT_DIR, exist_ok=True)

COLORS = {"Forest": "#2E7D32", "Grassland": "#EF6C00"}   # fixed colors for the two ecosystems
ORDER = ["Forest", "Grassland"]
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")


def banner(text):
    """Print a clearly visible section header."""
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def fmt_p(p):
    """Format a p-value for printing."""
    return "< 1e-300" if p == 0 else (f"{p:.4g}" if p >= 1e-4 else f"{p:.3e}")


def decision(p):
    return "Reject H0" if p < ALPHA else "Fail to reject H0"


# --------------------------------------------------------------------------
# 1. Load data and filter (print the number of records after each step)
# --------------------------------------------------------------------------
banner("STEP 1. Data filtering")

# IMPORTANT: keep_default_na=False.
# pandas' default NA list includes the string "None", which would turn every
# Manipulation == "None" (the un-manipulated control) into NaN.
# So we switch the defaults off and list the missing-value markers ourselves.
df = pd.read_csv(
    "srdb-data-V5.csv",
    na_values=["NA", "NaN", "", "-9999"],
    keep_default_na=False,
    low_memory=False,
)

n0 = len(df)
print(f"[1.1] Raw records                                      : {n0:>6,}")

# 1.2 Keep Forest / Grassland (ignore case and surrounding whitespace)
df["Ecosystem_type"] = df["Ecosystem_type"].astype("string").str.strip().str.title()
df = df[df["Ecosystem_type"].isin(ORDER)].copy()
print(f"[1.2] Ecosystem_type in {{Forest, Grassland}}            : {len(df):>6,}")

# 1.3 Keep un-manipulated controls only
manip = df["Manipulation"].astype("string").str.strip().str.lower()
df = df[manip == "none"].copy()
print(f"[1.3] Manipulation == 'None'                           : {len(df):>6,}")

# 1.4 Remove flagged / duplicated records
#     Quality_flag may hold several flags, e.g. "Q03,Q10" or "Q01, Q11".
#     "Q1[0-4]" matches Q10-Q14 exactly and does NOT match e.g. Q16 or Q1.
flag_bad = df["Quality_flag"].astype("string").str.contains(r"Q1[0-4]", regex=True, na=False)
dup_bad = df["Duplicate_record"].notna()
df = df[~(flag_bad | dup_bad)].copy()
print(f"[1.4] Drop Quality_flag Q10-Q14 or Duplicate_record     : {len(df):>6,}"
      f"   (flagged: {int(flag_bad.sum())}, duplicate: {int(dup_bad.sum())})")

# 1.5 Remove alkali-absorption (soda lime) measurements
meth = df["Meas_method"].astype("string")
alk_bad = meth.str.contains("alkali absorption|soda lime", case=False, regex=True, na=False)
df = df[~alk_bad].copy()
print(f"[1.5] Drop 'Alkali absorption' / 'soda lime'            : {len(df):>6,}   (removed: {int(alk_bad.sum())})")

# 1.6 Remove missing / invalid values (Rs must be > 0 so that log(Rs) exists)
df = df.dropna(subset=["Rs_annual", "MAT", "Ecosystem_type"]).copy()
df["Rs_annual"] = pd.to_numeric(df["Rs_annual"], errors="coerce")
df["MAT"] = pd.to_numeric(df["MAT"], errors="coerce")
df = df.dropna(subset=["Rs_annual", "MAT"])
df = df[df["Rs_annual"] > 0].copy()
print(f"[1.6] Non-missing Rs_annual, MAT; Rs_annual > 0         : {len(df):>6,}")

print("\nRecords left per ecosystem type:")
print(df["Ecosystem_type"].value_counts().reindex(ORDER).to_string())


# --------------------------------------------------------------------------
# 2. Site-level aggregation (repeated measurements at one place are NOT independent)
# --------------------------------------------------------------------------
banner("STEP 2. Site-level aggregation")

# Site key = rounded (lat, lon) + ecosystem type; fall back to Site_ID if coordinates are missing.
has_xy = df["Latitude"].notna() & df["Longitude"].notna()
key_xy = (
    df["Latitude"].round(3).astype("string") + "_"
    + df["Longitude"].round(3).astype("string") + "_"
    + df["Ecosystem_type"]
)
key_id = "SITEID_" + df["Site_ID"].astype("string") + "_" + df["Ecosystem_type"]
df["site_key"] = key_xy.where(has_xy, key_id)

n_no_key = int(df["site_key"].isna().sum())
print(f"Records using lat/lon key: {int(has_xy.sum()):,}; "
      f"fallback to Site_ID: {int((~has_xy).sum()):,}; "
      f"records with no usable key (dropped): {n_no_key:,}")
df = df.dropna(subset=["site_key"])

sites = (
    df.groupby("site_key", as_index=False)
      .agg(Ecosystem_type=("Ecosystem_type", "first"),
           Rs_annual=("Rs_annual", "mean"),
           MAT=("MAT", "mean"),
           n_records=("Rs_annual", "size"),
           n_studies=("Study_number", "nunique"))
)
sites["log_Rs"] = np.log(sites["Rs_annual"])

print(f"\nRecords before aggregation : {len(df):,}")
print(f"Independent sites after    : {len(sites):,}")
print("\nIndependent sites per ecosystem (n):")
print(sites["Ecosystem_type"].value_counts().reindex(ORDER).to_string())
print(f"\nMean records per site: {sites['n_records'].mean():.2f}  (max {sites['n_records'].max()})")

forest = sites[sites["Ecosystem_type"] == "Forest"]
grass = sites[sites["Ecosystem_type"] == "Grassland"]
if len(forest) < 4 or len(grass) < 4:
    raise SystemExit("Too few sites in one group for the planned tests.")


# --------------------------------------------------------------------------
# 3. Descriptive statistics and figures
# --------------------------------------------------------------------------
banner("STEP 3. Descriptive statistics and figures")


def describe(x):
    q1, q3 = np.percentile(x, [25, 75])
    return pd.Series({"n": len(x), "Mean": x.mean(), "SD": x.std(ddof=1),
                      "Median": np.median(x), "IQR": q3 - q1})


rows = []
for eco in ORDER:
    sub = sites[sites["Ecosystem_type"] == eco]
    for var in ["Rs_annual", "log_Rs", "MAT"]:
        s = describe(sub[var])
        s.name = (eco, var)
        rows.append(s)
desc = pd.DataFrame(rows)
desc.index = pd.MultiIndex.from_tuples(desc.index, names=["Ecosystem", "Variable"])
desc["n"] = desc["n"].astype(int)
print(desc.to_string())

# ---- Fig 1: distributions (rows = variable, columns = ecosystem) -----------
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for j, eco in enumerate(ORDER):
    sub = sites[sites["Ecosystem_type"] == eco]
    sns.histplot(sub["Rs_annual"], kde=True, bins=25, color=COLORS[eco], ax=axes[0, j])
    axes[0, j].set_title(f"{eco} (n = {len(sub)})")
    axes[0, j].set_xlabel(r"Annual Rs (g C m$^{-2}$ yr$^{-1}$)")
    axes[0, j].set_ylabel("Number of sites")
    sns.histplot(sub["log_Rs"], kde=True, bins=25, color=COLORS[eco], ax=axes[1, j])
    axes[1, j].set_title(f"{eco} (n = {len(sub)})")
    axes[1, j].set_xlabel("ln(Annual Rs)")
    axes[1, j].set_ylabel("Number of sites")
fig.suptitle("Distribution of annual soil respiration by ecosystem type", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig1_distributions.png"), dpi=300)
plt.close(fig)

# ---- Fig 2: boxplots --------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
sns.boxplot(data=sites, x="Ecosystem_type", y="Rs_annual", order=ORDER, palette=COLORS,
            hue="Ecosystem_type", legend=False, ax=axes[0],
            flierprops=dict(marker="o", markersize=4, markerfacecolor="black"))
axes[0].set_xlabel("Ecosystem type")
axes[0].set_ylabel(r"Annual Rs (g C m$^{-2}$ yr$^{-1}$)")
axes[0].set_title("Annual Rs (raw scale)")
sns.boxplot(data=sites, x="Ecosystem_type", y="log_Rs", order=ORDER, palette=COLORS,
            hue="Ecosystem_type", legend=False, ax=axes[1],
            flierprops=dict(marker="o", markersize=4, markerfacecolor="black"))
axes[1].set_xlabel("Ecosystem type")
axes[1].set_ylabel("ln(Annual Rs)")
axes[1].set_title("ln(Annual Rs)")
fig.suptitle("Boxplots of annual soil respiration (line = median, dots = outliers)", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig2_boxplots.png"), dpi=300)
plt.close(fig)

# ---- Fig 3: MAT vs Rs with OLS lines and 95% CI bands -----------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
for ax, yvar, ylab in [(axes[0], "Rs_annual", r"Annual Rs (g C m$^{-2}$ yr$^{-1}$)"),
                       (axes[1], "log_Rs", "ln(Annual Rs)")]:
    for eco in ORDER:
        sub = sites[sites["Ecosystem_type"] == eco]
        sns.regplot(data=sub, x="MAT", y=yvar, ci=95, color=COLORS[eco], ax=ax,
                    scatter_kws=dict(s=22, alpha=0.55), line_kws=dict(linewidth=2),
                    label=f"{eco} (n = {len(sub)})")
    sns.regplot(data=sites, x="MAT", y=yvar, ci=95, scatter=False, color="black", ax=ax,
                line_kws=dict(linewidth=2, linestyle="--"), label=f"Overall (n = {len(sites)})")
    ax.set_xlabel("Mean annual temperature, MAT (\u00b0C)")
    ax.set_ylabel(ylab)
    ax.legend(loc="upper left", fontsize=9)
axes[0].set_title("MAT vs. annual Rs")
axes[1].set_title("MAT vs. ln(annual Rs)")
fig.suptitle("Temperature and soil respiration (OLS lines with 95% confidence bands)", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig3_mat_vs_rs.png"), dpi=300)
plt.close(fig)
print("\nSaved: fig1_distributions.png, fig2_boxplots.png, fig3_mat_vs_rs.png")


# --------------------------------------------------------------------------
# 4. Checking assumptions
# --------------------------------------------------------------------------
banner("STEP 4. Assumption checks")

print("Shapiro-Wilk normality test (H0: data are normally distributed)")
sw_rows = []
for eco in ORDER:
    sub = sites[sites["Ecosystem_type"] == eco]
    for var in ["Rs_annual", "log_Rs"]:
        W, p = stats.shapiro(sub[var])
        sw_rows.append({"Ecosystem": eco, "Variable": var, "n": len(sub),
                        "W": W, "p-value": fmt_p(p), "Normal at 0.05?": "Yes" if p >= ALPHA else "No"})
print(pd.DataFrame(sw_rows).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(10, 9))
for i, eco in enumerate(ORDER):
    sub = sites[sites["Ecosystem_type"] == eco]
    for j, (var, lab) in enumerate([("Rs_annual", "Annual Rs"), ("log_Rs", "ln(Annual Rs)")]):
        ax = axes[i, j]
        stats.probplot(sub[var], dist="norm", plot=ax)
        ax.get_lines()[0].set_markerfacecolor(COLORS[eco])
        ax.get_lines()[0].set_markeredgecolor(COLORS[eco])
        ax.get_lines()[0].set_markersize(4)
        ax.get_lines()[1].set_color("black")
        ax.set_title(f"{eco}: {lab}")
        ax.set_xlabel("Theoretical quantiles")
        ax.set_ylabel("Sample quantiles")
fig.suptitle("Normal Q-Q plots", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig4_qqplots.png"), dpi=300)
plt.close(fig)
print("Saved: fig4_qqplots.png")

lev_stat, lev_p = stats.levene(forest["log_Rs"], grass["log_Rs"], center="median")
print("\nLevene test on ln(Rs) (H0: equal variances; center = median)")
print(f"  statistic = {lev_stat:.4f}, p-value = {fmt_p(lev_p)}  ->  "
      f"{'variances differ' if lev_p < ALPHA else 'no evidence that variances differ'} at alpha = {ALPHA}")
print(f"  (Welch's t-test is used in Q1 either way, so equal variances are not required.)")


# --------------------------------------------------------------------------
# Helper: Fisher z confidence interval for a Pearson correlation
# --------------------------------------------------------------------------
def fisher_ci(r, n, alpha=ALPHA):
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    zc = stats.norm.ppf(1 - alpha / 2)
    return np.tanh(z - zc * se), np.tanh(z + zc * se)


# --------------------------------------------------------------------------
# 5. Q1: Forest vs Grassland in the overlapping MAT range
# --------------------------------------------------------------------------
banner("STEP 5. Q1: Forest vs Grassland within the overlapping MAT range (two-tailed)")

lo = max(forest["MAT"].min(), grass["MAT"].min())
hi = min(forest["MAT"].max(), grass["MAT"].max())
print(f"MAT range  Forest: [{forest['MAT'].min():.2f}, {forest['MAT'].max():.2f}] \u00b0C")
print(f"MAT range  Grassland: [{grass['MAT'].min():.2f}, {grass['MAT'].max():.2f}] \u00b0C")
print(f"Overlapping MAT interval: [{lo:.2f}, {hi:.2f}] \u00b0C")

f_ov = forest[(forest["MAT"] >= lo) & (forest["MAT"] <= hi)]
g_ov = grass[(grass["MAT"] >= lo) & (grass["MAT"] <= hi)]
n1, n2 = len(f_ov), len(g_ov)
print(f"Sites in the overlap: Forest n = {n1}, Grassland n = {n2}")

if n1 < 3 or n2 < 3:
    print("Too few sites in the overlap for a reliable test; skipping Q1 tests.")
else:
    a, b = f_ov["log_Rs"].to_numpy(), g_ov["log_Rs"].to_numpy()
    print("\nH0: mean ln(Rs) of Forest = mean ln(Rs) of Grassland   |   H1: they differ")

    # Welch t-test (scipy) + manual Welch-Satterthwaite df and CI
    t_stat, p_t = stats.ttest_ind(a, b, equal_var=False)
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(v1 / n1 + v2 / n2)
    df_w = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    diff = a.mean() - b.mean()
    tc = stats.t.ppf(1 - ALPHA / 2, df_w)
    ci_lo, ci_hi = diff - tc * se, diff + tc * se

    print("\nWelch two-sample t-test on ln(Rs)")
    print(f"  mean ln(Rs): Forest = {a.mean():.4f}, Grassland = {b.mean():.4f}")
    print(f"  mean difference (Forest - Grassland) = {diff:.4f}")
    print(f"  t = {t_stat:.4f}, df (Welch-Satterthwaite) = {df_w:.2f}, two-tailed p = {fmt_p(p_t)}")
    print(f"  95% CI of the difference: [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"  Decision at alpha = {ALPHA}: {decision(p_t)}")
    print("\n  Back-transformed to the original scale (ratio of geometric means):")
    print(f"  Forest / Grassland ratio = {np.exp(diff):.3f}   95% CI [{np.exp(ci_lo):.3f}, {np.exp(ci_hi):.3f}]")

    # Mann-Whitney U as a sensitivity check
    u_stat, p_u = stats.mannwhitneyu(a, b, alternative="two-sided")
    print("\nMann-Whitney U test (sensitivity check, no normality needed)")
    print(f"  U = {u_stat:.1f}, two-tailed p = {fmt_p(p_u)}  ->  {decision(p_u)}")
    print(f"  Medians of raw Rs in the overlap: Forest = {f_ov['Rs_annual'].median():.1f}, "
          f"Grassland = {g_ov['Rs_annual'].median():.1f} g C m^-2 yr^-1")


# --------------------------------------------------------------------------
# 6. Q2: MAT vs ln(Rs), all independent sites
# --------------------------------------------------------------------------
banner("STEP 6. Q2: MAT and ln(Rs), all independent sites (two-tailed)")

n_all = len(sites)
r, p_r = stats.pearsonr(sites["MAT"], sites["log_Rs"])
rl, rh = fisher_ci(r, n_all)
t_r = r * np.sqrt(n_all - 2) / np.sqrt(1 - r ** 2)
df_r = n_all - 2
p_t_r = 2 * stats.t.sf(abs(t_r), df_r)

print("H0: rho = 0   |   H1: rho != 0")
print(f"  n = {n_all}")
print(f"  Pearson r = {r:.4f}   (r^2 = {r**2:.4f})")
print(f"  95% CI (Fisher z) = [{rl:.4f}, {rh:.4f}]")
print(f"  t = {t_r:.4f}, df = {df_r}, two-tailed p = {fmt_p(p_t_r)}   (scipy p = {fmt_p(p_r)})")
print(f"  Decision at alpha = {ALPHA}: {decision(p_t_r)}")

rho_s, p_s = stats.spearmanr(sites["MAT"], sites["log_Rs"])
print("\nSpearman rank correlation (sensitivity check)")
print(f"  rho_s = {rho_s:.4f}, two-tailed p = {fmt_p(p_s)}  ->  {decision(p_s)}")


# --------------------------------------------------------------------------
# 7. Q3: is the MAT-Rs correlation different between Forest and Grassland?
# --------------------------------------------------------------------------
banner("STEP 7. Q3: Compare correlations, Forest vs Grassland (two-tailed)")

n_f, n_g = len(forest), len(grass)
r1, _ = stats.pearsonr(forest["MAT"], forest["log_Rs"])
r2, _ = stats.pearsonr(grass["MAT"], grass["log_Rs"])
c1 = fisher_ci(r1, n_f)
c2 = fisher_ci(r2, n_g)
print(f"Forest    : n1 = {n_f}, r1 = {r1:.4f}, 95% CI [{c1[0]:.4f}, {c1[1]:.4f}]")
print(f"Grassland : n2 = {n_g}, r2 = {r2:.4f}, 95% CI [{c2[0]:.4f}, {c2[1]:.4f}]")

z1, z2 = np.arctanh(r1), np.arctanh(r2)
Z = (z1 - z2) / np.sqrt(1.0 / (n_f - 3) + 1.0 / (n_g - 3))
p_Z = 2 * stats.norm.sf(abs(Z))
print("\nH0: rho_forest = rho_grassland   |   H1: rho_forest != rho_grassland")
print(f"  z1 = {z1:.4f}, z2 = {z2:.4f}")
print(f"  Z = {Z:.4f}, two-tailed p = {fmt_p(p_Z)}")
print(f"  Decision at alpha = {ALPHA}: {decision(p_Z)}")

banner("DONE. Figures are in ./output_figures/")