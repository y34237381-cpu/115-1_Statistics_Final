# 生態系與氣候對土壤呼吸的影響：以 SRDB v5 分析森林與草地

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

os.makedirs("output_figures", exist_ok=True)
sns.set_theme(style="whitegrid")

alpha = 0.05
B = 10000      # bootstrap 次數
SEED = 42      # 固定 random seed
color = {"Forest": "#2E7D32", "Grassland": "#EF6C00"}
eco_list = ["Forest", "Grassland"]


# =========================================================
# 讀資料、篩選
# =========================================================
print("=" * 60)
print("資料篩選")
print("=" * 60)

df = pd.read_csv("srdb-data-V5.csv",
                 na_values=["NA", "NaN", "", "-9999"],
                 keep_default_na=False,
                 low_memory=False)
print("原始資料:", len(df))

# (1) 只留森林跟草地（有些寫法有空白或大小寫不同）
df["Ecosystem_type"] = df["Ecosystem_type"].astype("string").str.strip().str.title()
df = df[df["Ecosystem_type"].isin(eco_list)]
print("只保留森林與草地:", len(df))

# (2) 只留沒有人為處理的 (Manipulation == None)
df = df[df["Manipulation"].astype("string").str.strip().str.lower() == "none"]
print("排除有人為處理:", len(df))

# (3) 品質旗標有 Q10~Q14 的、或是標示重複的，都刪掉
# Quality_flag 有時候一格有好幾個旗標 (例如 "Q03,Q10")
bad_flag = df["Quality_flag"].astype("string").str.contains(r"Q1[0-4]", na=False)
bad_dup = df["Duplicate_record"].notna()
print("  (品質旗標有問題:", bad_flag.sum(), "筆, 標為重複:", bad_dup.sum(), "筆, 兩個有重疊)")
df = df[~(bad_flag | bad_dup)]
print("排除品質有問題或重複:", len(df))

# (4) 鹼液吸收法 (資料說明建議排除)
bad_method = df["Meas_method"].astype("string").str.contains("alkali absorption|soda lime",
                                                               case=False, na=False)
df = df[~bad_method]
print("排除鹼液吸收法:", len(df))

df_step4 = df.copy()   # 算缺值比例

# (5) 缺 MAT 或 Rs_annual 的刪掉，Rs_annual 不是正的也刪掉（要取 log）
print("  (Rs_annual <= 0 的有", (df["Rs_annual"] <= 0).sum(), "筆)")
df = df.dropna(subset=["Rs_annual", "MAT"])
df = df[df["Rs_annual"] > 0]
print("排除缺值與呼吸量不為正:", len(df))
print(df["Ecosystem_type"].value_counts().to_string())


# =========================================================
# 合併成樣區
# =========================================================
print()
print("=" * 60)
print("合併成樣區")
print("=" * 60)

# 座標(取到小數點後3位) + 生態系 當作樣區的 key
has_xy = df["Latitude"].notna() & df["Longitude"].notna()
key_xy = (df["Latitude"].round(3).astype("string") + "_" +
          df["Longitude"].round(3).astype("string") + "_" + df["Ecosystem_type"])
key_id = "SITEID_" + df["Site_ID"].astype("string") + "_" + df["Ecosystem_type"]
df["site_key"] = key_xy.where(has_xy, key_id)
print("用座標:", has_xy.sum(), "筆, 沒座標改用 Site_ID:", (~has_xy).sum(), "筆")

# 同一個樣區各年取平均
sites = df.groupby("site_key").agg(eco=("Ecosystem_type", "first"),
                                   Rs=("Rs_annual", "mean"),
                                   MAT=("MAT", "mean"),
                                   MAP=("MAP", "mean"),
                                   lat=("Latitude", "mean"),
                                   n_rec=("Rs_annual", "size")).reset_index()
sites["lnRs"] = np.log(sites["Rs"])

print("樣區數:", len(sites))
print(sites["eco"].value_counts().to_string())
print("平均每個樣區有", round(sites["n_rec"].mean(), 2), "筆紀錄, 最多", sites["n_rec"].max(), "筆")

forest = sites[sites["eco"] == "Forest"]
grass = sites[sites["eco"] == "Grassland"]


# =========================================================
# 敘述性統計跟圖
# =========================================================
print()
print("=" * 60)
print("3. 敘述性統計")
print("=" * 60)

rows = []
for eco in eco_list:
    sub = sites[sites["eco"] == eco]
    for v in ["Rs", "lnRs", "MAT"]:
        x = sub[v]
        q1, q3 = np.percentile(x, [25, 75])
        rows.append([eco, v, len(x), x.mean(), x.std(ddof=1), x.median(), q3 - q1])
desc = pd.DataFrame(rows, columns=["生態系", "變數", "n", "Mean", "SD", "Median", "IQR"])
print(desc.round(3).to_string(index=False))

# 直方圖 + KDE （上面 Rs, 下面 ln(Rs)）
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
for j, eco in enumerate(eco_list):
    sub = sites[sites["eco"] == eco]
    sns.histplot(sub["Rs"], kde=True, bins=25, color=color[eco], ax=ax[0, j])
    ax[0, j].set_title(f"{eco} (n = {len(sub)})")
    ax[0, j].set_xlabel("Annual Rs (g C m$^{-2}$ yr$^{-1}$)")
    ax[0, j].set_ylabel("Number of sites")
    sns.histplot(sub["lnRs"], kde=True, bins=25, color=color[eco], ax=ax[1, j])
    ax[1, j].set_title(f"{eco} (n = {len(sub)})")
    ax[1, j].set_xlabel("ln(Annual Rs)")
    ax[1, j].set_ylabel("Number of sites")
fig.suptitle("Distribution of annual soil respiration by ecosystem type")
fig.tight_layout()
fig.savefig("output_figures/fig1_distributions.png", dpi=300)
plt.close(fig)

# 箱形圖
fig, ax = plt.subplots(1, 2, figsize=(10, 5))
sns.boxplot(data=sites, x="eco", y="Rs", order=eco_list, hue="eco", palette=color,
            legend=False, ax=ax[0], flierprops=dict(marker="o", markersize=4, markerfacecolor="black"))
ax[0].set_title("Annual Rs (raw scale)")
ax[0].set_xlabel("Ecosystem type")
ax[0].set_ylabel("Annual Rs (g C m$^{-2}$ yr$^{-1}$)")
sns.boxplot(data=sites, x="eco", y="lnRs", order=eco_list, hue="eco", palette=color,
            legend=False, ax=ax[1], flierprops=dict(marker="o", markersize=4, markerfacecolor="black"))
ax[1].set_title("ln(Annual Rs)")
ax[1].set_xlabel("Ecosystem type")
ax[1].set_ylabel("ln(Annual Rs)")
fig.suptitle("Boxplots of annual soil respiration (line = median, dots = outliers)")
fig.tight_layout()
fig.savefig("output_figures/fig2_boxplots.png", dpi=300)
plt.close(fig)


# =========================================================
# 檢查常態跟變異數
# =========================================================
print()
print("=" * 60)
print("Shapiro-Wilk / Levene")
print("=" * 60)

for eco in eco_list:
    sub = sites[sites["eco"] == eco]
    for v in ["Rs", "lnRs"]:
        W, p = stats.shapiro(sub[v])
        print(f"Shapiro-Wilk  {eco:10s} {v:5s} n={len(sub)}  W={W:.3f}  p={p:.3g}")

lev, p_lev = stats.levene(forest["lnRs"], grass["lnRs"], center="median")
print(f"Levene (median) 兩組 ln(Rs): 統計量={lev:.2f}, p={p_lev:.3g}")

# Figure 3: Q-Q plot
fig, ax = plt.subplots(2, 2, figsize=(10, 9))
for i, eco in enumerate(eco_list):
    sub = sites[sites["eco"] == eco]
    for j, (v, name) in enumerate([("Rs", "Annual Rs"), ("lnRs", "ln(Annual Rs)")]):
        stats.probplot(sub[v], dist="norm", plot=ax[i, j])
        pts, line = ax[i, j].get_lines()
        pts.set_markerfacecolor(color[eco])
        pts.set_markeredgecolor(color[eco])
        pts.set_markersize(4)
        line.set_color("black")
        ax[i, j].set_title(f"{eco}: {name}")
        ax[i, j].set_xlabel("Theoretical quantiles")
        ax[i, j].set_ylabel("Sample quantiles")
fig.suptitle("Normal Q-Q plots")
fig.tight_layout()
fig.savefig("output_figures/fig4_qqplots.png", dpi=300)
plt.close(fig)

# =========================================================
# 問題一：重疊溫度範圍內，森林 vs 草地 
# =========================================================
print()
print("=" * 60)
print("研究問題 1")
print("=" * 60)

lo = max(forest["MAT"].min(), grass["MAT"].min())
hi = min(forest["MAT"].max(), grass["MAT"].max())
print(f"森林 MAT 範圍 {forest['MAT'].min():.2f} ~ {forest['MAT'].max():.2f}")
print(f"草地 MAT 範圍 {grass['MAT'].min():.2f} ~ {grass['MAT'].max():.2f}")
print(f"重疊區間 [{lo:.2f}, {hi:.2f}]")

f_in = forest[(forest["MAT"] >= lo) & (forest["MAT"] <= hi)]
g_in = grass[(grass["MAT"] >= lo) & (grass["MAT"] <= hi)]
n1, n2 = len(f_in), len(g_in)
print(f"重疊區間內樣區數: 森林 {n1} (全部 {len(forest)}), 草地 {n2}")

a = f_in["lnRs"].to_numpy()
b = g_in["lnRs"].to_numpy()

# Welch t test
t, p = stats.ttest_ind(a, b, equal_var=False)
v1, v2 = a.var(ddof=1), b.var(ddof=1)
se = np.sqrt(v1 / n1 + v2 / n2)
df_w = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
diff = a.mean() - b.mean()
tc = stats.t.ppf(1 - alpha / 2, df_w)
ci_lo, ci_hi = diff - tc * se, diff + tc * se

print(f"ln(Rs) 平均: 森林 {a.mean():.4f}, 草地 {b.mean():.4f}")
print(f"平均差 (森林-草地) = {diff:.4f}, 95% CI [{ci_lo:.4f}, {ci_hi:.4f}]")
print(f"Welch t = {t:.4f}, df = {df_w:.2f}, p = {p:.4g}")
print(f"還原: 幾何平均比值 = {np.exp(diff):.3f}, 95% CI [{np.exp(ci_lo):.3f}, {np.exp(ci_hi):.3f}]")
print(f"原始 Rs 中位數: 森林 {f_in['Rs'].median():.1f}, 草地 {g_in['Rs'].median():.1f}")


# =========================================================
# 問題二：MAT 跟 ln(Rs) 的相關，bootstrap  
# =========================================================
print()
print("=" * 60)
print("研究問題 2")
print("=" * 60)

x = sites["MAT"].to_numpy()
y = sites["lnRs"].to_numpy()
n = len(x)

r_obs = np.corrcoef(x, y)[0, 1]

# bootstrap：把 (MAT, ln Rs) 成對重抽 n 個，重算 r，重複 B 次
rng = np.random.default_rng(SEED)
r_boot = np.zeros(B)
for i in range(B):
    idx = rng.integers(0, n, n)
    r_boot[i] = np.corrcoef(x[idx], y[idx])[0, 1]

r_lo, r_hi = np.percentile(r_boot, [2.5, 97.5])
print(f"n = {n}")
print(f"Pearson r = {r_obs:.4f}, r^2 = {r_obs ** 2:.4f}")
print(f"Bootstrap SE = {r_boot.std(ddof=1):.4f}")
print(f"Bootstrap 95% CI = [{r_lo:.4f}, {r_hi:.4f}]")
if r_lo > 0 or r_hi < 0:
    print("區間不含 0 -> 拒絕 H0: rho = 0")
else:
    print("區間含 0 -> 無法拒絕 H0")

p_rq2 = 2 * min(np.mean(r_boot <= 0), np.mean(r_boot >= 0))
print(f"RQ2 two-tailed bootstrap p* = {p_rq2:.4f} (若為 0 則代表 p* < {2/B:.4f})")

rho_all, p_rho_all = stats.spearmanr(x, y)
print(f"RQ2 Spearman rho = {rho_all:.3f} (p = {p_rho_all:.3g})")

# 每高 1 度，Rs 多幾 %：ln(Rs) 對 MAT 做 OLS
fit = stats.linregress(x, y)
print(f"OLS 斜率 = {fit.slope:.4f}  -> 每高 1 度約增 {(np.exp(fit.slope) - 1) * 100:.1f}%")
for eco in eco_list:
    sub = sites[sites["eco"] == eco]
    f2 = stats.linregress(sub["MAT"], sub["lnRs"])
    print(f"   {eco}: 斜率 = {f2.slope:.4f} -> 每度約增 {(np.exp(f2.slope) - 1) * 100:.1f}%")

# =========================================================
# Overall 全球整體趨勢
# =========================================================
fig, ax = plt.subplots(1, 2, figsize=(12, 5.0))

# 左圖：全部樣區 MAT vs. 原始 Rs
ax[0].scatter(sites["MAT"], sites["Rs"], s=18, alpha=0.45, color="black", edgecolors="none",
              label=f"All sites (n = {len(sites)})")
ax[0].set_title("Overall: MAT vs. annual Rs")
ax[0].set_xlabel("Mean annual temperature, MAT (\u00b0C)")
ax[0].set_ylabel("Annual Rs (g C m$^{-2}$ yr$^{-1}$)")
ax[0].legend(loc="upper left", fontsize=9)

# 右圖：全部樣區 MAT vs. ln(Rs)
sns.regplot(data=sites, x="MAT", y="lnRs", ci=95, ax=ax[1],
            scatter_kws=dict(color="black", s=18, alpha=0.45, edgecolors="none"),
            line_kws=dict(color="#D32F2F", linewidth=2.2),
            label=f"OLS fit (n = {len(sites)})")
ax[1].set_ylim(4.5, 8.2)
ax[1].set_title("Overall: MAT vs. ln(annual Rs)")
ax[1].set_xlabel("Mean annual temperature, MAT (\u00b0C)")
ax[1].set_ylabel("ln(Annual Rs)")
ax[1].legend(loc="upper left", fontsize=9)

fig.suptitle("Global relationship between temperature and soil respiration (Overall)")
fig.tight_layout()
fig.savefig("output_figures/fig3_mat_vs_rs_overall.png", dpi=300)
plt.close(fig)


# =========================================================
# 森林 vs 草地分組比較
# =========================================================
fig, ax = plt.subplots(1, 2, figsize=(12, 5.0))

# 左圖：分生態系 MAT vs. 原始 Rs
for eco in eco_list:
    sub = sites[sites["eco"] == eco]
    ax[0].scatter(sub["MAT"], sub["Rs"], s=18, alpha=0.45, color=color[eco], edgecolors="none",
                  label=f"{eco} (n = {len(sub)})")
ax[0].set_title("By ecosystem: MAT vs. annual Rs")
ax[0].set_xlabel("Mean annual temperature, MAT (\u00b0C)")
ax[0].set_ylabel("Annual Rs (g C m$^{-2}$ yr$^{-1}$)")
ax[0].legend(loc="upper left", fontsize=9)

# 右圖：分生態系 MAT vs. ln(Rs)
for eco in eco_list:
    sub = sites[sites["eco"] == eco]
    sns.regplot(data=sub, x="MAT", y="lnRs", ci=95, color=color[eco], ax=ax[1],
                scatter_kws=dict(s=18, alpha=0.35, edgecolors="none"),
                line_kws=dict(linewidth=2.2),
                label=f"{eco} (n = {len(sub)})")
ax[1].set_ylim(4.5, 8.2)
ax[1].set_title("By ecosystem: MAT vs. ln(annual Rs)")
ax[1].set_xlabel("Mean annual temperature, MAT (\u00b0C)")
ax[1].set_ylabel("ln(Annual Rs)")
ax[1].legend(loc="upper left", fontsize=9)

fig.suptitle("Temperature sensitivity comparison between forest and grassland")
fig.tight_layout()
fig.savefig("output_figures/fig5_mat_vs_rs_ecosystem.png", dpi=300)
plt.close(fig)

# =========================================================
# 問題三：森林 vs 草地的 r 有沒有差
# =========================================================
print()
print("=" * 60)
print("研究問題 3")
print("=" * 60)

xf, yf = forest["MAT"].to_numpy(), forest["lnRs"].to_numpy()
xg, yg = grass["MAT"].to_numpy(), grass["lnRs"].to_numpy()
r1 = np.corrcoef(xf, yf)[0, 1]
r2 = np.corrcoef(xg, yg)[0, 1]
delta = r1 - r2
print(f"森林 n1 = {len(xf)}, r1 = {r1:.4f}")
print(f"草地 n2 = {len(xg)}, r2 = {r2:.4f}")
print(f"差值 delta r = r1 - r2 = {delta:.4f}")

# 先抽森林 B 次，再抽草地 B 次
rng = np.random.default_rng(SEED)
r1_boot = np.zeros(B)
r2_boot = np.zeros(B)
for i in range(B):
    idx = rng.integers(0, len(xf), len(xf))
    r1_boot[i] = np.corrcoef(xf[idx], yf[idx])[0, 1]
for i in range(B):
    idx = rng.integers(0, len(xg), len(xg))
    r2_boot[i] = np.corrcoef(xg[idx], yg[idx])[0, 1]
d_boot = r1_boot - r2_boot

c1 = np.percentile(r1_boot, [2.5, 97.5])
c2 = np.percentile(r2_boot, [2.5, 97.5])
cd = np.percentile(d_boot, [2.5, 97.5])
print(f"森林 r1:  Bootstrap SE = {r1_boot.std(ddof=1):.3f}, 95% CI [{c1[0]:.3f}, {c1[1]:.3f}]")
print(f"草地 r2:  Bootstrap SE = {r2_boot.std(ddof=1):.3f}, 95% CI [{c2[0]:.3f}, {c2[1]:.3f}]")
print(f"delta r:  Bootstrap SE = {d_boot.std(ddof=1):.3f}, 95% CI [{cd[0]:.3f}, {cd[1]:.3f}]")

# 雙尾 bootstrap p 值： p* = 2 * min( P(d* <= 0), P(d* >= 0) )
p_star = 2 * min(np.mean(d_boot <= 0), np.mean(d_boot >= 0))
p_star = min(p_star, 1)
print(f"P(d* <= 0) = {np.mean(d_boot <= 0):.4f}, P(d* >= 0) = {np.mean(d_boot >= 0):.4f}")
print(f"two-tailed bootstrap p* = {p_star:.3f}")
if cd[0] > 0 or cd[1] < 0:
    print("區間不含 0 -> 拒絕 H0: rho_森林 = rho_草地")
else:
    print("區間含 0 -> 無法拒絕 H0")

rho1, p_rho1 = stats.spearmanr(xf, yf)
rho2, p_rho2 = stats.spearmanr(xg, yg)
print(f"RQ3 Spearman: 森林 rho_1 = {rho1:.3f} (p = {p_rho1:.3g}), 草地 rho_2 = {rho2:.3f} (p = {p_rho2:.3g})")

# =========================================================
# 一些其他統計數字
# =========================================================
print()
print("=" * 60)
print("其他統計數字")
print("=" * 60)

# 缺值比例：篩選到第 4 步之後，各生態系有多少紀錄沒有 Rs_annual
miss = df_step4.groupby("Ecosystem_type")["Rs_annual"].apply(lambda s: s.isna().mean())
print("第 4 步之後缺 Rs_annual 的比例:")
print((miss * 100).round(1).to_string())

# 北半球的比例
lat = sites["lat"].dropna()
print(f"有座標的樣區 {len(lat)} 個, 北半球佔 {(lat > 0).mean() * 100:.1f}%")

# 重疊溫度範圍內，兩種生態系的年降水量
ov = sites[(sites["MAT"] >= lo) & (sites["MAT"] <= hi)]
print("重疊溫度範圍內 MAP 中位數 (mm):")
print(ov.groupby("eco")["MAP"].median().round(0).to_string())
tmp = ov.dropna(subset=["MAP"])
print(f"MAP 跟 ln(Rs) 的相關 r = {np.corrcoef(tmp['MAP'], tmp['lnRs'])[0, 1]:.2f} (n = {len(tmp)})")

print()
print("END")
