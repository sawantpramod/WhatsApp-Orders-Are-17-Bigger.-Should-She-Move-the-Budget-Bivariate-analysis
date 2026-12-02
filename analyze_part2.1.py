# analyze_part2.1.py
# =============================================================
# Part 2: Priya meets a second variable (bivariate analysis).
#
# Input   : order_data_part2.csv   (create it with generate_data_v2.py)
# Optional: hidden_segment_key.csv (only used in the final REVEAL section)
# Outputs : fig_p2_*.png, summary_part2.json, console report
#
# Requirements: numpy, pandas, scipy, statsmodels, matplotlib, seaborn
# =============================================================
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import proportions_ztest

# Scope suppression to the two noisy categories we actually know about.
# Anything else (convergence, singularity) should stay visible.
warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")
warnings.filterwarnings("ignore", category=UserWarning, module="scipy.stats")

sns.set_theme(style="whitegrid")
rng = np.random.default_rng(42)
OUTLIER_THRESHOLD = 3277.51   # Part 1's robust-z threshold


def rs(x, d=2):
    return f"-₹{abs(x):,.{d}f}" if x < 0 else f"₹{x:,.{d}f}"


def header(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def check(condition, message):
    """Explicit validation: survives python -O, unlike assert."""
    if not condition:
        raise ValueError(message)


def welch_ci(a, b, level=0.95):
    """Welch confidence interval for mean(a) - mean(b)."""
    n1, n2 = len(a), len(b)
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    diff = a.mean() - b.mean()
    se = np.sqrt(v1 / n1 + v2 / n2)
    dof = se ** 4 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    t = stats.t.ppf(0.5 + level / 2, dof)
    return diff, diff - t * se, diff + t * se


def get_term(fit, substring):
    """Return the single coefficient name matching a substring."""
    matches = [k for k in fit.params.index if substring in k]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one term containing {substring!r}; "
            f"found {matches}"
        )
    return matches[0]


def compare_groups(df, y, g, order=None, show=True):
    """Compare a numeric column across the groups of a categorical column."""
    order = order or sorted(df[g].unique())
    groups = [df.loc[df[g] == k, y].to_numpy() for k in order]
    n = sum(len(x) for x in groups)
    out = {"n": {k: len(x) for k, x in zip(order, groups)}}
    lev = stats.levene(*groups)
    out["levene_p"] = lev.pvalue
    if len(groups) == 2:
        a, b = groups
        w = stats.ttest_ind(a, b, equal_var=False)
        diff, lo, hi = welch_ci(a, b)
        sp = np.sqrt(
            ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
            / (n - 2)
        )
        u = stats.mannwhitneyu(a, b, alternative="two-sided")
        out.update(
            welch_t=w.statistic, welch_p=w.pvalue,
            mean_diff=diff, mean_diff_ci=(lo, hi), cohens_d=diff / sp,
            mwu_p=u.pvalue, cles=u.statistic / (len(a) * len(b)),
        )
        bs = [
            np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b)))
            for _ in range(10_000)
        ]
        out["median_diff"] = np.median(a) - np.median(b)
        out["median_diff_ci"] = tuple(np.percentile(bs, [2.5, 97.5]))
    else:
        f = stats.f_oneway(*groups)
        grand = np.concatenate(groups).mean()
        ssb = sum(len(x) * (x.mean() - grand) ** 2 for x in groups)
        sst = sum(((x - grand) ** 2).sum() for x in groups)
        kw = stats.kruskal(*groups)
        out.update(
            anova_F=f.statistic, anova_p=f.pvalue, eta_sq=ssb / sst,
            kw_H=kw.statistic, kw_p=kw.pvalue,
            epsilon_sq=kw.statistic / (n - 1),
        )
    if show:
        for k, x in zip(order, groups):
            print(
                f"  {k:<12} n={len(x):>4}  mean={rs(x.mean()):>11}  "
                f"median={rs(np.median(x)):>11}  sd={rs(x.std(ddof=1)):>11}"
            )
        print(f"  Levene (equal spread) p = {out['levene_p']:.2e}")
    return out


# =============================================================
def main():
    summary = {}

    header("STEP 1: DATA HEALTH CHECK (now with categorical columns)")
    raw = pd.read_csv("order_data_part2.csv")
    print(f"Rows: {len(raw)}")
    print("Missing values per column:", raw.isna().sum().to_dict())
    print(f"Duplicate rows: {raw.duplicated().sum()}")
    print(f"Negative amounts: {(raw['Order_Amount'] < 0).sum()}")

    df = raw.drop_duplicates()
    df = df[df["Order_Amount"].isna() | (df["Order_Amount"] >= 0)]
    n_missing = int(df["Order_Amount"].isna().sum())
    df = df.dropna(subset=["Order_Amount"]).reset_index(drop=True)
    print(
        f"After cleaning: {len(df)} rows "
        f"(dropped {n_missing} orders with missing amount)"
    )

    # pandas 3.x reads CSV text as StringDtype; patsy crashes on it.
    # Cast the two categorical columns to object for statsmodels.
    for _col in ("Customer_Type", "Channel"):
        if _col in df.columns:
            df[_col] = df[_col].astype(object)

    check(
        df["Items_Per_Order"].between(1, 100).all(),
        "Items_Per_Order out of expected range [1, 100]",
    )
    check(
        set(df["Customer_Type"]) == {"New", "Returning"},
        "Unexpected levels in Customer_Type",
    )
    check(
        set(df["Channel"]) == {"WhatsApp", "Website", "Instagram", "Marketplace"},
        "Unexpected levels in Channel",
    )

    print("\nCustomer_Type counts:", df["Customer_Type"].value_counts().to_dict())
    print("Channel counts      :", df["Channel"].value_counts().to_dict())
    ct_health = pd.crosstab(df["Customer_Type"], df["Channel"])
    print("\nCustomer_Type x Channel counts:")
    print(ct_health.to_string())
    print(
        f"Smallest cell: {ct_health.to_numpy().min()} orders "
        f"({ct_health.stack().idxmin()})"
    )
    summary.update(
        rows_raw=len(raw), rows_clean=len(df),
        dropped_missing_amount=n_missing,
        smallest_cell=int(ct_health.to_numpy().min()),
    )

    y = df["Order_Amount"]
    x = df["Items_Per_Order"]

    header("STEP 2: TWO NUMBERS TOGETHER (correlation)")
    pr = stats.pearsonr(x, y)
    pr_ci = pr.confidence_interval()
    sr = stats.spearmanr(x, y)
    sp_boot = []
    for _ in range(10_000):
        idx = rng.integers(0, len(df), len(df))
        sp_boot.append(stats.spearmanr(x.iloc[idx], y.iloc[idx])[0])
    sp_ci = np.percentile(sp_boot, [2.5, 97.5])
    r_log = stats.pearsonr(np.log(x), np.log(y))[0]
    print(
        f"Pearson r      : {pr[0]:.3f}   95% CI "
        f"[{pr_ci.low:.3f}, {pr_ci.high:.3f}]"
    )
    print(
        f"Spearman rho   : {sr[0]:.3f}   95% CI (bootstrap) "
        f"[{sp_ci[0]:.3f}, {sp_ci[1]:.3f}]"
    )
    print(f"Pearson on logs: {r_log:.3f}")
    print(
        f"Items per order: mean {x.mean():.2f}, median {x.median():.0f}, "
        f"max {x.max()}"
    )
    by_items = df.assign(
        bucket=pd.cut(x, [0, 1, 2, 3, 100], labels=["1", "2", "3", "4+"])
    )
    tab = by_items.groupby("bucket", observed=True)["Order_Amount"].agg(
        ["count", "median", "mean"]
    )
    big = x >= 4
    print(
        f"\nOrders with 4+ items: {big.mean() * 100:.1f}% of orders, "
        f"{y[big].sum() / y.sum() * 100:.1f}% of revenue"
    )
    summary.update(
        big_basket_order_pct=round(big.mean() * 100, 1),
        big_basket_revenue_pct=round(y[big].sum() / y.sum() * 100, 1),
    )
    print("\nOrder amount by number of items:")
    print(tab.round(0).to_string())
    summary.update(
        pearson_r=round(pr[0], 3), spearman_rho=round(sr[0], 3),
        pearson_log=round(r_log, 3),
    )

    header("STEP 3: REGRESSION (amount explained by items)")
    m1 = smf.ols("Order_Amount ~ Items_Per_Order", df).fit()
    b1 = m1.params["Items_Per_Order"]
    ci1 = m1.conf_int().loc["Items_Per_Order"]
    bp1 = het_breuschpagan(m1.resid, m1.model.exog)[1]
    sh1 = stats.shapiro(m1.resid).pvalue
    lo_sd = m1.resid[x <= 2].std()
    hi_sd = m1.resid[x >= 5].std()
    print("--- Linear model: Order_Amount ~ Items_Per_Order ---")
    print(
        f"Slope        : {rs(b1)} per extra item   95% CI "
        f"[{rs(ci1[0])}, {rs(ci1[1])}]"
    )
    print(f"Intercept    : {rs(m1.params['Intercept'])}")
    print(f"R-squared    : {m1.rsquared:.3f}")
    print(
        f"Residual SD  : {rs(lo_sd,0)} for orders with 1-2 items vs "
        f"{rs(hi_sd,0)} for 5+ items"
    )
    print(f"Breusch-Pagan p (unequal spread) : {bp1:.2e}")
    print(f"Shapiro-Wilk p on residuals      : {sh1:.2e}")

    m2 = smf.ols("np.log(Order_Amount) ~ np.log(Items_Per_Order)", df).fit()
    b2 = m2.params["np.log(Items_Per_Order)"]
    ci2 = m2.conf_int().loc["np.log(Items_Per_Order)"]
    bp2 = het_breuschpagan(m2.resid, m2.model.exog)[1]
    sh2 = stats.shapiro(m2.resid).pvalue
    print("\n--- Log-log model: log(Amount) ~ log(Items) ---")
    print(f"Elasticity   : {b2:.3f}   95% CI [{ci2[0]:.3f}, {ci2[1]:.3f}]")
    print(
        f"R-squared    : {m2.rsquared:.3f}  "
        f"(on the log scale, not comparable with the linear R-squared)"
    )
    print(
        f"10% more items goes with about {(1.10 ** b2 - 1) * 100:.1f}% "
        f"higher order amount"
    )
    print(f"Breusch-Pagan p : {bp2:.3f}")
    print(f"Shapiro-Wilk p  : {sh2:.3f}")
    print(
        "\nPredicted conditional median order amount from the log-log model"
    )
    print(
        "(equals the conditional median only under log-normal residuals;"
    )
    print(
        " Shapiro-Wilk on log residuals gives p = "
        f"{sh2:.3f}, so the assumption is not rejected here)"
    )
    pred = {}
    for k in (1, 2, 3, 4):
        pred[k] = float(np.exp(m2.params["Intercept"] + b2 * np.log(k)))
        print(f"  {k} item(s): {rs(pred[k], 0)}")
    summary.update(
        slope_linear=round(b1, 2), r2_linear=round(m1.rsquared, 3),
        bp_linear_p=float(bp1), elasticity=round(b2, 3),
        elasticity_ci=[round(ci2[0], 3), round(ci2[1], 3)],
        r2_loglog=round(m2.rsquared, 3),
        bp_loglog_p=round(float(bp2), 3),
    )

    header("STEP 4: TWO GROUPS (New vs Returning customers)")
    r4 = compare_groups(
        df, "Order_Amount", "Customer_Type", order=["Returning", "New"]
    )
    print(
        f"\nMean difference     : {rs(r4['mean_diff'])}   95% CI "
        f"[{rs(r4['mean_diff_ci'][0])}, {rs(r4['mean_diff_ci'][1])}]"
    )
    print(
        f"Welch t-test        : t = {r4['welch_t']:.3f}, "
        f"p = {r4['welch_p']:.2e}"
    )
    print(
        f"Cohen's d           : {r4['cohens_d']:.3f}  "
        f"(pooled-SD convention; treat as heuristic)"
    )
    print(
        f"Median difference   : {rs(r4['median_diff'])}   bootstrap 95% CI "
        f"[{rs(r4['median_diff_ci'][0])}, {rs(r4['median_diff_ci'][1])}]"
    )
    print(f"Mann-Whitney U      : p = {r4['mwu_p']:.4f}")
    print(
        f"Prob. a random Returning order > a random New order: "
        f"{r4['cles']:.3f}  (0.5 = coin flip)"
    )
    ly = np.log(df["Order_Amount"])
    lr = ly[df["Customer_Type"] == "Returning"]
    ln_ = ly[df["Customer_Type"] == "New"]
    d_l, lo_l, hi_l = welch_ci(lr, ln_)
    print(
        f"Welch on log scale  : typical Returning order is "
        f"{(np.exp(d_l) - 1) * 100:.1f}% higher "
        f"(95% CI {(np.exp(lo_l) - 1) * 100:.1f}% to "
        f"{(np.exp(hi_l) - 1) * 100:.1f}%), "
        f"p = {stats.ttest_ind(lr, ln_, equal_var=False).pvalue:.4f}"
    )
    print("  (log-scale difference = ratio of geometric means, not medians)")

    top = df["Order_Amount"] > OUTLIER_THRESHOLD
    r_top = top[df["Customer_Type"] == "Returning"]
    n_top = top[df["Customer_Type"] == "New"]
    z, p_top = proportions_ztest(
        [r_top.sum(), n_top.sum()], [r_top.size, n_top.size]
    )
    print(
        f"\nShare of orders above Part 1's outlier threshold "
        f"(Rs {OUTLIER_THRESHOLD:,.2f}):"
    )
    print(
        f"  Returning {r_top.mean()*100:.1f}%   "
        f"New {n_top.mean()*100:.1f}%   "
        f"two-proportion z-test p = {p_top:.2e}"
    )
    summary.update(
        t4_mean_diff=round(r4["mean_diff"], 2),
        t4_welch_p=float(r4["welch_p"]),
        t4_d=round(r4["cohens_d"], 3),
        t4_mwu_p=round(float(r4["mwu_p"]), 4),
        t4_median_diff=round(r4["median_diff"], 2),
        t4_median_diff_ci=[round(v, 2) for v in r4["median_diff_ci"]],
        t4_cles=round(r4["cles"], 3),
        t4_log_pct=round((np.exp(d_l) - 1) * 100, 1),
        t4_above_threshold_p=float(p_top),
    )

    header("STEP 5: TWO CATEGORIES (Channel x Customer type, chi-square)")
    ct = pd.crosstab(df["Customer_Type"], df["Channel"])
    chi2, p5, dof5, expected = stats.chi2_contingency(ct, correction=False)
    v5 = np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1)))
    print("Observed counts:")
    print(ct.to_string())
    print("\nRow percentages (share of each customer type that uses each channel):")
    print((ct.div(ct.sum(axis=1), axis=0) * 100).round(1).to_string())
    print(
        f"\nSmallest EXPECTED count: {expected.min():.1f}  "
        f"(rule of thumb: at least 5)"
    )
    print(f"Chi-square = {chi2:.2f}, df = {dof5}, p = {p5:.2e}")
    print(f"Cramer's V = {v5:.3f}")
    resid = (ct.to_numpy() - expected) / np.sqrt(expected)
    print("\nPearson residuals (|value| above 2 = cell differs from independence):")
    print(
        pd.DataFrame(resid, index=ct.index, columns=ct.columns)
        .round(1)
        .to_string()
    )
    summary.update(
        chi2=round(chi2, 2), chi2_p=float(p5),
        cramers_v=round(v5, 3),
        min_expected=round(float(expected.min()), 1),
    )

    header("STEP 6: FOUR GROUPS (Channel vs order amount)")
    chan_order = ["WhatsApp", "Website", "Instagram", "Marketplace"]
    r6 = compare_groups(df, "Order_Amount", "Channel", order=chan_order)
    print(
        f"\nANOVA (raw amounts) : F = {r6['anova_F']:.3f}, "
        f"p = {r6['anova_p']:.4f}, eta-squared = {r6['eta_sq']:.4f}"
    )
    print(
        f"Kruskal-Wallis      : H = {r6['kw_H']:.3f}, "
        f"p = {r6['kw_p']:.4f}, epsilon-squared = {r6['epsilon_sq']:.4f}"
    )
    print(
        f"\nReminder: eta-squared = {r6['eta_sq']:.4f}. "
        f"Channel explains {r6['eta_sq']*100:.1f}% of the variation "
        f"in order amount. Statistically significant is not the same "
        f"as practically large."
    )
    print("\nPost-hoc, part 1: Tukey HSD on log(amount)")
    print(
        "  (the ANOVA above runs on raw amounts, where Levene's test passed; "
        "log post-hoc is a robustness choice for the skewed tail)"
    )
    tuk = pairwise_tukeyhsd(np.log(df["Order_Amount"]), df["Channel"])
    print(tuk.summary())
    print("\nPost-hoc, part 2: pairwise Mann-Whitney with Holm correction")
    pairs, raw_p = [], []
    for i in range(len(chan_order)):
        for j in range(i + 1, len(chan_order)):
            a = df.loc[df["Channel"] == chan_order[i], "Order_Amount"]
            b = df.loc[df["Channel"] == chan_order[j], "Order_Amount"]
            pairs.append(f"{chan_order[i]} vs {chan_order[j]}")
            raw_p.append(stats.mannwhitneyu(a, b).pvalue)
    holm = multipletests(raw_p, method="holm")[1]
    for pair, p_raw, p_adj in zip(pairs, raw_p, holm):
        print(
            f"  {pair:<26} raw p = {p_raw:.4f}   "
            f"Holm-adjusted p = {p_adj:.4f}"
        )
    print(
        f"\nWith 6 comparisons at 0.05, chance of at least one false alarm "
        f"if nothing is going on: {(1 - 0.95 ** 6) * 100:.1f}%"
    )
    summary.update(
        anova_p=round(r6["anova_p"], 4),
        eta_sq=round(r6["eta_sq"], 4),
        kw_p=round(r6["kw_p"], 4),
        epsilon_sq=round(r6["epsilon_sq"], 4),
        holm_min_adj_p=round(float(holm.min()), 4),
        tukey_any_reject=bool(tuk.reject.any()),
    )

    header("STEP 7: CONFOUNDING (is WhatsApp really better?)")
    mw = df.loc[df.Channel == "WhatsApp", "Order_Amount"].mean()
    mi = df.loc[df.Channel == "Instagram", "Order_Amount"].mean()
    print(
        f"Dashboard view (mean order value): WhatsApp {rs(mw)} vs "
        f"Instagram {rs(mi)}  ({(mw / mi - 1) * 100:+.1f}%)"
    )
    print(
        f"Median order value               : "
        f"WhatsApp {rs(df.loc[df.Channel=='WhatsApp','Order_Amount'].median())} "
        f"vs Instagram "
        f"{rs(df.loc[df.Channel=='Instagram','Order_Amount'].median())}\n"
    )
    summary.update(
        whatsapp_mean=round(mw, 2), instagram_mean=round(mi, 2),
        whatsapp_vs_instagram_mean_pct=round((mw / mi - 1) * 100, 1),
    )
    print("Median order amount by Customer type x Channel (n in brackets):")
    cell = df.groupby(["Customer_Type", "Channel"])["Order_Amount"].agg(
        ["median", "count"]
    )
    for t in ("Returning", "New"):
        row = []
        for c in chan_order:
            med, cnt = cell.loc[(t, c)]
            flag = "*" if cnt < 30 else ""
            row.append(f"{c}: {rs(med,0)} (n={int(cnt)}){flag}")
        print(f"  {t:<10}", " | ".join(row))
    print("  * fewer than 30 orders: too thin to interpret")

    mA = smf.ols(
        "np.log(Order_Amount) ~ C(Channel, Treatment('Instagram'))", df
    ).fit()
    mB = smf.ols(
        "np.log(Order_Amount) ~ C(Channel, Treatment('Instagram')) "
        "+ C(Customer_Type)", df
    ).fit()
    ref = get_term(mA, "T.WhatsApp")
    mkt = get_term(mA, "T.Marketplace")
    for k in (ref, mkt):
        check(k in mB.params.index, f"{k} missing from adjusted model")
    cA, cB = mA.params[ref], mB.params[ref]
    ciA, ciB = mA.conf_int().loc[ref], mB.conf_int().loc[ref]
    print(
        "\nWhatsApp vs Instagram, difference in typical order amount "
        "(regression on log scale):"
    )
    print(
        f"  Channel only              : {(np.exp(cA)-1)*100:+.1f}%  "
        f"(95% CI {(np.exp(ciA[0])-1)*100:+.1f}% to "
        f"{(np.exp(ciA[1])-1)*100:+.1f}%), p = {mA.pvalues[ref]:.3f}"
    )
    print(
        f"  Channel + Customer type   : {(np.exp(cB)-1)*100:+.1f}%  "
        f"(95% CI {(np.exp(ciB[0])-1)*100:+.1f}% to "
        f"{(np.exp(ciB[1])-1)*100:+.1f}%), p = {mB.pvalues[ref]:.3f}"
    )
    print(
        f"  Returning-customer share: WhatsApp "
        f"{(df.loc[df.Channel=='WhatsApp','Customer_Type']=='Returning').mean()*100:.0f}%"
        f"  vs  Instagram "
        f"{(df.loc[df.Channel=='Instagram','Customer_Type']=='Returning').mean()*100:.0f}%"
    )
    print("\nSame comparison inside each customer type (Mann-Whitney):")
    for t in ("Returning", "New"):
        a = df.loc[
            (df.Customer_Type == t) & (df.Channel == "WhatsApp"), "Order_Amount"
        ]
        b = df.loc[
            (df.Customer_Type == t) & (df.Channel == "Instagram"), "Order_Amount"
        ]
        print(
            f"  {t:<10} WhatsApp median {rs(np.median(a),0)} (n={len(a)}) "
            f"vs Instagram median {rs(np.median(b),0)} (n={len(b)}), "
            f"p = {stats.mannwhitneyu(a, b).pvalue:.3f}"
        )

    cM_raw = mA.params[mkt]
    cM_adj = mB.params[mkt]
    ciM_raw = mA.conf_int().loc[mkt]
    ciM_adj = mB.conf_int().loc[mkt]
    print("\nMarketplace vs Instagram (log scale):")
    print(
        f"  Channel only              : {(np.exp(cM_raw)-1)*100:+.1f}%  "
        f"(95% CI {(np.exp(ciM_raw[0])-1)*100:+.1f}% to "
        f"{(np.exp(ciM_raw[1])-1)*100:+.1f}%), p = {mA.pvalues[mkt]:.3f}"
    )
    print(
        f"  Channel + Customer type   : {(np.exp(cM_adj)-1)*100:+.1f}%  "
        f"(95% CI {(np.exp(ciM_adj[0])-1)*100:+.1f}% to "
        f"{(np.exp(ciM_adj[1])-1)*100:+.1f}%), p = {mB.pvalues[mkt]:.3f}"
    )
    summary.update(
        whatsapp_pct_channel_only=round((np.exp(cA) - 1) * 100, 1),
        whatsapp_pct_adjusted=round((np.exp(cB) - 1) * 100, 1),
        whatsapp_p_channel_only=round(float(mA.pvalues[ref]), 3),
        whatsapp_p_adjusted=round(float(mB.pvalues[ref]), 3),
        marketplace_pct_channel_only=round((np.exp(cM_raw) - 1) * 100, 1),
        marketplace_pct_adjusted=round((np.exp(cM_adj) - 1) * 100, 1),
        marketplace_p_channel_only=round(float(mA.pvalues[mkt]), 3),
        marketplace_p_adjusted=round(float(mB.pvalues[mkt]), 3),
    )

    header("STEP 8: FROM ASSOCIATION TO AN EXPERIMENT (sample size)")
    sd_log = float(np.log(y).std(ddof=1))
    sd_raw, mean_raw = float(y.std(ddof=1)), float(y.mean())
    power = TTestIndPower()
    orders_per_month = 600
    print(
        f"SD of log(amount): {sd_log:.3f}   SD of amount: {rs(sd_raw)}   "
        f"mean: {rs(mean_raw)}"
    )
    print("\nOrders needed PER ARM (two-sided alpha 0.05, power 80%):")
    print(
        f"{'Uplift':>7} | {'Test on typical order (log scale)':>34} | "
        f"{'Test on mean order value':>26}"
    )
    plan = {}
    for up in (0.05, 0.10, 0.15):
        n_log = power.solve_power(
            effect_size=np.log(1 + up) / sd_log, alpha=0.05, power=0.8
        )
        n_raw = power.solve_power(
            effect_size=up * mean_raw / sd_raw, alpha=0.05, power=0.8
        )
        plan[up] = (int(np.ceil(n_log)), int(np.ceil(n_raw)))
        print(
            f"{up*100:>6.0f}% | {plan[up][0]:>18,} orders "
            f"({2*plan[up][0]/orders_per_month:.1f} months) | "
            f"{plan[up][1]:>12,} orders "
            f"({2*plan[up][1]/orders_per_month:.1f} months)"
        )

    def sim_power(n, uplift, on_log, sims=2_000):
        hits = 0
        for _ in range(sims):
            a = rng.choice(y.to_numpy(), n)
            b = rng.choice(y.to_numpy(), n) * (1 + uplift)
            if on_log:
                a, b = np.log(a), np.log(b)
            hits += stats.ttest_ind(a, b, equal_var=False).pvalue < 0.05
        return hits / sims

    sp_log = sim_power(plan[0.10][0], 0.10, True)
    sp_raw = sim_power(plan[0.10][1], 0.10, False)
    print(
        "\nSimulation check for a 10% uplift "
        "(2,000 simulated experiments each):"
    )
    print(
        f"  log-scale test, {plan[0.10][0]:,} per arm : "
        f"detected {sp_log*100:.1f}% of the time (target 80%)"
    )
    print(
        f"  mean-based test, {plan[0.10][1]:,} per arm: "
        f"detected {sp_raw*100:.1f}% of the time (target 80%)"
    )
    summary.update(
        sd_log=round(sd_log, 3),
        n_per_arm_10pct_log=plan[0.10][0],
        n_per_arm_10pct_mean=plan[0.10][1],
        months_10pct_log=round(2 * plan[0.10][0] / orders_per_month, 1),
        months_10pct_mean=round(2 * plan[0.10][1] / orders_per_month, 1),
        sim_power_log=round(sp_log, 3),
        sim_power_mean=round(sp_raw, 3),
    )

    header("REVEAL (author's answer key, not available to Priya)")
    if os.path.exists("hidden_segment_key.csv"):
        key = pd.read_csv("hidden_segment_key.csv")
        d = df.merge(key, on="Order_ID", how="left")
        print("Premium share of orders:")
        print(
            f"  Returning "
            f"{(d.loc[d.Customer_Type=='Returning','Segment']=='Premium').mean()*100:.1f}%"
            f"   New "
            f"{(d.loc[d.Customer_Type=='New','Segment']=='Premium').mean()*100:.1f}%"
        )
        print("\nPremium share by channel:")
        print(
            (d.assign(p=d.Segment == "Premium")
              .groupby("Channel")["p"].mean() * 100)
            .round(1).to_string()
        )
        typ = d[d.Segment == "Typical"]
        rt = typ.loc[typ.Customer_Type == "Returning", "Order_Amount"]
        nt = typ.loc[typ.Customer_Type == "New", "Order_Amount"]
        print("\nInside the TYPICAL segment only:")
        print(
            f"  Returning median {rs(rt.median(),0)} (n={len(rt)}) "
            f"vs New median {rs(nt.median(),0)} (n={len(nt)}), "
            f"Mann-Whitney p = {stats.mannwhitneyu(rt, nt).pvalue:.3f}"
        )
        prem = d[d.Segment == "Premium"]
        rp = prem.loc[prem.Customer_Type == "Returning", "Order_Amount"]
        npm = prem.loc[prem.Customer_Type == "New", "Order_Amount"]
        print("Inside the PREMIUM segment only:")
        print(
            f"  Returning median {rs(rp.median(),0)} (n={len(rp)}) "
            f"vs New median {rs(npm.median(),0)} (n={len(npm)}), "
            f"Mann-Whitney p = {stats.mannwhitneyu(rp, npm).pvalue:.3f}"
        )
        summary.update(
            reveal_prem_share_returning=round(
                (d.loc[d.Customer_Type == 'Returning', 'Segment'] == 'Premium'
                 ).mean() * 100, 1),
            reveal_prem_share_new=round(
                (d.loc[d.Customer_Type == 'New', 'Segment'] == 'Premium'
                 ).mean() * 100, 1),
            reveal_typical_p=round(
                float(stats.mannwhitneyu(rt, nt).pvalue), 3),
        )
    else:
        print("hidden_segment_key.csv not found: reveal skipped.")

    header("FIGURES")
    BLUE, ORANGE, GREEN, RED, PURPLE = (
        "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#937860"
    )

    # Fig 1: scatter, raw and log-log
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    jit = x + rng.uniform(-0.15, 0.15, len(x))
    ax[0].scatter(jit, y, s=14, alpha=0.4, color=BLUE)
    xs = np.linspace(1, x.max(), 100)
    ax[0].plot(
        xs, m1.params["Intercept"] + b1 * xs, color=RED, lw=2,
        label=f"Linear fit (R² = {m1.rsquared:.2f})",
    )
    ax[0].set(xlabel="Items per order", ylabel="Order amount (₹)",
              title="Raw scale: the cloud fans out")
    ax[0].legend()
    ax[1].scatter(jit, y, s=14, alpha=0.4, color=BLUE)
    ax[1].plot(
        xs, np.exp(m2.params["Intercept"] + b2 * np.log(xs)),
        color=RED, lw=2,
        label=f"Log-log fit (elasticity {b2:.2f})",
    )
    ax[1].set(xscale="log", yscale="log",
              xlabel="Items per order (log scale)",
              ylabel="Order amount (₹, log scale)",
              title="Log-log scale: closer to a straight band")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig("fig_p2_scatter.png", dpi=150)
    plt.close()

    # Fig 2: residuals
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].scatter(m1.fittedvalues, m1.resid, s=12, alpha=0.4, color=BLUE)
    ax[0].axhline(0, color=RED, lw=1.5)
    ax[0].set(xlabel="Fitted amount (₹)", ylabel="Residual (₹)",
              title="Linear model: residuals fan out")
    ax[1].scatter(m2.fittedvalues, m2.resid, s=12, alpha=0.4, color=GREEN)
    ax[1].axhline(0, color=RED, lw=1.5)
    ax[1].set(xlabel="Fitted log(amount)", ylabel="Residual (log scale)",
              title="Log-log model: spread is steadier")
    plt.tight_layout()
    plt.savefig("fig_p2_residuals.png", dpi=150)
    plt.close()

    # Fig 3: new vs returning
    # hue set to x so seaborn does not emit a FutureWarning about palette.
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=df, x="Customer_Type", y="Order_Amount",
        hue="Customer_Type", legend=False,
        order=["New", "Returning"], palette=[BLUE, ORANGE],
        ax=ax, showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white",
                       markeredgecolor="black"),
    )
    ax.set(
        yscale="log", xlabel="", ylabel="Order amount (₹, log scale)",
        title="New vs Returning: medians close, upper tail differs\n"
              "(white diamond = mean)",
    )
    plt.tight_layout()
    plt.savefig("fig_p2_customer_type.png", dpi=150)
    plt.close()

    # Fig 4: channel mix by customer type
    mix = (ct.div(ct.sum(axis=1), axis=0) * 100)[chan_order]
    ax = mix.plot(kind="bar", stacked=True, figsize=(8, 5),
                  color=[GREEN, BLUE, ORANGE, PURPLE])
    ax.set(xlabel="", ylabel="Share of customer type's orders (%)",
           title="Where each customer type buys")
    plt.xticks(rotation=0)
    plt.legend(title="Channel", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig("fig_p2_channel_mix.png", dpi=150)
    plt.close()

    # Fig 5: amount by channel
    # Same fix: hue set to x with legend=False.
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        data=df, x="Channel", y="Order_Amount",
        hue="Channel", legend=False,
        order=chan_order, palette="Set2", ax=ax, showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white",
                       markeredgecolor="black"),
    )
    ax.set(yscale="log", xlabel="", ylabel="Order amount (₹, log scale)",
           title="Order amount by channel (white diamond = mean)")
    plt.tight_layout()
    plt.savefig("fig_p2_channel_box.png", dpi=150)
    plt.close()

    # Fig 6: confounding view
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    all_mean = (
        df.groupby("Channel")["Order_Amount"].mean().reindex(chan_order)
    )
    all_med = (
        df.groupby("Channel")["Order_Amount"].median().reindex(chan_order)
    )
    ax[0].bar(chan_order, all_mean.values, color=BLUE,
              label="Mean (the dashboard number)")
    ax[0].scatter(chan_order, all_med.values, color="black", marker="D",
                  zorder=3, label="Median")
    ax[0].set(title="All customers: mean vs median order by channel",
              ylabel="Order amount (₹)")
    ax[0].legend()
    w = 0.38
    for k, (t, col) in enumerate([("Returning", ORANGE), ("New", BLUE)]):
        vals = [cell.loc[(t, c), "median"] for c in chan_order]
        cnts = [int(cell.loc[(t, c), "count"]) for c in chan_order]
        pos = np.arange(4) + (k - 0.5) * w
        ax[1].bar(pos, vals, w, label=t, color=col)
        for pxx, v, cnt in zip(pos, vals, cnts):
            ax[1].text(pxx, v + 15, f"n={cnt}", ha="center", fontsize=8)
    ax[1].set_xticks(np.arange(4))
    ax[1].set_xticklabels(chan_order)
    ax[1].set(title="Median order inside each customer type")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig("fig_p2_confounding.png", dpi=150)
    plt.close()

    # Fig 7: power curves
    fig, ax = plt.subplots(figsize=(8, 5))
    ups = np.linspace(0.03, 0.25, 40)
    ax.plot(
        ups * 100,
        [power.solve_power(effect_size=np.log(1 + u) / sd_log,
                           alpha=0.05, power=0.8) for u in ups],
        color=GREEN, lw=2, label="Test on typical order (log scale)",
    )
    ax.plot(
        ups * 100,
        [power.solve_power(effect_size=u * mean_raw / sd_raw,
                           alpha=0.05, power=0.8) for u in ups],
        color=RED, lw=2, label="Test on mean order value",
    )
    ax.set(yscale="log", xlabel="Uplift to detect (%)",
           ylabel="Orders needed per arm (log scale)",
           title="How many orders does a 2-arm test need? (80% power)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("fig_p2_power.png", dpi=150)
    plt.close()
    print("Saved fig_p2_*.png (7 figures)")

    with open("summary_part2.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print("Saved summary_part2.json")
    return summary


if __name__ == "__main__":
    main()