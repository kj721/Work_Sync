# -*- coding: utf-8 -*-
"""
Divorce Settlement Monte Carlo Analysis
========================================
Compares the NPV cost of accepting a known settlement offer against
the full probability-weighted distribution of trial outcomes.

USAGE:
  python divorce_monte_carlo.py

Edit the CONFIGURATION section below to match your situation.
All figures are in TODAY'S dollars (real terms, not nominal).
"""

import sys
import io
# Ensure Unicode output works on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION  ← Edit everything in this section
# =============================================================================

# ── Personal details ──────────────────────────────────────────────────────────
YOUR_AGE        = 51    # your current age
RETIREMENT_AGE  = 65    # age you plan to retire (payments may change here)
LIFE_EXPECTANCY = 85    # conservative upper bound for YOUR payment obligation
SPOUSE_AGE      = 50
SPOUSE_LIFE_EXP = 87    # payments end at her death (women's average ~87)

# ── Discount rate ─────────────────────────────────────────────────────────────
# Use a REAL (inflation-adjusted) rate.  5% real is reasonable for a
# diversified portfolio.  Lower = maintenance costs hurt more in NPV.
DISCOUNT_RATE = 0.05

# ── THE SETTLEMENT OFFER (what is currently on the table) ─────────────────────
# Set this to the proposal you are evaluating.
SETTLEMENT = {
    "monthly_maintenance" : 9_000,      # $/month she is asking for
    "duration_type"       : "perpetuity",  # "perpetuity" | "retirement" | "years"
    "duration_years"      : None,          # used only if duration_type == "years"
    "annual_cola"         : 0.03,          # annual cost-of-living escalator
    # Your total remaining attorney cost to reach and execute the settlement deal
    "your_legal_fees"     : 25_000,
}

# ── TRIAL OUTCOME SCENARIOS ───────────────────────────────────────────────────
# Define every plausible outcome at trial as a scenario with:
#   prob           – relative weight (auto-normalised, does NOT need to sum to 1)
#   maint_lo/hi    – uniform range for monthly maintenance award ($)
#   duration_type  – "years" | "retirement" | "perpetuity"
#   duration_lo/hi – used only when duration_type == "years"
#   cola_lo/hi     – range for annual COLA applied to the award
#   your_fees      – YOUR total attorney fees to reach a trial verdict
#   her_fees_prob  – probability the judge orders YOU to pay HER attorney fees
#   her_fees_lo/hi – range of her total fees if you are ordered to pay them
#
# Tip: start with your lawyer's honest probability estimates for each bucket.

TRIAL_SCENARIOS = [
    {
        "name"          : "Best Case: Short finite award",
        # Judge finds long marriage but sees her as employable; awards modest
        # rehabilitative maintenance for a few years.
        "prob"          : 0.08,
        "maint_lo"      : 1_500,
        "maint_hi"      : 3_500,
        "duration_type" : "years",
        "duration_lo"   : 2,
        "duration_hi"   : 6,
        "cola_lo"       : 0.00,
        "cola_hi"       : 0.015,
        "your_fees"     : 65_000,
        "her_fees_prob" : 0.05,
        "her_fees_lo"   : 25_000,
        "her_fees_hi"   : 55_000,
    },
    {
        "name"          : "Moderate: Mid-length time-limited award",
        # Judge awards significant maintenance but caps it at a fixed term.
        "prob"          : 0.28,
        "maint_lo"      : 3_500,
        "maint_hi"      : 6_500,
        "duration_type" : "years",
        "duration_lo"   : 6,
        "duration_hi"   : 14,
        "cola_lo"       : 0.01,
        "cola_hi"       : 0.03,
        "your_fees"     : 90_000,
        "her_fees_prob" : 0.20,
        "her_fees_lo"   : 40_000,
        "her_fees_hi"   : 90_000,
    },
    {
        "name"          : "Adverse: Award runs to your retirement",
        # Judge orders maintenance but ties review/termination to your retirement.
        # Amount may step down at retirement (modelled by ending payments there).
        "prob"          : 0.37,
        "maint_lo"      : 4_500,
        "maint_hi"      : 8_000,
        "duration_type" : "retirement",
        "duration_lo"   : None,
        "duration_hi"   : None,
        "cola_lo"       : 0.02,
        "cola_hi"       : 0.03,
        "your_fees"     : 110_000,
        "her_fees_prob" : 0.40,
        "her_fees_lo"   : 60_000,
        "her_fees_hi"   : 120_000,
    },
    {
        "name"          : "Worst Case: Permanent / true perpetuity",
        # Judge awards indefinite maintenance; continues until her death or
        # a future modification motion — which costs money to bring.
        "prob"          : 0.27,
        "maint_lo"      : 6_000,
        "maint_hi"      : 10_000,
        "duration_type" : "perpetuity",
        "duration_lo"   : None,
        "duration_hi"   : None,
        "cola_lo"       : 0.025,
        "cola_hi"       : 0.04,
        "your_fees"     : 130_000,
        "her_fees_prob" : 0.60,
        "her_fees_lo"   : 80_000,
        "her_fees_hi"   : 160_000,
    },
]

# ── Simulation controls ───────────────────────────────────────────────────────
N_SIMULATIONS = 200_000
RANDOM_SEED   = 42


# =============================================================================
# CORE MATH
# =============================================================================

def pv_growing_annuity(pmt_monthly: float, cola_annual: float,
                       n_years: float, discount_rate: float) -> float:
    """
    Present value of a monthly payment stream that grows at cola_annual per year
    for n_years, discounted at discount_rate per year.

    Uses the closed-form growing annuity formula.
    """
    if n_years <= 0 or pmt_monthly <= 0:
        return 0.0
    n = int(round(n_years * 12))
    r = discount_rate / 12      # monthly discount rate
    g = cola_annual / 12        # monthly growth rate
    if abs(r - g) < 1e-10:
        return pmt_monthly * n  # degenerate case: r == g
    return pmt_monthly * (1.0 - ((1.0 + g) / (1.0 + r)) ** n) / (r - g)


def draw_durations(scenario: dict, rng: np.random.Generator, n: int) -> np.ndarray:
    """Vectorised duration draw for n simulations given a scenario dict."""
    dtype = scenario["duration_type"]
    if dtype == "years":
        return rng.uniform(scenario["duration_lo"], scenario["duration_hi"], n)
    elif dtype == "retirement":
        base = float(RETIREMENT_AGE - YOUR_AGE)
        # Small uncertainty (±2 yr std) around your planned retirement age
        return np.clip(rng.normal(base, 2.0, n), 1.0, float(LIFE_EXPECTANCY - YOUR_AGE))
    elif dtype == "perpetuity":
        # Payments stop at the earlier of her death or your death
        # (most courts terminate on payor death; adjust if yours differ)
        spouse_rem = np.clip(rng.normal(float(SPOUSE_LIFE_EXP - SPOUSE_AGE), 4.0, n), 1.0, 60.0)
        your_rem   = np.clip(rng.normal(float(LIFE_EXPECTANCY  - YOUR_AGE),  4.0, n), 1.0, 60.0)
        return np.minimum(spouse_rem, your_rem)
    raise ValueError(f"Unknown duration_type: {dtype!r}")


# =============================================================================
# MONTE CARLO ENGINE
# =============================================================================

def run_simulation() -> dict:
    rng = np.random.default_rng(RANDOM_SEED)

    # Normalise scenario probabilities
    raw_probs = np.array([s["prob"] for s in TRIAL_SCENARIOS], dtype=float)
    probs     = raw_probs / raw_probs.sum()

    # Assign each simulation draw to a scenario
    scenario_idx = rng.choice(len(TRIAL_SCENARIOS), size=N_SIMULATIONS, p=probs)

    # Output arrays
    trial_total   = np.zeros(N_SIMULATIONS)
    maint_npv_arr = np.zeros(N_SIMULATIONS)
    monthly_arr   = np.zeros(N_SIMULATIONS)
    dur_arr       = np.zeros(N_SIMULATIONS)

    for i, s in enumerate(TRIAL_SCENARIOS):
        mask = (scenario_idx == i)
        n    = int(mask.sum())
        if n == 0:
            continue

        monthly = rng.uniform(s["maint_lo"], s["maint_hi"], n)
        cola    = rng.uniform(s["cola_lo"],  s["cola_hi"],  n)
        dur     = draw_durations(s, rng, n)

        # NPV of the maintenance stream for each draw
        maint_npv = np.array([
            pv_growing_annuity(m, c, d, DISCOUNT_RATE)
            for m, c, d in zip(monthly, cola, dur)
        ])

        # Attorney fee exposure
        pay_her = rng.random(n) < s["her_fees_prob"]
        her_fees = np.where(pay_her,
                            rng.uniform(s["her_fees_lo"], s["her_fees_hi"], n),
                            0.0)

        trial_total[mask]   = maint_npv + s["your_fees"] + her_fees
        maint_npv_arr[mask] = maint_npv
        monthly_arr[mask]   = monthly
        dur_arr[mask]       = dur

    # ── Settlement NPV ────────────────────────────────────────────────────────
    sd = SETTLEMENT
    if sd["duration_type"] == "perpetuity":
        settle_dur = float(SPOUSE_LIFE_EXP - SPOUSE_AGE)  # expected remaining life
    elif sd["duration_type"] == "retirement":
        settle_dur = float(RETIREMENT_AGE - YOUR_AGE)
    else:
        settle_dur = float(sd["duration_years"])

    settle_maint_npv = pv_growing_annuity(
        sd["monthly_maintenance"], sd["annual_cola"], settle_dur, DISCOUNT_RATE
    )
    settlement_total = settle_maint_npv + sd["your_legal_fees"]

    return {
        "trial_total"    : trial_total,
        "maint_npv"      : maint_npv_arr,
        "monthly"        : monthly_arr,
        "duration"       : dur_arr,
        "scenario"       : scenario_idx,
        "settlement_npv" : settlement_total,
        "settle_maint"   : settle_maint_npv,
        "settle_dur"     : settle_dur,
    }


# =============================================================================
# TEXT REPORT
# =============================================================================

def print_report(R: dict) -> None:
    t  = R["trial_total"]
    s  = R["settlement_npv"]
    pct_trial_worse = float((t > s).mean() * 100)
    pct_trial_better = 100.0 - pct_trial_worse

    SEP  = "=" * 68
    DASH = "-" * 68

    print(f"\n{SEP}")
    print("   DIVORCE SETTLEMENT  --  MONTE CARLO ANALYSIS")
    print(SEP)
    print(f"   Simulations : {N_SIMULATIONS:>10,}")
    print(f"   Discount    : {DISCOUNT_RATE:.1%} real per year")
    print(f"   Your age    : {YOUR_AGE}     Retirement age : {RETIREMENT_AGE}")
    print(f"   Spouse age  : {SPOUSE_AGE}     Life exp (her) : {SPOUSE_LIFE_EXP}")

    print(f"\n{DASH}")
    print("   SETTLEMENT OFFER (NPV)")
    print(DASH)
    sd = SETTLEMENT
    print(f"   Monthly maintenance  : ${sd['monthly_maintenance']:>10,.0f}")
    print(f"   Duration type        :  {sd['duration_type']}")
    print(f"   Effective duration   : {R['settle_dur']:>8.1f} years")
    print(f"   Annual COLA          : {sd['annual_cola']:>8.1%}")
    print(f"   Maintenance NPV      : ${R['settle_maint']:>12,.0f}")
    print(f"   Your attorney fees   : ${sd['your_legal_fees']:>12,.0f}")
    print(f"   {'-'*45}")
    print(f"   TOTAL SETTLEMENT NPV : ${s:>12,.0f}")

    print(f"\n{DASH}")
    print("   TRIAL OUTCOME DISTRIBUTION (NPV)")
    print(DASH)
    ptiles = [5, 10, 25, 50, 75, 90, 95]
    pvals  = np.percentile(t, ptiles)
    print(f"   {'Percentile':>12}   {'Trial NPV Cost':>16}")
    print(f"   {'-'*12}   {'-'*16}")
    for p, v in zip(ptiles, pvals):
        flag = "  <- settlement" if p == ptiles[np.argmin(np.abs(pvals - s))] else ""
        print(f"   {p:>11}th   ${v:>15,.0f}{flag}")
    print(f"\n   Mean   : ${t.mean():>12,.0f}")
    print(f"   Std dev: ${t.std():>12,.0f}")

    print(f"\n{DASH}")
    print("   DECISION ANALYSIS")
    print(DASH)
    print(f"   Settlement NPV                      : ${s:>12,.0f}")
    print(f"   Expected trial cost (mean)          : ${t.mean():>12,.0f}")
    print(f"   Expected trial cost (median)        : ${np.median(t):>12,.0f}")
    print(f"   Trials MORE expensive than settle   : {pct_trial_worse:>6.1f}%")
    print(f"   Trials LESS expensive than settle   : {pct_trial_better:>6.1f}%")

    delta = t.mean() - s
    print(f"\n   Mean trial cost vs. settlement      : {'+' if delta>0 else ''}${delta:,.0f}")

    if pct_trial_worse >= 65:
        verdict = "SETTLE  — majority of trial outcomes cost MORE than settling"
        advice  = ("  The settlement, even if painful, provides cost certainty "
                   "below the expected trial outcome. The legal fee exposure "
                   "is a significant driver; consider negotiating on that lever.")
    elif pct_trial_worse >= 45:
        verdict = "MARGINAL — trial is nearly a coin-flip vs. settlement"
        advice  = ("  The outcomes are closely balanced. Key levers: negotiating "
                   "down the monthly amount, adding a step-down at retirement, "
                   "or capping duration would shift the math meaningfully.")
    else:
        verdict = "CONTEST — most trial outcomes are cheaper than the current offer"
        advice  = ("  The settlement ask is above the central trial outcome. "
                   "Continuing toward trial (while managing legal fee risk) "
                   "has a positive expected value vs. this settlement figure.")

    print(f"\n   VERDICT: {verdict}")
    print(f"\n{advice}")

    print(f"\n{DASH}")
    print("   BREAKDOWN BY TRIAL SCENARIO")
    print(DASH)
    norm = sum(s_["prob"] for s_ in TRIAL_SCENARIOS)
    for i, sc in enumerate(TRIAL_SCENARIOS):
        mask = R["scenario"] == i
        sub  = t[mask]
        if len(sub) == 0:
            continue
        pct_worse_sc = float((sub > R["settlement_npv"]).mean() * 100)
        print(f"\n   [{i+1}] {sc['name']}")
        print(f"        Assigned probability  : {sc['prob']/norm:>6.1%}")
        print(f"        Median NPV cost       : ${np.median(sub):>12,.0f}")
        print(f"        90th-pct NPV cost     : ${np.percentile(sub, 90):>12,.0f}")
        print(f"        % worse than settle   : {pct_worse_sc:>6.1f}%")
        avg_monthly = R["monthly"][mask].mean()
        avg_dur     = R["duration"][mask].mean()
        print(f"        Avg monthly award     : ${avg_monthly:>10,.0f}   Avg duration: {avg_dur:.1f} yrs")

    print(f"\n{SEP}\n")


# =============================================================================
# SENSITIVITY TABLES
# =============================================================================

def sensitivity_analysis(R: dict) -> None:
    t   = R["trial_total"]
    dur = R["settle_dur"]

    print("-" * 68)
    print("   SENSITIVITY: Settlement amount vs. % of trial outcomes it beats")
    print(f"   (Duration fixed at {dur:.0f} yrs, COLA {SETTLEMENT['annual_cola']:.1%}, "
          f"your fees ${SETTLEMENT['your_legal_fees']:,})")
    print(f"\n   {'Monthly $':>12}  {'Settlement NPV':>16}  {'Beats % of trials':>18}")
    print(f"   {'-'*12}  {'-'*16}  {'-'*18}")
    for monthly in range(2_000, 12_001, 1_000):
        npv = pv_growing_annuity(monthly, SETTLEMENT["annual_cola"], dur, DISCOUNT_RATE)
        npv += SETTLEMENT["your_legal_fees"]
        pct  = float((t > npv).mean() * 100)
        marker = " << current ask" if monthly == SETTLEMENT["monthly_maintenance"] else ""
        print(f"   ${monthly:>11,}  ${npv:>15,.0f}  {pct:>17.1f}%{marker}")

    print()
    print("-" * 68)
    print("   SENSITIVITY: Maintenance duration (at settlement monthly ask)")
    m = SETTLEMENT["monthly_maintenance"]
    print(f"   (Monthly ${m:,}, COLA {SETTLEMENT['annual_cola']:.1%})")
    print(f"\n   {'Duration':>12}  {'Settlement NPV':>16}  {'Beats % of trials':>18}")
    print(f"   {'-'*12}  {'-'*16}  {'-'*18}")
    for dur_y in [5, 7, 10, 12, 14, 20, 25, 30, 37]:
        npv = pv_growing_annuity(m, SETTLEMENT["annual_cola"], dur_y, DISCOUNT_RATE)
        npv += SETTLEMENT["your_legal_fees"]
        pct  = float((t > npv).mean() * 100)
        marker = ""
        if dur_y == RETIREMENT_AGE - YOUR_AGE:
            marker = " <- to your retirement"
        elif dur_y == int(R["settle_dur"]):
            marker = " <- current ask"
        print(f"   {dur_y:>10} yrs  ${npv:>15,.0f}  {pct:>17.1f}%{marker}")

    # Break-even: what monthly amount gives 50% probability of being better than trial
    target_pct = 50.0
    low, high  = 500.0, 20_000.0
    for _ in range(60):
        mid = (low + high) / 2
        npv = pv_growing_annuity(mid, SETTLEMENT["annual_cola"], R["settle_dur"], DISCOUNT_RATE)
        npv += SETTLEMENT["your_legal_fees"]
        if float((t > npv).mean() * 100) > target_pct:
            # Too many trials beat settlement; need higher monthly to raise NPV
            low = mid
        else:
            # Too few trials beat settlement; need lower monthly to lower NPV
            high = mid
    be_monthly = (low + high) / 2
    be_npv = pv_growing_annuity(be_monthly, SETTLEMENT["annual_cola"],
                                R["settle_dur"], DISCOUNT_RATE)
    be_npv += SETTLEMENT["your_legal_fees"]
    print(f"\n   Break-even monthly (50% of trials worse): ${be_monthly:>8,.0f}  "
          f"(NPV ${be_npv:,.0f})")
    print()


# =============================================================================
# CHARTS
# =============================================================================

def plot_results(R: dict) -> None:
    t      = R["trial_total"]
    s      = R["settlement_npv"]
    colors = ["#27ae60", "#2980b9", "#e67e22", "#c0392b"]
    ALPHA  = 0.60

    fig = plt.figure(figsize=(16, 13))
    fig.suptitle(
        "Divorce Settlement — Monte Carlo Analysis\n"
        f"Settlement NPV ${s:,.0f}  vs  Trial outcomes  (n={N_SIMULATIONS:,})",
        fontsize=13, fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.32)

    # ── Panel 1: Stacked NPV histogram with settlement line ──────────────────
    ax1 = fig.add_subplot(gs[0, :])
    lo  = np.percentile(t, 0.5)
    hi  = np.percentile(t, 99.5)
    bins = np.linspace(lo, hi, 90)

    for i, sc in enumerate(TRIAL_SCENARIOS):
        mask = R["scenario"] == i
        sub  = t[mask]
        clipped = sub[(sub >= lo) & (sub <= hi)]
        ax1.hist(clipped, bins=bins, alpha=ALPHA, color=colors[i],
                 label=sc["name"], stacked=False)

    ax1.axvline(s, color="black", lw=2.5, ls="--",
                label=f"Settlement NPV  ${s:,.0f}")
    ax1.axvspan(lo, s, alpha=0.06, color="#27ae60", zorder=0)
    ax1.axvspan(s, hi, alpha=0.06, color="#c0392b", zorder=0)
    ax1.text(s * 0.75, ax1.get_ylim()[1] * 0.92, "Trial cheaper\nthan settlement",
             ha="center", fontsize=8, color="#27ae60", alpha=0.9)
    ax1.text(s * 1.20, ax1.get_ylim()[1] * 0.92, "Trial more\nexpensive",
             ha="center", fontsize=8, color="#c0392b", alpha=0.9)
    fmt = plt.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M" if x >= 1e6 else f"${x/1e3:.0f}K")
    ax1.xaxis.set_major_formatter(fmt)
    ax1.set_xlabel("Total Cost — NPV (today's dollars)", fontsize=11)
    ax1.set_ylabel("Simulation count", fontsize=11)
    ax1.set_title("Trial Outcome NPV Distribution across All Scenarios", fontsize=11)
    ax1.legend(fontsize=8.5, loc="upper right")
    ax1.grid(axis="y", alpha=0.25)

    # ── Panel 2: CDF ─────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    st  = np.sort(t)
    cdf = np.arange(1, len(st) + 1) / len(st)
    ax2.plot(st, cdf, color="#2c3e50", lw=1.5)
    ax2.axvline(s, color="red", ls="--", lw=2, label=f"Settlement ${s:,.0f}")
    p_at_s = float(np.searchsorted(st, s)) / len(st)
    ax2.axhline(p_at_s, color="gray", ls=":", lw=1)
    ax2.annotate(
        f"{p_at_s:.1%} of trials\ncost ≤ settlement",
        xy=(s, p_at_s),
        xytext=(s * 0.55, p_at_s - 0.14),
        arrowprops=dict(arrowstyle="->", color="gray", lw=1),
        fontsize=8, color="#2c3e50"
    )
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1e3:.0f}K"))
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax2.set_xlabel("Total NPV Cost ($)", fontsize=10)
    ax2.set_ylabel("Cumulative Probability", fontsize=10)
    ax2.set_title("CDF: Probability That Trial\nCosts ≤ Given Amount", fontsize=10)
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)

    # ── Panel 3: Monthly award distribution ──────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    for i, sc in enumerate(TRIAL_SCENARIOS):
        mask = R["scenario"] == i
        ax3.hist(R["monthly"][mask], bins=50, alpha=ALPHA, color=colors[i],
                 label=sc["name"].split(":")[0])
    ax3.axvline(SETTLEMENT["monthly_maintenance"], color="black", lw=2, ls="--",
                label=f"Settlement ask ${SETTLEMENT['monthly_maintenance']:,}/mo")
    ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax3.set_xlabel("Monthly Award ($)", fontsize=10)
    ax3.set_ylabel("Count", fontsize=10)
    ax3.set_title("Distribution of Monthly\nMaintenance Awards at Trial", fontsize=10)
    ax3.legend(fontsize=7.5)
    ax3.grid(axis="y", alpha=0.25)

    plt.savefig("settlement_analysis.png", dpi=150, bbox_inches="tight")
    print("  Chart saved -> settlement_analysis.png")
    plt.show()


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    print(f"Running {N_SIMULATIONS:,} simulations...")
    R = run_simulation()
    print_report(R)
    sensitivity_analysis(R)
    plot_results(R)
