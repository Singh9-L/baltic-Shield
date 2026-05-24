"""
Generate all paper figures for Baltic Shield (EUMAS 2026).
Usage:  python3 scripts/generate_paper_figures.py
Output: figures/ directory — PNG + PDF for each figure.
Seed 42, N=1218, 72 steps. Fully reproducible.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from src.abm.agent_population import generate_population, C as COUNTRY_CFG
from src.abm.dhpa_network import generate_dhpa_network
from src.abm.sebri_model import SEBRIModel, State
from src.abm.simulation import run_simulation

OUT = pathlib.Path("figures")
OUT.mkdir(exist_ok=True)

SEED = 42
STEPS = 72
N = 1218

COLORS = {
    "baseline": "#1f77b4",
    "bots":     "#d62728",
    "seg":      "#ff7f0e",
    "LT":       "#2ca02c",
    "LV":       "#9467bd",
    "EE":       "#8c564b",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})


def build_timeline(bots=False, homophily=0.45, seed=SEED):
    np.random.seed(seed)
    agents = generate_population(N, seed=seed)
    adj = generate_dhpa_network(agents, config={
        "alpha_homophily": homophily, "beta_platform": 0.30, "avg_degree": 12})
    model = SEBRIModel(agents, adj)
    for _ in range(STEPS):
        model.step(bot_amplification=bots)
    return model


def save(fig, name):
    for ext in ("png", "pdf"):
        p = OUT / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight")
    print(f"  saved {name}.png / .pdf")
    plt.close(fig)


# ── Figure 1: SEBRI timeline — 3-scenario comparison ──────────────────────────
print("Figure 1: SEBRI timeline …")
m_base = build_timeline(bots=False, homophily=0.45)
m_bot  = build_timeline(bots=True,  homophily=0.45)
m_seg  = build_timeline(bots=False, homophily=0.80)

steps = list(range(1, STEPS + 1))
base_pct = [h["believing_pct"] * 100 for h in m_base.history]
bot_pct  = [h["believing_pct"] * 100 for h in m_bot.history]
seg_pct  = [h["believing_pct"] * 100 for h in m_seg.history]

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(steps, base_pct, color=COLORS["baseline"], lw=2,   label="Baseline (H1)")
ax.plot(steps, bot_pct,  color=COLORS["bots"],     lw=2,   label=f"Bot ×1.23 (H4) — peak +{(max(bot_pct)/max(base_pct)-1)*100:.0f}%")
ax.plot(steps, seg_pct,  color=COLORS["seg"],      lw=2, ls="--", label=f"Segregation α=0.80 (H3) — peak +{(max(seg_pct)/max(base_pct)-1)*100:.0f}%")
ax.axvline(steps[base_pct.index(max(base_pct))], color=COLORS["baseline"], lw=0.8, ls=":")
ax.set_xlabel("Simulation step (≈ weekly)")
ax.set_ylabel("Believing agents (%)")
ax.set_title("SEBRI Dynamics — 3 Scenarios, N=1,218 (seed=42)")
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
ax.legend(framealpha=0.9)
ax.set_xlim(1, STEPS)
ax.grid(alpha=0.3)
# annotate peak
peak_step = steps[base_pct.index(max(base_pct))]
ax.annotate(f"Peak {max(base_pct):.1f}%\n(step {peak_step})",
            xy=(peak_step, max(base_pct)),
            xytext=(peak_step + 8, max(base_pct) - 2),
            arrowprops=dict(arrowstyle="->", color="gray"), fontsize=8)
save(fig, "fig1_sebri_timeline")


# ── Figure 2: Per-country believing% at step 72 (baseline) ───────────────────
print("Figure 2: Per-country breakdown …")
countries = ["Lithuania", "Latvia", "Estonia"]
final_pcts = []
for c in countries:
    ca = [a for a in m_base.agents if a.country == c]
    b = sum(1 for a in ca if a.state == State.B)
    final_pcts.append(b / len(ca) * 100)

fig, ax = plt.subplots(figsize=(5, 3.2))
bars = ax.bar(countries, final_pcts,
              color=[COLORS["LT"], COLORS["LV"], COLORS["EE"]], width=0.5)
for bar, pct in zip(bars, final_pcts):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
            f"{pct:.1f}%", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Believing agents at step 72 (%)")
ax.set_title("Per-Country Propaganda Belief Rate (Baseline, seed=42)")
ax.set_ylim(0, max(final_pcts) * 1.3)
ax.grid(axis="y", alpha=0.3)
save(fig, "fig2_per_country_baseline")


# ── Figure 3: Bot amplification — timeline overlay ────────────────────────────
print("Figure 3: Bot amplification overlay …")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))

ax = axes[0]
ax.plot(steps, base_pct, color=COLORS["baseline"], lw=2, label="Baseline")
ax.plot(steps, bot_pct,  color=COLORS["bots"],     lw=2, label="Bot ×1.23")
ax.fill_between(steps, base_pct, bot_pct,
                where=[b > a for a, b in zip(base_pct, bot_pct)],
                alpha=0.15, color=COLORS["bots"], label="Bot excess")
ax.set_xlabel("Step")
ax.set_ylabel("Believing agents (%)")
ax.set_title("Bot Amplification Effect")
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
ax.legend(framealpha=0.9)
ax.set_xlim(1, STEPS)
ax.grid(alpha=0.3)

ax = axes[1]
mean_base = [h["mean_belief"] for h in m_base.history]
mean_bot  = [h["mean_belief"] for h in m_bot.history]
ax.plot(steps, mean_base, color=COLORS["baseline"], lw=2, label="Baseline mean belief")
ax.plot(steps, mean_bot,  color=COLORS["bots"],     lw=2, label="Bot mean belief")
ax.set_xlabel("Step")
ax.set_ylabel("Mean belief score")
ax.set_title("Mean Belief Trajectory")
ax.legend(framealpha=0.9)
ax.set_xlim(1, STEPS)
ax.grid(alpha=0.3)

fig.suptitle(f"H4: Bot Amplification (1.23× CoNVaI) — Peak +{(max(bot_pct)/max(base_pct)-1)*100:.0f}%, Mean belief +{(mean_bot[-1]/mean_base[-1]-1)*100:.0f}% at step 72",
             fontsize=10)
fig.tight_layout()
save(fig, "fig3_bot_amplification")


# ── Figure 4: Polarisation & trust erosion over time ─────────────────────────
print("Figure 4: Polarisation and trust …")
pol_base = [h["polarisation"]  for h in m_base.history]
tru_base = [h["mean_trust"]    for h in m_base.history]
pol_bot  = [h["polarisation"]  for h in m_bot.history]
tru_bot  = [h["mean_trust"]    for h in m_bot.history]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
axes[0].plot(steps, pol_base, color=COLORS["baseline"], lw=2, label="Baseline")
axes[0].plot(steps, pol_bot,  color=COLORS["bots"],     lw=2, label="Bot ×1.23")
axes[0].set_xlabel("Step"); axes[0].set_ylabel("Polarisation index")
axes[0].set_title("Belief Polarisation"); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[0].set_xlim(1, STEPS)

axes[1].plot(steps, tru_base, color=COLORS["baseline"], lw=2, label="Baseline")
axes[1].plot(steps, tru_bot,  color=COLORS["bots"],     lw=2, label="Bot ×1.23")
axes[1].set_xlabel("Step"); axes[1].set_ylabel("Mean institutional trust")
axes[1].set_title("Trust Erosion"); axes[1].legend(); axes[1].grid(alpha=0.3)
axes[1].set_xlim(1, STEPS)
axes[1].set_ylim(0.48, 0.56)

fig.suptitle("Polarisation & Trust Dynamics (seed=42)", fontsize=10)
fig.tight_layout()
save(fig, "fig4_polarisation_trust")


# ── Figure 5: Per-country — baseline vs bots ─────────────────────────────────
print("Figure 5: Per-country bot comparison …")
bot_pcts = []
for c in countries:
    ca = [a for a in m_bot.agents if a.country == c]
    b = sum(1 for a in ca if a.state == State.B)
    bot_pcts.append(b / len(ca) * 100)

x = np.arange(len(countries))
w = 0.35
fig, ax = plt.subplots(figsize=(5.5, 3.5))
b1 = ax.bar(x - w/2, final_pcts, w, label="Baseline",         color=COLORS["baseline"])
b2 = ax.bar(x + w/2, bot_pcts,   w, label="Bot ×1.23",        color=COLORS["bots"])
for bar, pct in zip(list(b1)+list(b2), final_pcts+bot_pcts):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
            f"{pct:.1f}%", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(countries)
ax.set_ylabel("Believing agents at step 72 (%)")
ax.set_title("Per-Country Belief: Baseline vs Bot Amplification")
ax.legend(framealpha=0.9)
ax.set_ylim(0, max(max(final_pcts), max(bot_pcts)) * 1.35)
ax.grid(axis="y", alpha=0.3)
save(fig, "fig5_country_bot_comparison")


# ── Summary table ─────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("CANONICAL NUMBERS (seed=42, N=1218, 72 steps)")
print("=" * 60)
print(f"{'Metric':<35} {'Baseline':>10} {'Bots':>8} {'Seg':>8}")
print("-" * 60)
base_m = m_base.get_metrics()
bot_m  = m_bot.get_metrics()
seg_m  = m_seg.get_metrics()
rows = [
    ("Final believing%",  base_m['final_believing_pct'],  bot_m['final_believing_pct'],  seg_m['final_believing_pct']),
    ("Peak believing%",   max(base_pct),                  max(bot_pct),                  max(seg_pct)),
    ("Mean belief (step 72)", base_m['mean_belief'],     bot_m['mean_belief'],           seg_m['mean_belief']),
    ("Polarisation",      base_m['polarisation'],         bot_m['polarisation'],          seg_m['polarisation']),
    ("Trust erosion",     base_m['trust_erosion'],        bot_m['trust_erosion'],         seg_m['trust_erosion']),
]
for label, b, bt, s in rows:
    print(f"  {label:<33} {b:>10.3f} {bt:>8.3f} {s:>8.3f}")
print()
print("Per-country baseline (step 72):")
for c, pct in zip(countries, final_pcts):
    print(f"  {c:<12}: {pct:.1f}%")
print()
print("Bot peak amplification vs baseline:")
print(f"  +{(max(bot_pct)/max(base_pct)-1)*100:.0f}% at step {steps[bot_pct.index(max(bot_pct))]}")
print(f"  Mean belief at step 72: +{(bot_m['mean_belief']/base_m['mean_belief']-1)*100:.0f}%")
print("=" * 60)
print(f"All figures written to {OUT.resolve()}/")
