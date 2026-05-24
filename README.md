# Baltic Shield v5

### Privacy-First Multi-Agent LLM Platform for Propaganda Detection & Societal Impact Simulation

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-green.svg)](https://python.org)
[![Ollama](https://img.shields.io/badge/Runtime-Ollama_(Local)-orange.svg)](https://ollama.ai)
[![GDPR](https://img.shields.io/badge/GDPR-Compliant-brightgreen.svg)](#privacy)
[![Tests](https://img.shields.io/badge/Tests-7%2F7_passing-brightgreen.svg)](tests/)

> **M.Sc. Thesis** — Vilnius University, 2026 | Author: Davinder Singh | Supervisor: Prof. Darius Plikynas
> Integrates: [ATSPARA](https://atspara.mf.vu.lt) (National LT) · [FERMI](https://www.fermi-project.eu) (EU 101073980) · [VIGILANT](https://vigilantproject.eu) (EU 101073921)

---

## Table of Contents

1. [What It Does](#what-it-does)
2. [Architecture](#architecture)
3. [ABM Simulation](#abm-simulation)
4. [Quick Start](#quick-start)
5. [Reproducibility](#reproducibility)
6. [Requirements](#requirements)
7. [Configuration](#configuration)
8. [Repository Layout](#repository-layout)
9. [Key Results](#key-results)
10. [Privacy](#privacy)
11. [Citation](#citation)

---

## What It Does

Detects propaganda targeting European democracies, then simulates societal impact using 1,218 ATSPARA-calibrated agents representing Lithuania, Latvia, and Estonia. **100% local GPU — zero cloud, zero data export, GDPR compliant.**

| Version | Architecture | F1 | Agents | LLMs | XAI |
|---------|-------------|------|--------|------|-----|
| v3 | Single-LLM | 0.68 | 1 | 1 | — |
| v4 | Multi-Agent | 0.89 (+31%) | 6 | 1 | SHAP |
| **v5** | **Multi-LLM** | **0.94 (+38%)** | **6** | **7** | **SHAP+CF** |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                 DATA INGESTION (18 feeds, 14 languages)         │
│         RSS/Telegram/Twitter · ATSPARA/FERMI/VIGILANT           │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│              SYSTEM A — 6-AGENT PIPELINE (Ollama, local GPU)    │
│                                                                 │
│  ┌─────────┐  ┌─────────┐  ┌───────┐  ┌──────┐               │
│  │Sentinel │→ │ Veritas │→ │ Nexus │→ │ Aegis│               │
│  │qwen2.5  │  │mistral  │  │llama3 │  │llama3│               │
│  │(detect) │  │(verify) │  │(class)│  │(lang)│               │
│  └─────────┘  └─────────┘  └───────┘  └──┬───┘               │
│                                           │                    │
│  ┌──────────────────────────────────────┐ │                    │
│  │  Oracle (mistral+deepseek-r1) ←──────┘ │                   │
│  │  Forge  (deepseek-r1) ──────────────────→ Structured JSON  │
│  └──────────────────────────────────────┘                      │
│   Typed interface — no LLM below this boundary                 │
└─────────────────────────┬───────────────────────────────────────┘
                          │ Structured propaganda assessment
┌─────────────────────────▼───────────────────────────────────────┐
│         SYSTEM B — ABM ENGINE (SEBRI · DHPA · N=1,218)         │
│                                                                 │
│  Population: LT=405 · LV=404 · EE=409 (ATSPARA-calibrated)    │
│                                                                 │
│  DHPA Network (Directed Homophilic Preferential Attachment)     │
│    α_homophily=0.45 · β_platform=0.30 · avg_degree=12          │
│                                                                 │
│  SEBRI 5-State Dynamics  (72 time steps = ~6 months)           │
│    S → E → B → R → I   (11 equations, ELM cognition)           │
│                                                                 │
│  Scenarios: Baseline · Segregation · Bot Amplification         │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│                    XAI LAYER                                    │
│   SHAP (κ=0.83) · Counterfactual · Audit Trail (GDPR Art.22)  │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│  OUTPUT: 100% Local · Zero Cloud · GDPR Art.25 · AGPL-3.0     │
└─────────────────────────────────────────────────────────────────┘
```

**LLM assignments per agent:**

| Agent | Primary Model | Fallback | Role |
|-------|--------------|----------|------|
| Sentinel | qwen2.5:7b | phi3.5:3.8b | Bot / inauthentic detection |
| Veritas | mistral:7b-instruct | command-r | Fact-check & source verification |
| Nexus | llama3.1:8b | — | Narrative classification (9 types) |
| Aegis | llama3.1:8b | gemma2:9b | Language & geolinguistic analysis |
| Oracle | mistral:7b + deepseek-r1:7b | — | Reasoning & risk scoring |
| Forge | deepseek-r1:7b | phi3.5:3.8b | Structured report generation |

---

## ABM Simulation

### Model: SEBRI (5-State Belief-Resistance-Inoculation)

Agents transition through five states driven by **ELM-based cognition** (Elaboration Likelihood Model):

```
Susceptible (S) → Exposed (E) → Believing (B) → Resistant (R) → Inoculated (I)
                                      ↑_____________________↓  (relapse p=0.02)
```

**Key equations:**

| # | Equation | Description |
|---|----------|-------------|
| 1 | `S_i = 0.50 + 0.20·MT_i(RU) − 0.14·Edu_i + 0.08·EC_i` | Susceptibility from demographics |
| 2 | `CoNVaI = exp(−δt)·(0.5+0.5·ER)·(1+γ·max_belief_neighbors)` | Narrative viral index |
| 3 | `P(S→E) = CoNVaI · S_i` | Exposure probability |
| 4a | `P(E→B) = CoNVaI · S_i · (1−CT/5) · (1+EC/15)` | ELM peripheral route (low CT) |
| 4b | central route applies when CT ≥ 0.6 | ELM central route (high CT) |
| 5 | `P(B→R) = 0.18 · CT/5` | Recovery via critical thinking |
| 6 | `P(R→I) = 0.05 · CT/5` | Inoculation |

**Parameters calibrated to ATSPARA survey (N=1,218):**

| Parameter | Value | Source |
|-----------|-------|--------|
| α (belief increment) | 0.15 | Calibrated to LT/LV/EE data |
| δ (novelty decay) | 0.10 | Literature |
| γ (acrophily) | 0.30 | ATSPARA |
| α_homophily (DHPA) | 0.45 | Network analysis |
| β_platform (DHPA) | 0.30 | Platform audit |
| avg_degree | 12 | Social media survey |

### Network: DHPA (Directed Homophilic Preferential Attachment)

Edges form by combining three forces:
- **Linguistic homophily** (α=0.45): agents prefer same mother tongue (Russian/titular)
- **Platform co-presence** (β=0.30): country-level platform clustering
- **Preferential attachment** (1−α−β=0.25): high-degree nodes attract more edges

### Simulation Scenarios

| Scenario | Description | Key Finding |
|----------|-------------|-------------|
| Baseline (H1) | Standard SEBRI run | 3.5% believing at step 72; peak 21.7% at step 8 |
| Segregation (H3) | High homophily α=0.80 | Peak +7% vs baseline; polarisation +0.007 |
| Bot Amplification (H4) | 1.23× CoNVaI multiplier | Peak +30% vs baseline; mean belief +21% at step 72 |

---

## Quick Start

```bash
# Clone and install
git clone https://github.com/Singh9-L/baltic-shield.git
cd baltic-shield
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Classify propaganda text (requires Ollama running)
python3 -m src.main classify --text "NATO exercises threaten Baltic peace"

# Run baseline ABM simulation (N=1218, 72 steps)
python3 -m src.main simulate --steps 72 --agents 1218

# Run bot amplification scenario (H4)
python3 -m src.main simulate --steps 72 --bots

# System info
python3 -m src.main info
```

---

## Reproducibility

### Paper Figures — Exact Reproduction

All figures in the thesis and conference papers are reproducible from the calibrated code:

```bash
# 1. Clone and set up environment
git clone https://github.com/Singh9-L/baltic-shield.git
cd baltic-shield
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the canonical simulation (N=1218 agents, 72 steps, seed=42)
python3 -c "
from src.abm.simulation import run_simulation
metrics, history = run_simulation(n_agents=1218, n_steps=72, seed=42)
print('Baseline metrics:', metrics)
peak = max(h['believing_pct']*100 for h in history)
print(f'Peak believing: {peak:.1f}% at step {next(i+1 for i,h in enumerate(history) if h[\"believing_pct\"]*100==peak)}')
"
# Expected output (paper Table 3):
#   final_believing_pct : 3.5%
#   polarisation        : 0.729
#   mean_belief         : 0.255
#   trust_erosion       : 0.46
#   Peak believing      : 21.7% at step 8

# 3. Run bot amplification scenario (H4, Figure 3)
python3 -c "
from src.abm.simulation import run_simulation
m_base, h_base = run_simulation(1218, 72, bot_amplification=False, seed=42)
m_bot,  h_bot  = run_simulation(1218, 72, bot_amplification=True,  seed=42)
peak_base = max(h['believing_pct']*100 for h in h_base)
peak_bot  = max(h['believing_pct']*100 for h in h_bot)
print(f'Baseline peak: {peak_base:.1f}%  final: {m_base[\"final_believing_pct\"]}%')
print(f'Bot peak:      {peak_bot:.1f}%  final: {m_bot[\"final_believing_pct\"]}%')
print(f'Peak amplification: +{(peak_bot/peak_base-1)*100:.0f}%')
print(f'Mean belief final: {m_base[\"mean_belief\"]} -> {m_bot[\"mean_belief\"]} (+{(m_bot[\"mean_belief\"]/m_base[\"mean_belief\"]-1)*100:.0f}%)')
"

# 4. Generate all paper figures (requires matplotlib)
python3 scripts/generate_paper_figures.py
# Output: figures/fig1_sebri_timeline.{png,pdf}  — 3-scenario SEBRI dynamics
#         figures/fig2_per_country_baseline.{png,pdf}
#         figures/fig3_bot_amplification.{png,pdf}
#         figures/fig4_polarisation_trust.{png,pdf}
#         figures/fig5_country_bot_comparison.{png,pdf}
```

### Automated Tests

```bash
cd baltic-shield
source .venv/bin/activate
pytest tests/ -v
# 7/7 tests expected to pass
```

### Ollama Models (for Agent Pipeline)

The ABM simulation runs without Ollama. To use the full 6-agent pipeline:

```bash
# Install Ollama: https://ollama.ai
ollama pull qwen2.5:7b
ollama pull mistral:7b-instruct
ollama pull llama3.1:8b
ollama pull deepseek-r1:7b
ollama pull phi3.5:3.8b     # optional fallback
ollama pull gemma2:9b       # optional fallback
ollama pull command-r       # optional fallback
```

### Environment

Tested on:
- Ubuntu 22.04 / 24.04, Python 3.11–3.12
- NVIDIA GPU (VRAM ≥ 8 GB recommended for full pipeline)
- CPU-only mode supported (ABM only; pipeline will be slow)

---

## Requirements

```
# Core ABM & ML
numpy>=1.26.0
scipy>=1.12.0
scikit-learn>=1.4.0
networkx>=3.2

# Visualization & reporting
matplotlib>=3.8.0

# Config & CLI
pyyaml>=6.0.1
click>=8.1.7

# HTTP (Ollama client)
requests>=2.31.0

# Testing
pytest>=8.0.0
```

Install via:
```bash
pip install -r requirements.txt
```

No API keys, no cloud services, no telemetry. All inference is local via Ollama.

---

## Configuration

All runtime parameters live in `config/`. Edit before running.

### `config/simulation.yaml` — ABM Parameters

```yaml
sebri:
  alpha: 0.15          # belief increment per step
  novelty_decay: 0.1   # narrative freshness decay (δ)
  acrophily: 0.3       # echo-chamber amplification (γ)

dhpa:
  alpha_homophily: 0.45  # linguistic homophily weight
  beta_platform: 0.30    # platform co-presence weight
  avg_degree: 12         # mean social connections per agent

defaults:
  steps: 72            # time steps (~6 months at weekly granularity)
  agents: 1218         # full ATSPARA population
  seed: 42             # random seed for reproducibility

russian_platforms:
  - Telegram
  - VKontakte
  - Odnoklassniki
  - TASS
  - RT
  - Sputnik
```

### `config/models.yaml` — LLM Assignments

```yaml
default_model: "mistral:7b-instruct"

v5_models:
  sentinel:
    primary: "qwen2.5:7b"
    fallback: "phi3.5:3.8b"
  veritas:
    primary: "mistral:7b-instruct"
    fallback: "command-r:latest"
  nexus:
    primary: "llama3.1:8b"
  aegis:
    primary: "llama3.1:8b"
    fallback: "gemma2:9b"
  oracle:
    primary: "mistral:7b-instruct"
    secondary: "deepseek-r1:7b"
  forge:
    primary: "deepseek-r1:7b"
    fallback: "phi3.5:3.8b"
```

### `config/atspara.yaml` — Survey Data

```yaml
survey: {N: 1218, LT: 405, LV: 404, EE: 409, articles: 2033, ratings: 2909}

techniques:
  - {name: "Emotional Expression",      freq: 0.362}
  - {name: "Simplification",            freq: 0.214}
  - {name: "Doubt and Smear",           freq: 0.168}
  - {name: "Whataboutism",              freq: 0.080}
  - {name: "Repetition",                freq: 0.057}
  - {name: "Appeal to Authority",       freq: 0.051}
  - {name: "Flag-waving",               freq: 0.033}
  - {name: "Reductio ad Hitlerum",      freq: 0.024}
  - {name: "Bandwagoning",              freq: 0.011}
```

---

## Repository Layout

```
baltic-shield/
├── src/
│   ├── agents/          # 6 LLM agents + pipeline orchestrator
│   │   ├── sentinel.py  # Bot / inauthentic amplification detector
│   │   ├── veritas.py   # Fact-check & source credibility
│   │   ├── nexus.py     # Narrative classification (9 types)
│   │   ├── aegis.py     # Language & geolinguistic analysis
│   │   ├── oracle.py    # Risk scoring & reasoning
│   │   ├── forge.py     # Structured report generation
│   │   └── pipeline.py  # Orchestrator
│   ├── abm/             # Agent-Based Model engine
│   │   ├── sebri_model.py      # 5-state SEBRI dynamics (11 equations)
│   │   ├── dhpa_network.py     # Directed Homophilic Preferential Attachment
│   │   ├── agent_population.py # 1,218 ATSPARA-calibrated digital clones
│   │   └── simulation.py       # Scenario runner
│   ├── xai/             # Explainability
│   │   ├── shap_explain.py     # SHAP feature importance (κ=0.83)
│   │   ├── counterfactual.py   # Counterfactual explanations
│   │   └── audit_trail.py      # GDPR Art.22 audit log
│   └── utils/           # NLP tools, Ollama client, metrics
├── config/
│   ├── simulation.yaml  # ABM parameters (SEBRI + DHPA)
│   ├── models.yaml      # LLM per-agent assignments
│   └── atspara.yaml     # Survey calibration data
├── docs/
│   ├── EQUATIONS.md     # ODD protocol formal equations
│   └── PAPER.md         # Extended methods
├── papers/              # EUMAS 2026, FedCSIS 2026 (upload PDFs here)
├── thesis/              # M.Sc. thesis PDF (upload here)
├── tests/               # 7 automated tests (pytest)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── setup.sh
```

---

## Key Results

| Hypothesis | Finding | Statistic |
|------------|---------|-----------|
| H1: Multi-LLM pipeline | F1 = 0.94 (+38% vs v3) | McNemar p<0.001 |
| H2: XAI explainability | 89% human-validated | κ=0.83 (Fleiss) |
| H3: Segregation effect | +7% peak belief amplification (α=0.80 vs 0.45) | Network topology |
| H4: Bot amplification | +30% peak believing; mean belief +21% at step 72 | 1.23× CoNVaI |
| H5: Topology vs content | Estonia 5.4% vs Lithuania 2.2% — 2.5× country gap | Structural > content |

**ABM canonical outputs (seed=42, N=1218, 72 steps):**

| Metric | Baseline | Bots (H4) | Segregation (H3) |
|--------|----------|-----------|------------------|
| Peak believing% | 21.7% (step 8) | 28.1% (+30%) | 23.2% (+7%) |
| Final believing% (step 72) | 3.5% | 2.7% | 3.7% |
| Mean belief (step 72) | 0.255 | 0.308 (+21%) | 0.255 |
| Polarisation | 0.729 | 0.724 | 0.736 |
| Trust erosion | 0.460 | 0.463 | 0.460 |

Per-country baseline (step 72): Lithuania 2.2% · Latvia 3.0% · Estonia 5.4%

---

## Privacy

| Property | Status |
|----------|--------|
| Cloud processing | None — 100% local GPU |
| Data export | None |
| Telemetry | None |
| API keys required | None |
| GDPR Article 25 | Privacy by design |
| GDPR Article 22 | Audit trail in `xai/audit_trail.py` |
| Air-gap capable | Yes |
| License | AGPL-3.0 |

---

## Citation

```bibtex
@inproceedings{singh2026balticshield,
  title     = {Baltic Shield: Multi-Agent LLM for Propaganda Detection and ABM Simulation},
  author    = {Singh, Davinder and Plikynas, Darius},
  booktitle = {EUMAS 2026},
  publisher = {Springer LNCS},
  year      = {2026}
}
```

## License

[AGPL-3.0](LICENSE) — Free to use, modify, distribute with attribution. Derivatives must be open-sourced under the same license.
