# Market Microstructure Intelligence

[![CI](https://github.com/mohitkumar003/market-microstructure-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/mohitkumar003/market-microstructure-intelligence/actions/workflows/ci.yml)

**Status:** Research Framework (Level-2 LOB Engine, Exact & Depth-Normalized CKS OFI, Purged Walk-Forward + Newey–West HAC Evaluation, Interpretable L2 Detectors & Public LOBSTER AAPL Study)

Quantitative research on Level-2 limit order book (LOB) dynamics, Cont–Kukanov–Stoikov Order Flow Imbalance (OFI), trade-direction inference, microstructure event detection, and short-horizon out-of-sample price predictability.

> [!IMPORTANT]
> **Synthetic vs. Public Exchange Data Boundary:**
> - **Synthetic Experiment (`run_ofi_experiment.py`):** Evaluates order-book invariants and OFI predictability on controlled AR(1) order-flow shock streams vs. symmetric no-shock falsification controls. Because the synthetic shock stream embeds a persistent latent AR(1) driver across buckets, high synthetic $R^2_{\text{OOS}}$ demonstrates estimator & purge correctness rather than real-market alpha.
> - **Public Exchange Study (`run_public_lobster_study.py`):** Empirical walk-forward, Newey–West HAC, declustered/FDR-corrected detector event-study, and throughput evaluation on **49,999 real NASDAQ TotalView-ITCH events** from a **single equity trading day** (**LOBSTER `AAPL` `2012-06-21`, 5-level sample**) with intraday regime sensitivity across Open, Midday, and Close—this is **not** broad multi-asset or multi-day validation.

---

## 1. Research Problem & Motivation

Top-of-book trades alone miss passive limit additions and cancellations that alter queue depth ahead of price moves. Studying order-book imbalance, liquidity depletion, and passive replenishment requires:
1. Enforcing strict order-book state invariants and distinguishing Level-2 price-level depth from Level-3 order-ID reconstruction.
2. Isolating incremental predictive signal of L1 and depth-normalized Multi-Level OFI over signed trade-volume baselines (and Lee–Ready / tick-rule trade classification when aggressor tags are absent).
3. Preventing forward-target overlap leakage and over-confident $t$-statistics via purged/embargoed walk-forward evaluation and Newey–West HAC standard errors.
4. Evaluating anomaly/microstructure detectors through post-event mid-price impact and spread-change event studies rather than unverified heuristics.

---

## 2. Methodology & Mathematical Foundations

### A. Level-2 Limit Order Book (`src/microstructure/orderbook/lob.py`)
`LimitOrderBook` tracks tick-aligned aggregated price-level depth (`_bids`, `_asks`), explicitly scoped as an **L2 aggregated book** (not Level-3 order-ID queue priority). It validates positive finite prices/quantities, monotonic nanosecond timestamps, coherent `TRADE` side vs. `aggressor_side` (`BUY` hits Ask, `SELL` hits Bid), touch-execution or explicit multi-level sweep rules, and configurable two-sided vs. empty-side recovery (`require_two_sided`).

### B. Exact, Multi-Level & Depth-Normalized OFI (`src/microstructure/flow/ofi.py`)
For event transition $t-1 \to t$ and depth rank $m \in \{1, \dots, K\}$ (Cont, Kukanov & Stoikov, 2014):

$$e_t^{B,(m)} = \mathbb{I}(P_t^{B,(m)} \ge P_{t-1}^{B,(m)})\,q_t^{B,(m)} - \mathbb{I}(P_t^{B,(m)} \le P_{t-1}^{B,(m)})\,q_{t-1}^{B,(m)}$$

$$e_t^{A,(m)} = \mathbb{I}(P_t^{A,(m)} \le P_{t-1}^{A,(m)})\,q_t^{A,(m)} - \mathbb{I}(P_t^{A,(m)} \ge P_{t-1}^{A,(m)})\,q_{t-1}^{A,(m)}$$

$$\text{OFI}_t^{(m)} = e_t^{B,(m)} - e_t^{A,(m)}$$

- **Causal Depth Normalization (`ofi_norm_k3`):** Following Xu, Gould & Howison (2019), bucketed $\text{OFI}_b^{(m)}$ is divided by within-bucket mean resting depth $\bar{Q}_b$ across top-$K$ levels (zero future depth leakage).
- **Trade-Volume & Lee–Ready Baselines (`src/microstructure/flow/baselines.py`):** Computes signed aggressive volume (`classify_trade_direction`), prioritizing explicit aggressor tags and falling back to **Lee–Ready (1991)** midpoint quote comparison plus **tick-rule** inference for midpoint/unquoted prints.

### C. Purged Walk-Forward & Newey–West HAC (`src/microstructure/evaluation/predictive.py`)
- **Purging & Embargo:** Every training target $\Delta M_{t \to t+h}$ resolves strictly before `test_start` (`train_end = test_start - horizon - embargo`).
- **Newey–West (1987) HAC Standard Errors:** Evaluates OOS calibration regression $y_{\text{test}} = c_0 + c_1 \hat{y}_{\text{test}} + \varepsilon_t$ with Bartlett-kernel HAC lags ($\ge h$) to prevent inflated $t$-statistics on overlapping multi-bucket targets ($h > 1$).

### D. Interpretable L2 Detectors & Event Studies (`src/microstructure/detectors/events.py`)
1. `large_trade_sweep`: Aggressive trade $\ge 2.5\times$ trailing causal median trade size or consuming $\ge 70\%$ of L1 resting touch.
2. `touch_depletion`: L1 depth drops $\ge 60\%$ or touch price retreats.
3. `absorption_candidate`: Heavy touch trade ($\ge 65\%$ of L1 size) where resting touch price holds immediately post-trade.
4. `passive_replenishment_candidate`: Same-side `ADD` at the exact traded price within 5 events reloading $\ge 50\%$ of depleted volume. *(Explicitly treated as an L2 candidate only—not proof of hidden iceberg orders without L3 order IDs.)*
5. `fit_predict_isolation_forest`: `StandardScaler` + `IsolationForest` fitted strictly on training buckets and scored out-of-sample.

Every rule detector is evaluated **strictly post-event** (`snapshots[i+1 + h] - snapshots[i+1]`) after **horizon-gap declustering (`gap >= h`)** so post-event evaluation windows never overlap, alongside full-stream **Newey–West HAC $t$-stats** (`nlags >= 2*h`) and **Benjamini–Hochberg FDR $q$-values** across all tested hypotheses.

---

## 3. Repository Architecture

```text
market-microstructure-intelligence/
├── .github/workflows/ci.yml   # GitHub Actions CI (pytest, Ruff, strict mypy)
├── pyproject.toml             # Dependencies & strict tool configs
├── data/
│   ├── README.md              # Commercial vs. public data exclusion policy
│   └── synthetic/
├── docs/
│   ├── synthetic_ofi_summary.json
│   ├── public_lobster_summary.json
│   └── figures/               # Reproducible synthetic & AAPL LOBSTER SVGs
├── scripts/
│   ├── run_ofi_experiment.py
│   └── run_public_lobster_study.py
├── src/microstructure/
│   ├── data/lobster.py        # Public LOBSTER ITCH sample parser
│   ├── orderbook/lob.py       # Level-2 deterministic LOB state engine
│   ├── flow/                  # ofi.py (CKS + depth-norm OFI), baselines.py (Lee-Ready/TVI)
│   ├── detectors/events.py    # L2 detectors, IsolationForest OOS, event studies
│   ├── simulation/            # synthetic_lob.py (controlled shock vs. null control)
│   └── evaluation/            # predictive.py (walk-forward + NW HAC), plots.py
└── tests/                     # Offline pytest unit, invariant, HAC & detector suite
```

---

## 4. Installation & Reproduction

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"

python -m pytest --cov=microstructure --cov-report=term-missing -v
ruff check src tests scripts
python -m mypy --config-file pyproject.toml src tests scripts

python scripts/run_ofi_experiment.py
python scripts/run_public_lobster_study.py
```

### Public LOBSTER Data Attribution, Access & Independent Reproduction
- **Data Source & Attribution:** Empirical validation uses NASDAQ TotalView-ITCH 5-level sample data (`AAPL`, `2012-06-21`, `09:30:00`–`16:00:00 ET`) from **LOBSTER (Limit Order Book System)** ([lobsterdata.com](https://lobsterdata.com/); Huang & Polak, 2011).
- **No Redistribution / Exclusion Policy:** Raw LOBSTER CSV files are **not** included, tracked, or redistributed in this repository (`data/raw/` is strictly excluded via `.gitignore`). Use of LOBSTER data remains governed by LOBSTER's access and sample-data terms.
- **Independent Download:** To reproduce Experiment B using official files, download the complimentary 5-level `AAPL` (`2012-06-21`) sample directly from [https://lobsterdata.com/info/DataSamples.php](https://lobsterdata.com/info/DataSamples.php) and extract `AAPL_2012-06-21_34200000_57600000_message_5.csv` and `AAPL_2012-06-21_34200000_57600000_orderbook_5.csv` into `data/raw/lobster/` (for institutional/academic historical coverage beyond the free sample, LOBSTER requires registered account access). When these two files exist in `data/raw/lobster/`, `scripts/run_public_lobster_study.py` reads them directly without downloading; otherwise `download_lobster_sample()` retrieves the public `LOBSTER_SampleFile_AAPL_2012-06-21_5` CSVs from the cited Hugging Face educational mirror into gitignored `data/raw/lobster/` for local-only reproduction.

---

## 5. Experimental Results

### Experiment A — Synthetic L2 LOB Simulation (400 Buckets × 15 Events)
From [synthetic_ofi_summary.json](docs/synthetic_ofi_summary.json):

#### Scenario A: Controlled Shock Stream (`shock_strength=0.65`, `seed=42`)

| Horizon | Model | $R^2_{\text{OOS}}$ | IC | Hit Rate | HAC $t$ | RMSE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `h = 1` | **Level-1 OFI** | **`0.1351`** | **`0.3923`** | `65.97%` | `4.98` | `0.02269` |
| `h = 1` | Multi-Level OFI ($K=3$) | `0.1289` | `0.3920` | **`67.36%`** | `4.92` | `0.02277` |
| `h = 1` | Trade-Vol Baseline | `0.0721` | `0.3062` | `56.94%` | `3.76` | `0.02350` |
| `h = 3` | **Multi-Level OFI ($K=3$)** | **`0.0755`** | **`0.3434`** | **`66.01%`** | `3.51` | **`0.05218`** |
| `h = 3` | Trade-Vol Baseline | `0.0747` | `0.3308` | `62.75%` | `3.64` | `0.05221` |
| `h = 5` | **Multi-Level OFI ($K=3$)** | **`0.1080`** | **`0.3527`** | **`63.51%`** | `3.21` | **`0.07479`** |

![Controlled Order-Flow Shocks](docs/figures/ofi_controlled_shock.svg)

#### Scenario B: No-Shock Balanced Control (`shock_strength=0.0`, `seed=108`)

| Horizon | Model | $R^2_{\text{OOS}}$ | IC | Hit Rate | HAC $t$ | RMSE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `h = 1` | Level-1 OFI | `-0.0001` | `-0.0029` | `47.37%` | `-0.04` | `0.01429` |
| `h = 1` | Multi-Level OFI ($K=3$) | `-0.0182` | `-0.0065` | `48.87%` | `-0.09` | `0.01442` |
| `h = 1` | Trade-Vol Baseline | `-0.0009` | `-0.0183` | `44.36%` | `-0.23` | `0.01430` |

![No-Shock Balanced Control](docs/figures/ofi_no_shock_control.svg)

### Experiment B — Public LOBSTER `AAPL` (`2012-06-21`, Single Equity Trading Day)
From [public_lobster_summary.json](docs/public_lobster_summary.json) (5-fold purged/embargoed expanding walk-forward on first 49,999 morning events, `bucket_size=25`, `embargo=2`, $N \approx 999$ OOS buckets):
- **Processing Throughput:** `49,999` real ITCH events processed across CKS OFI, depth normalization, trade baseline, and all 4 L2 detectors in **`0.502s` (`99,561.1 events/sec`)**.

| Horizon | Model | $R^2_{\text{OOS}}$ | IC | Hit Rate | HAC $t$ | $p$-value |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `h = 1` | **Depth-Norm OFI ($K=3$)** | **`0.0312`** | **`0.1881`** | `57.35%` | **`6.33`** | `< 0.0001` |
| `h = 1` | Multi-Level OFI ($K=3$) | `0.0244` | `0.1644` | `58.36%` | `5.57` | `< 0.0001` |
| `h = 1` | Level-1 OFI | `0.0186` | `0.1508` | **`59.15%`** | `5.05` | `< 0.0001` |
| `h = 1` | Trade-Vol Baseline | `0.0162` | `0.1286` | `55.33%` | `3.85` | `0.0001` |
| `h = 3` | **Depth-Norm OFI ($K=3$)** | **`0.0341`** | **`0.1743`** | `56.98%` | **`4.91`** | `< 0.0001` |
| `h = 5` | **Depth-Norm OFI ($K=3$)** | **`0.0283`** | **`0.1482`** | `56.92%` | **`3.86`** | `0.0001` |

- **Intraday Regime Sensitivity (`AAPL 2012-06-21`, `h = 1` Walk-Forward $R^2_{\text{OOS}}$):**
  - Open (`0..50k`): Depth-Norm $K=3$ `0.0312` (`t=6.33`) vs. L1 `0.0186` (`t=5.05`) vs. Trade-Vol `0.0162` (`t=3.85`).
  - Midday (`100k..150k`): Depth-Norm $K=3$ `0.0240` (`t=4.41`) vs. L1 `0.0095` (`t=2.41`) vs. Trade-Vol `0.0158` (`t=3.19`).
  - Close (`250k..300k`): Depth-Norm $K=3$ `0.0376` (`t=6.95`) vs. L1 `0.0340` (`t=7.41`) vs. Trade-Vol `0.0170` (`t=8.12`).

- **Declustered & FDR-Controlled Post-Detection Event Studies (`h = 10` events post-trigger, `gap >= 10`):**
  - `large_trade_sweep` ($n_{\text{raw}}=3{,}309 \to n_{\text{dec}}=1{,}515$): signed mid `+$0.0202`, abs mid `$0.0312` vs `$0.0253` (declustered $t=6.70$, HAC $t=7.77$, BH $q < 10^{-10}$).
  - `touch_depletion` ($n_{\text{raw}}=6{,}757 \to n_{\text{dec}}=2{,}861$): abs mid `$0.0303` vs `$0.0249` ($t_{\text{dec}}=7.96$, HAC $t=10.64$, $q < 10^{-14}$), spread reverts `-$0.0165`.
  - `absorption_candidate` ($n_{\text{raw}}=1{,}293 \to n_{\text{dec}}=788$): signed continuation `+$0.0267`, abs mid `$0.0365` vs `$0.0254` ($t_{\text{dec}}=8.39$, HAC $t=8.82$, $q < 10^{-15}$), spread widens `+$0.0199`.
  - `passive_replenishment_candidate` ($n_{\text{raw}}=378 \to n_{\text{dec}}=245$): abs mid `$0.0352` vs `$0.0256` ($t_{\text{dec}}=3.82$, HAC $t=3.48$, BH $q = 0.0005$), spread widens `+$0.0441`.
- **Isolation Forest OOS:** Trained on first `999` buckets (`contamination=0.05`); flagged `34 / 1,000` held-out test buckets.

![Public LOBSTER AAPL Walk-Forward](docs/figures/ofi_public_lobster_aapl.svg)

---

## 6. Limitations & Future Directions

- **L2 vs. L3 Queue Reconstruction:** `LimitOrderBook` models aggregated price-level L2 snapshots, not individual order-ID queue priorities. True iceberg detection requires L3 MBO order tracking.
- **Single-Day Sample Equity Scope:** The public LOBSTER run covers 49,999 morning events on `AAPL` (`2012-06-21`). Cross-asset multi-day commodity/futures tick validation (when licensed CME/ICE MBP feeds are available) and Hawkes-process arrival modeling remain future work.
- **No Latency/Execution Cost Simulation:** Predictability $R^2_{\text{OOS}}$ measures mid-price movement before bid-ask crossing, queue slippage, and exchange fees.

## License

This project is licensed under the [MIT License](LICENSE).
