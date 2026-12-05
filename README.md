# Market Microstructure Intelligence

[![CI](https://github.com/mohitkumar003/market-microstructure-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/mohitkumar003/market-microstructure-intelligence/actions/workflows/ci.yml)

**Status:** Research Framework (Level-2 LOB Engine, Exact & Depth-Normalized CKS OFI, Event-Time & Clock-Time Purged Walk-Forward, Newey–West HAC Inference, Exploratory L2/Hidden Event Studies & Feasibility Analysis)

Quantitative research on Level-2 limit order book (LOB) dynamics, Cont–Kukanov–Stoikov Order Flow Imbalance (OFI), trade-direction inference, visible vs. hidden execution separation, and short-horizon out-of-sample mid-price predictability.

> [!IMPORTANT]
> **Synthetic vs. Public Exchange Data & Scope Boundary:**
> - **Synthetic Experiment (`run_ofi_experiment.py`):** Evaluates order-book invariants and OFI predictability on controlled AR(1) order-flow shock streams vs. symmetric no-shock falsification controls. High synthetic $R^2_{\text{OOS}}$ demonstrates estimator and purge correctness rather than real-market alpha.
> - **Public Exchange Study (`run_public_lobster_study.py`):** Empirical walk-forward, clock-time (`1s`/`5s`/`10s`), Newey–West HAC, declustered/BH-FDR exploratory event studies, and execution-feasibility checks on a **single equity trading day** (**LOBSTER `AAPL` `2012-06-21`, 5-level sample; `50,000` morning rows $\to$ `49,999` aligned events and `301,587` full-day rows $\to$ `301,586` aligned events**) — this is **not** multi-asset, multi-day, or futures validation, and does **not** establish profitable trading alpha.

---

## 1. Research Problem & Motivation

Top-of-book trades alone miss passive limit additions and cancellations that alter queue depth ahead of price moves. Studying order-book imbalance, liquidity depletion, and hidden midpoint flow requires:
1. Enforcing strict L2 order-book invariants and separating **visible executions** (`LOBSTER Type 4`) from **hidden/undisplayed executions** (`LOBSTER Type 5`, which match primarily inside the spread without depleting visible L2 quotes).
2. Comparing exact L1 OFI and causal depth-normalized Multi-Level OFI against signed trade-volume baselines (plus Lee–Ready / tick-rule inference when aggressor tags are absent) across **both event-count buckets and wall-clock time (`ts_ns`)**.
3. Preventing target-overlap leakage and inflated $t$-statistics via purged/embargoed walk-forward splits, Newey–West HAC standard errors, symmetric non-overlapping event-study backgrounds, and separate directional vs. volatility inference with full-family Benjamini–Hochberg FDR control.
4. Checking whether statistical mid-price predictability survives execution delay and prevailing spread width before claiming economic viability.

---

## 2. Methodology & Capability Boundaries

### A. Level-2 Limit Order Book (`src/microstructure/orderbook/lob.py`)
`LimitOrderBook` tracks tick-aligned aggregated price-level depth (`_bids`, `_asks`), explicitly scoped as an **L2 aggregated book** (not Level-3 order-ID queue priority). It validates positive finite prices/quantities, monotonic `ts_ns`, coherent `TRADE` side vs. `aggressor_side`, and explicit `is_hidden` flags (preserving visible L2 depth unchanged on hidden midpoint trades).

### B. Event-Time & Clock-Time OFI (`src/microstructure/flow/ofi.py`, `baselines.py`)
- **Exact CKS (2014) OFI:** Computes per-transition bid/ask order-flow imbalance $e_t^{B,(m)} - e_t^{A,(m)}$ across levels $m \in \{1, \dots, K\}$.
- **Causal Depth Normalization (`ofi_norm_k3`):** Following Xu, Gould & Howison (2019), bucketed OFI is divided strictly by within-bucket mean top-$K$ resting depth (zero future leakage).
- **Event-Count vs. Clock-Time Sampling:** Supports fixed event-count buckets (`aggregate_ofi_buckets`, `bucket_size=25`) and genuine wall-clock buckets via nanosecond timestamps (`aggregate_ofi_time_buckets`, `1s`, `5s`, `10s`, carrying forward prior state on empty seconds with zero look-ahead).
- **Trade Classification:** `classify_trade_direction` prioritizes explicit `aggressor_side`, falling back to **Lee–Ready (1991)** midpoint test and **tick-rule** inference; `compute_signed_trade_volume_imbalance` and `compute_signed_trade_volume_time_buckets` support `include_hidden` toggling.

### C. Purged Walk-Forward, Newey–West HAC & Feasibility (`src/microstructure/evaluation/predictive.py`)
- **Purging & Embargo:** Every training target resolves strictly prior to `test_start` (`train_end = test_start - horizon - delay - embargo`).
- **Newey–West (1987) HAC:** Evaluates OOS calibration regression $y_{\text{test}} = c_0 + c_1 \hat{y}_{\text{test}} + \varepsilon_t$ with Bartlett-kernel HAC lags ($\ge h$) and SVD covariance stabilization.
- **Exploratory Execution Feasibility (`evaluate_execution_feasibility`):** Translates OOS forecasts and **gross realized mid-price movements** into ticks (`$0.01`) vs. prevailing spread/half-spread across causal training-quantile signal tiers and delay offsets (`delay = 0, 1, 2` buckets). Delayed estimates fit delay-specific OLS regressions ($\text{OFI}_t \to \text{mid}_{t+\text{delay}+h} - \text{mid}_{t+\text{delay}}$) and evaluate spread at **assumed execution time $t + \text{delay}$**. Explicitly **not** a fill or PnL simulator.

### D. L2 Rule Candidates, Hidden Execution Tracking & Event Studies (`src/microstructure/detectors/events.py`)
1. `large_trade_vs_median`: Visible `TRADE` (`is_hidden=False`) with `qty >= 2.5x` trailing 50 visible trade median (trade-size outlier relative to recent prints).
2. `touch_consuming_trade`: Visible `TRADE` (`is_hidden=False`) with `qty >= 70%` of displayed pre-trade L1 touch depth (separated from `large_trade_vs_median` because routine `100`-share fills frequently clear `100`-share L1 depth in 2012 `AAPL`).
3. `touch_depletion`: Single-event L1 touch size drops $\ge 60\%$ or best touch price retreats.
4. `large_partial_touch_consumption`: Visible touch execution (`is_hidden=False`, executed at prevailing visible L1 price) with `qty >= 65%` of L1 resting depth where residual visible size (`post_q > 0`) remains at that touch price. *(Measures near-exhaustion aggressive trades rather than passive liquidity absorption.)*
5. `passive_replenishment_candidate`: Same-side `ADD` at the traded price within 5 events reloading $\ge 50\%$ of a recent visible touch trade. *(L2 candidate only—**not** iceberg detection without L3 order IDs.)*
6. `hidden_execution` / `hidden_inside_spread`: Preserves LOBSTER Type 5 hidden fills separately without contaminating visible L1/L2 detectors.
7. `fit_predict_isolation_forest`: `StandardScaler` + `IsolationForest` fitted strictly on training buckets and scored out-of-sample.

**Exploratory Event-Study Inference:** Every detector event study is labeled **`exploratory`**. Post-event targets (`snapshots[i+1+h] - snapshots[i+1]`) use horizon-gap declustering (`gap >= h`), **strictly `disjoint` background selection** (excluding any baseline window whose $[j, j+h]$ interval overlaps any triggered event's $[i, i+h]$ horizon, while preserving `non_overlapping` and `all_non_event` baselines separately for comparison), **separate** 1-sample $t$-tests + **Bartlett-kernel Newey–West HAC** tests using survival-function tail probabilities (`2 * norm.sf(|t|)`) for directional signed moves, Welch $t$ + full-stream NW-HAC tests for volatility (`|Δmid|`), Welch $t$-tests for spread change (`Δspread`), and **joint Benjamini–Hochberg FDR $q$-values across all `3 * m` reported hypotheses** (`max(t_p, hac_p)` for signed and volatility tests plus spread $p$).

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
│   ├── data/lobster.py        # Public LOBSTER Type 4 vs Type 5 ITCH sample parser
│   ├── orderbook/lob.py       # Level-2 deterministic LOB state engine
│   ├── flow/                  # ofi.py (CKS, depth-norm & clock-time OFI), baselines.py
│   ├── detectors/events.py    # L2/hidden candidates, IsolationForest OOS, event studies
│   ├── simulation/            # synthetic_lob.py (controlled shock vs. null control)
│   └── evaluation/            # predictive.py (walk-forward, NW HAC, feasibility), plots.py
└── tests/                     # Offline pytest unit, Type 4/5, clock-time, HAC & detector suite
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
- **Independent Download:** To reproduce Experiment B using official files, download the complimentary 5-level `AAPL` (`2012-06-21`) sample directly from [https://lobsterdata.com/info/DataSamples.php](https://lobsterdata.com/info/DataSamples.php) and extract `AAPL_2012-06-21_34200000_57600000_message_5.csv` and `AAPL_2012-06-21_34200000_57600000_orderbook_5.csv` into `data/raw/lobster/`. When these files exist locally, `scripts/run_public_lobster_study.py` reads them directly without downloading; otherwise `download_lobster_sample()` retrieves the public `LOBSTER_SampleFile_AAPL_2012-06-21_5` CSVs from the cited Hugging Face educational mirror into gitignored `data/raw/lobster/` for local-only reproduction.

---

## 5. Experimental Results

### Experiment A — Synthetic L2 LOB Simulation (400 Buckets × 15 Events)
From [synthetic_ofi_summary.json](docs/synthetic_ofi_summary.json):

| Scenario | Horizon | Model | $R^2_{\text{OOS}}$ | IC | Hit Rate | HAC $t$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Controlled Shock** (`0.65`) | `h = 1` | **Level-1 OFI** | **`0.1351`** | **`0.3923`** | `65.97%` | `4.98` |
| **Controlled Shock** (`0.65`) | `h = 1` | Multi-Level OFI ($K=3$) | `0.1289` | `0.3920` | **`67.36%`** | `4.92` |
| **Controlled Shock** (`0.65`) | `h = 1` | Trade-Vol Baseline | `0.0721` | `0.3062` | `56.94%` | `3.76` |
| **Controlled Shock** (`0.65`) | `h = 3` | **Multi-Level OFI ($K=3$)** | **`0.0755`** | **`0.3434`** | **`66.01%`** | `3.51` |
| **Controlled Shock** (`0.65`) | `h = 5` | **Multi-Level OFI ($K=3$)** | **`0.1080`** | **`0.3527`** | **`63.51%`** | `3.21` |
| **No-Shock Control** (`0.0`) | `h = 1` | Level-1 / $K=3$ / Trade-Vol | `-0.0001` / `-0.0182` / `-0.0009` | `-0.003`..`-0.018` | `44.4%–48.9%` | `-0.04`..`-0.23` |

![Controlled Order-Flow Shocks](docs/figures/ofi_controlled_shock.svg)
![No-Shock Balanced Control](docs/figures/ofi_no_shock_control.svg)

---

### Experiment B — Public LOBSTER `AAPL` (`2012-06-21`, Single Equity Trading Day)
From [public_lobster_summary.json](docs/public_lobster_summary.json):

- **LOBSTER $N \to N-1$ Row-to-Event Convention:** Each LOBSTER `orderbook` row $i$ records the book state *after* message $i$. `load_lobster_csv_pair` reserves row `0` as the initial pre-event `BookSnapshot` (`snapshots[0]`) and aligns remaining messages `1..N-1` (`events[k]` transitions `snapshots[k]` $\to$ `snapshots[k+1]`). Hence `50,000` morning rows yield `49,999` events, and `301,587` full-day rows yield `301,586` events.

#### 1. Granular Pipeline Benchmark (`49,999` morning events; `50,000` synthetic L2 replay)
*(Note: Representative single-run measurements on this workstation from [public_lobster_summary.json](docs/public_lobster_summary.json); exact timings are **machine- and run-dependent**, not guaranteed throughput benchmarks. Pre-parsed feature/detector loops are separated from CSV parsing, L2 book maintenance, and end-to-end execution.)*

| Pipeline Stage | Events | Observed Elapsed (s) | Observed Rate (events/sec) |
| :--- | ---: | ---: | ---: |
| CSV parsing & object creation (`load_lobster_csv_pair`) | `49,999` | `1.1531` | `43,360.5` |
| L2 book replay (`LimitOrderBook.apply` synthetic) | `50,000` | `3.7689` | `13,266.6` |
| Pre-parsed feature computation (OFI + TVI) | `49,999` | `0.4263` | `117,289.7` |
| Pre-parsed L2/hidden detector pass | `49,999` | `0.1309` | `381,869.4` |
| **End-to-end (`load + features + detectors + walk-forward`)** | **`49,999`** | **`1.7497`** | **`28,575.2`** |

#### 2. Event-Count Walk-Forward (`0..50k`, `bucket_size=25`, `embargo=2`) & Full-Day Intraday Regimes

| Horizon | Model | $R^2_{\text{OOS}}$ | IC | Hit Rate | HAC $t$ | $p$-value |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `h = 1` | **Depth-Norm OFI ($K=3$)** | **`0.0312`** | **`0.1881`** | `57.35%` | **`6.33`** | `< 0.0001` |
| `h = 1` | Multi-Level OFI ($K=3$) | `0.0244` | `0.1644` | `58.36%` | `5.57` | `< 0.0001` |
| `h = 1` | Level-1 OFI | `0.0186` | `0.1508` | **`59.15%`** | `5.05` | `< 0.0001` |
| `h = 1` | Trade-Vol Baseline | `0.0162` | `0.1286` | `55.33%` | `3.85` | `0.0001` |
| `h = 3` | **Depth-Norm OFI ($K=3$)** | **`0.0341`** | **`0.1743`** | `56.98%` | **`4.91`** | `< 0.0001` |
| `h = 5` | **Depth-Norm OFI ($K=3$)** | **`0.0283`** | **`0.1482`** | `56.92%` | **`3.86`** | `0.0001` |

- **All 6 Full-Day Intraday Slices (`h = 1` $R^2_{\text{OOS}}$):**
  - Open (`0..50k`): `ofi_norm_k3` `0.0312` (`t=6.33`) > `ofi_l1` `0.0186` > `tv` `0.0162`.
  - Mid-Morning (`50k..100k`): `tv` **`0.0478`** (`t=8.37`) > `ofi_l1` `0.0228` > `ofi_norm_k3` `0.0205` (`t=4.50`) — *trade volume dominates in this window*.
  - Midday (`100k..150k`): `ofi_norm_k3` `0.0240` (`t=4.41`) > `tv` `0.0158` > `ofi_l1` `0.0095`.
  - Afternoon (`150k..200k`): `ofi_norm_k3` `0.0353` (`t=6.29`) > `ofi_l1` `0.0290` > `tv` `0.0276`.
  - Late (`200k..250k`): `ofi_norm_k3` **`0.0685`** (`t=9.49`) > `tv` `0.0377` vs. raw `ofi_l1` `-0.0133`.
  - Close (`250k..300k`): `ofi_norm_k3` `0.0376` (`t=6.95`) > `ofi_l1` `0.0340` > `tv` `0.0170`.

![Public LOBSTER AAPL Walk-Forward](docs/figures/ofi_public_lobster_aapl.svg)

#### 3. Full-Day Clock-Time Buckets via `ts_ns` (`301,586` Events, `23,400` Seconds)
Event-count buckets sample activity speed (`25` events span milliseconds at open vs. multiple seconds midday), whereas wall-clock buckets measure signal persistence over fixed calendar time:

| Clock Bucket | Horizon | `ofi_norm_k3` $R^2_{\text{OOS}}$ (HAC $t$) | `ofi_l1` $R^2_{\text{OOS}}$ (HAC $t$) | Trade-Vol $R^2_{\text{OOS}}$ (HAC $t$) |
| :---: | :---: | :---: | :---: | :---: |
| **`1.0s`** (`23,400` buckets) | `h = 1` | **`0.0088`** (`6.79`) | `0.0065` (`5.47`) | `0.0055` (`5.21`) |
| **`1.0s`** (`23,400` buckets) | `h = 3` | `0.0032` (`2.98`) | `0.0044` (`2.77`) | **`0.0051`** (`2.84`) |
| **`1.0s`** (`23,400` buckets) | `h = 5` | `0.0012` (`2.89`) | **`0.0040`** (`2.73`) | `0.0039` (`2.52`) |
| **`5.0s`** (`4,680` buckets) | `h = 1` | `-0.0014` (`1.42`) | `0.0046` (`1.55`) | `0.0034` (`1.23`) |
| **`5.0s`** (`4,680` buckets) | `h = 3` | `-0.0020` (`-0.22`) | `-0.0021` (`0.11`) | `-0.0029` (`-0.98`) |
| **`10.0s`** (`2,340` buckets) | `h = 1` | `-0.0059` (`-1.08`) | `-0.0068` (`-0.59`) | `-0.0064` (`-2.09`) |

*Takeaway:* Predictability is genuine around the **~1-second** horizon and **decays completely by `5s–10s`**, confirming short-lived queue-pressure dynamics rather than persistent multi-second alpha.

#### 4. Exploratory Event Studies (`0..50k`, Strictly Disjoint Background, Full-Family BH-FDR)
Separating LOBSTER Type 4 visible executions (`3,375`) from Type 5 hidden executions (`1,871`, of which `1,870` sit strictly inside BBO) isolates `283` visible `large_partial_touch_consumption` events and preserves hidden inside-spread flow separately. All detector studies are **exploratory** (`background_mode="disjoint"` excludes any baseline horizon overlapping triggered event windows; joint BH-FDR spans `36` tests across `6` detectors × `2` horizons × `3` endpoints; `h = 10` shown below):

| Detector (`h = 10`, `exploratory`) | $n_{\text{raw}} \to n_{\text{dec}}$ | Signed $\Delta M$ ($t_{\text{1s}}$ / $t_{\text{HAC}}$, FDR $q$) | $|\Delta M|$ vs. Disjoint Bg ($t_{\text{dec}}$, HAC $t$, FDR $q$) | $\Delta\text{Spread}$ ($t$, FDR $q$) |
| :--- | :---: | :---: | :---: | :---: |
| `large_trade_vs_median` ($\ge 2.5\times$) | `370 -> 261` | **`+$0.0229`** (`7.95` / `6.84`, `q=2.0e-11`) | `$0.0335` vs `$0.0243` (`3.69`, `3.11`, `q=2.3e-3`) | `+$0.0078` (`1.96`, `q=0.055`) |
| `touch_consuming_trade` ($\ge 70\%\text{ L1}$) | `2,179 -> 1,245` | **`+$0.0194`** (`16.61` / `15.45`, `q=9.0e-53`) | `$0.0309` vs `$0.0194` (`10.61`, `5.79`, `q=1.3e-8`) | `-$0.0012` (`4.83`, `q=2.3e-6`) |
| `touch_depletion` | `6,757 -> 2,861` | `-$0.0037` (`-4.24` / `-3.33`, `q=1.1e-3`) | `$0.0303` vs `$0.0094` (`23.44`, `10.64`, `q=8.6e-26`) | `-$0.0165` (`2.37`, `q=0.021`) |
| `large_partial_touch_consumption` | `283 -> 254` | **`+$0.0429`** (`15.67` / `12.37`, `q=2.9e-34`) | `$0.0457` vs `$0.0247` (`8.08`, `8.29`, `q=7.1e-14`) | `+$0.0389` (`7.97`, `q=1.2e-13`) |
| `passive_replenishment_candidate` | `332 -> 214` | **`-$0.0221`** (`-6.83` / `-6.38`, `q=3.8e-10`) | `$0.0354` vs `$0.0255` (`3.71`, `3.43`, `q=8.0e-4`) | `+$0.0459` (`8.03`, `q=1.4e-13`) |
| `hidden_inside_spread` (Type 5) | `1,870 -> 959` | `+$0.0178` (`12.38` / `11.45`, `q=1.4e-29`) | `$0.0316` vs `$0.0237` (`6.22`, `7.38`, `q=1.3e-9`) | `+$0.0089` (`4.61`, `q=6.4e-6`) |

- **Large-Trade Threshold Sensitivity (`0..50k`, `h=10`, out of `3,375` visible Type 4 trades):**
  - `trade_size_vs_median` (`1.5x` $\to$ `4.0x`): `22.9%` (`774`, `+$0.0206`, `t=7.94`), `16.8%` (`566`, `+$0.0218`, `t=8.03`), `11.0%` (`370`, `+$0.0229`, `t=6.84`), `8.3%` (`280`, `+$0.0223`, `t=6.02`), `4.7%` (`159`, `+$0.0243`, `t=6.38`).
  - `touch_liquidity_fraction` (`0.50` $\to$ `1.00`): `73.2%` (`2,471`, `+$0.0228`, `t=17.10`), `64.6%` (`2,179`, `+$0.0194`, `t=15.45`), `60.2%` (`2,031`, `+$0.0178`, `t=14.37`), `57.7%` (`1,948`, `+$0.0171`, `t=13.64`).
  - *Takeaway:* Separating trade-size outliers (`11.0%` at `2.5x`) from touch-liquidity consumption (`64.6%` at `0.70x`) prevents routine `100`-share fills on `100`-share L1 depth from being mislabeled as trade-size outliers.
- **Behavioral Interpretation:** `passive_replenishment_candidate` and `touch_depletion` exhibit **negative** signed returns (`-$0.0221` and `-$0.0037` at `h=10`) even after signed-return HAC adjustment (`t=-6.38` and `-3.33`) because passive bid/ask reloaders in `AAPL` are frequently run over by order-flow cascades (`passive_replenishment` widens spread `+$0.0459`), whereas `large_partial_touch_consumption` (`Type 4`, consuming `65%–99.9%` of L1 without exhausting it) reflects aggressive continuation (`+$0.0429` with `+$0.0389` spread widening).
- **Baseline Construction Sensitivity (`disjoint` vs. `non_overlapping` vs. `all_non_event`):** Under `non_overlapping` (which declusters baseline windows from each other without blocking triggered event overlap) and `all_non_event`, quiet baselines absorb triggered volatility spikes (`touch_depletion` `h=10` `n_bg`: `739` disjoint `$0.0094` `t=23.44` vs. `4,925` non-overlapping `$0.0254` `t=6.22` vs. `43,232` all non-event `$0.0249` `t=7.96`). Both baselines remain preserved in [public_lobster_summary.json](docs/public_lobster_summary.json).
- **Isolation Forest OOS:** Trained strictly on first `999` buckets (`contamination=0.05`); flagged `34 / 1,000` held-out test buckets.

#### 5. Exploratory Execution-Feasibility Check (`ofi_norm_k3`, `0..50k`, `tick = $0.01`)
Not a fill or PnL simulator—compares causal training-quantile signal tiers in ticks against prevailing `AAPL` spread (`~18.8–20.5` ticks; half-spread `~9.4–10.2` ticks). Delayed estimates (`delay > 0`) fit **delay-specific OLS regressions** (`OFI[t] -> mid[t+delay+h] - mid[t+delay]`) and pair them with **execution-time `t + delay` spreads**:

| Horizon | Delay (buckets) | Signal Tier | $N$ | Forecast $|\hat{y}|$ (ticks) | Gross Realized Signed $\Delta M$ (ticks) | Hit Rate | Execution-Time Half-Spread (ticks) |
| :---: | :---: | :--- | ---: | :---: | :---: | :---: | :---: |
| `h = 1` | `0` | `all_100pct` | `999` | `0.43` | `+0.74` | `57.35%` | `9.40` |
| `h = 1` | `0` | `top_10pct` | `111` | `1.26` | **`+1.81`** | **`69.70%`** | `9.50` |
| `h = 1` | `1` | `top_10pct` | `81` | `1.67` | `+0.72` | `63.38%` | `9.80` |
| `h = 1` | `2` | `top_10pct` | `115` | `1.26` | `+0.57` | `57.58%` | `9.83` |
| `h = 3` | `0` | `all_100pct` | `997` | `1.13` | `+1.43` | `56.98%` | `9.41` |
| `h = 3` | `0` | `top_5pct` | `60` | `4.18` | **`+3.66`** | **`75.86%`** | `10.16` |
| `h = 5` | `0` | `top_5pct` | `59` | `5.14` | `+3.49` | `64.91%` | `10.07` |

*Economic Takeaway:* **Gross realized mid-price movements** scale cleanly with signal strength (`+0.74` $\to$ `+3.66` ticks, up to `75.86%` hit rate) and decay rapidly under a 1-bucket delay (`+1.81` $\to$ `+0.72` ticks), yet remain well below the `~9.4–10.2`-tick half-spread of pre-split 2012 `AAPL`. These are **gross mid-price diagnostics, not net trading returns**; monetizing such a signal would require passive quote placement, queue-priority modeling, and adverse-selection control.

---

## 6. Verification Scope, Known Limitations & What Is Not Implemented

- **Implemented & Unit-Tested (`26` tests):** Deterministic L2 book state + `is_hidden` handling, LOBSTER Type 4 vs. Type 5 mapping with non-shifting `UNSUPPORTED` tagging for Type 6/7 or invalid rows, CKS + depth-normalized + `ts_ns` clock-time OFI, Lee–Ready/tick trade classification, purged/embargoed walk-forward + Newey–West HAC (`2 * norm.sf`), execution-time (`t + delay`) feasibility tick breakdowns, strictly disjoint/BH-FDR event studies with signed-return HAC, separated `large_trade_vs_median` / `touch_consuming_trade` / `large_partial_touch_consumption` + threshold sensitivity, and train-only `IsolationForest`.
- **Empirically Validated (Narrow Single-Day Scope):** Short-horizon (`h=1..3` event buckets / `1s` clock buckets) mid-price predictability of depth-normalized OFI across `AAPL` `2012-06-21`, alongside intraday regime dependence (`tv` outperforms in `50k..100k`) and `5s–10s` clock-time decay.
- **Exploratory Findings Only:** All 6 detector event studies, threshold sensitivity, and the execution-feasibility gross-tick comparison.
- **Parser Scope Note (Type 6 / Type 7 Messages & L2 vs. 5-Level Data):** `load_lobster_csv_pair` preserves original row indices by tagging unsupported messages (Type `6` auction crosses, Type `7` trading halts) or invalid rows as `action="UNSUPPORTED"` (emitting `0.0` OFI when `events` are passed and skipping detector triggers without shifting subsequent `(pre, post)` snapshot pairs). Note also that `LimitOrderBook` is validated on full-depth synthetic L2 streams, whereas the `AAPL` LOBSTER study reads the exchange's 5-level `orderbook_5.csv` directly because 5-level truncation omits deeper resting quotes. `AAPL` `2012-06-21` contains zero Type `6`/`7` rows (`301,587 / 301,587` are Types `1–5`).
- **Explicitly NOT Implemented:** Real-time streaming/socket ingestion, stateful live alert lifecycle (open/update/cooldown/reset), L3 `order_id` queue reconstruction or true iceberg/layering attribution, passive fill/queue simulation, multi-instrument strategy spreads, or OHLC/ATR/OI/circuit-limit/TWAP/VAP monitoring.

## License

This project is licensed under the [MIT License](LICENSE).
