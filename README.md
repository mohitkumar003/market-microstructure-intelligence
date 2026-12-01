# Market Microstructure Intelligence

**Status:** Minimum Viable Research Demonstration (Deterministic L2 LOB + Exact Cont–Kukanov–Stoikov OFI + Held-Out Synthetic Experiment)

Quantitative research on limit order book (LOB) dynamics, event-level Order Flow Imbalance (OFI), and short-horizon mid-price predictability.

> [!NOTE]
> **Synthetic Simulation Only:** All results and charts currently reported in this repository come from a deterministic **synthetic Level-2 LOB simulation** comparing a controlled order-flow shock regime against a balanced no-shock control. They validate order-book invariants and OFI estimation math and **are not empirical findings from live exchange feeds**.

---

## Motivation & Research Questions

In electronic limit order books, passive queue additions and cancellations carry substantial supply/demand information before trades print. Evaluating only signed executed trades omits queue-building and liquidity-withdrawal dynamics inside the order book.

This project investigates three core questions in a clean, reproducible simulation environment:
- **Q1 (Book Invariants & Exact OFI):** Can a deterministic Level-2 LOB state engine enforce non-crossed book invariants and compute exact event-level **Cont, Kukanov & Stoikov (2014)** Level-1 and Multi-Level OFI across all price-level transitions?
- **Q2 (Incremental Predictive Value vs. Trade Baseline):** On a **strictly held-out chronological test period** (with target-overlap purging), do Level-1 OFI and Multi-Level OFI predict short-horizon mid-price changes ($\Delta M_{t \to t+h}$) better than a separate **Signed Trade-Volume Imbalance** baseline?
- **Q3 (No-Shock Falsification Control):** Under a symmetric balanced arrival/cancellation regime without directional shocks, does out-of-sample predictability collapse cleanly toward zero?

---

## Methodology

### 1. Deterministic L2 Limit Order Book (`src/microstructure/orderbook/lob.py`)
Maintains tick-aligned price levels (`_bids`, `_asks`), validates positive quantities and monotonic timestamps, rejects over-cancellations or trades missing `aggressor_side`, and enforces `best_bid < best_ask` after every event.

### 2. Event-Level Cont–Kukanov–Stoikov (2014) OFI (`src/microstructure/flow/ofi.py`)
At event transition $t-1 \to t$ and depth level $m \in \{1, \dots, K\}$:

$$e_t^{B,(m)} = \mathbb{I}(P_t^{B,(m)} \ge P_{t-1}^{B,(m)})\,q_t^{B,(m)} - \mathbb{I}(P_t^{B,(m)} \le P_{t-1}^{B,(m)})\,q_{t-1}^{B,(m)}$$

$$e_t^{A,(m)} = \mathbb{I}(P_t^{A,(m)} \le P_{t-1}^{A,(m)})\,q_t^{A,(m)} - \mathbb{I}(P_t^{A,(m)} \ge P_{t-1}^{A,(m)})\,q_{t-1}^{A,(m)}$$

$$\text{OFI}_t^{(m)} = e_t^{B,(m)} - e_t^{A,(m)}$$

Bucketed features sum consecutive event transitions over fixed 15-event windows.

### 3. Separate Trade-Volume Baseline (`src/microstructure/flow/baselines.py`)
Computes `Signed Trade-Volume Imbalance` ($+q_t$ for buyer-initiated trades, $-q_t$ for seller-initiated trades), ignoring quote additions and cancellations, to isolate the value of order-book queue updates.

### 4. Purged Held-Out Predictive Evaluation (`src/microstructure/evaluation/predictive.py`)
Uses a chronological 60%/40% split over 400 buckets, purging `h` overlapping buckets at the boundary so every training target $\Delta M_{b \to b+h}$ resolves strictly before the held-out test window. OLS coefficients are fitted only on training data and evaluated out-of-sample ($R^2_{\text{OOS}}$, Information Coefficient, directional hit rate, RMSE).

---

## How to Run

### Setup (Python 3.12)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

*(Note: On Windows hosts where Application Control blocks `mypyc` compiled extensions in `mypy`, reinstall pure-Python `mypy` via `python -m pip install --no-binary mypy --no-deps --force-reinstall mypy`.)*

### Run Offline Test Suite, Linter & Type Checker
```powershell
python -m pytest --cov=microstructure --cov-report=term-missing -v
ruff check src tests scripts
python -m mypy --config-file pyproject.toml src tests scripts
```

### Run Reproducible Synthetic OFI Experiment
```powershell
python scripts/run_ofi_experiment.py
```

---

## Reproducible Held-Out Synthetic Results (400 Buckets × 15 Events)

Generated deterministically by `scripts/run_ofi_experiment.py` (saved to [synthetic_ofi_summary.json](docs/synthetic_ofi_summary.json)):

### Scenario A: Controlled Order-Flow Shocks (`shock_strength=0.65`, `seed=42`)

| Horizon | Model | Held-Out $R^2_{\text{OOS}}$ | Held-Out IC | Directional Hit Rate | RMSE |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `h = 1` | **Level-1 OFI** | **`0.1351`** | **`0.3923`** | `65.97%` | `0.02269` |
| `h = 1` | **Multi-Level OFI ($K=3$)** | `0.1289` | `0.3920` | **`67.36%`** | `0.02277` |
| `h = 1` | Signed Trade-Volume Baseline | `0.0721` | `0.3062` | `56.94%` | `0.02350` |
| `h = 3` | Level-1 OFI | `0.0666` | `0.3359` | `64.71%` | `0.05243` |
| `h = 3` | **Multi-Level OFI ($K=3$)** | **`0.0755`** | **`0.3434`** | **`66.01%`** | **`0.05218`** |
| `h = 3` | Signed Trade-Volume Baseline | `0.0747` | `0.3308` | `62.75%` | `0.05221` |
| `h = 5` | Level-1 OFI | `0.1048` | `0.3484` | `63.51%` | `0.07492` |
| `h = 5` | **Multi-Level OFI ($K=3$)** | **`0.1080`** | **`0.3527`** | **`63.51%`** | **`0.07479`** |
| `h = 5` | Signed Trade-Volume Baseline | `0.1018` | `0.3416` | `61.49%` | `0.07505` |

![Controlled Order-Flow Shocks](docs/figures/ofi_controlled_shock.svg)

### Scenario B: No-Shock Balanced Control (`shock_strength=0.0`, `seed=108`)

| Horizon | Model | Held-Out $R^2_{\text{OOS}}$ | Held-Out IC | Directional Hit Rate | RMSE |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `h = 1` | Level-1 OFI | `-0.0001` | `-0.0029` | `47.37%` | `0.01429` |
| `h = 1` | Multi-Level OFI ($K=3$) | `-0.0182` | `-0.0065` | `48.87%` | `0.01442` |
| `h = 1` | Signed Trade-Volume Baseline | `-0.0009` | `-0.0183` | `44.36%` | `0.01430` |
| `h = 3` | Level-1 OFI | `-0.0030` | `-0.0093` | `38.10%` | `0.02376` |
| `h = 3` | Multi-Level OFI ($K=3$) | `-0.0098` | `-0.0221` | `39.46%` | `0.02384` |
| `h = 3` | Signed Trade-Volume Baseline | `-0.0070` | `0.0043` | `41.50%` | `0.02381` |
| `h = 5` | Level-1 OFI | `0.0036` | `0.0996` | `45.07%` | `0.03065` |
| `h = 5` | Multi-Level OFI ($K=3$) | `-0.0018` | `0.0236` | `45.07%` | `0.03073` |
| `h = 5` | Signed Trade-Volume Baseline | `-0.0024` | `0.0077` | `45.07%` | `0.03074` |

![No-Shock Balanced Control](docs/figures/ofi_no_shock_control.svg)

---

## Repository Structure

```text
market-microstructure-intelligence/
├── README.md
├── LICENSE
├── .gitignore
├── pyproject.toml
├── configs/                 # Reserved for instrument & detector configs
├── data/
│   ├── README.md
│   └── synthetic/           # Reserved for synthetic fixtures
├── docs/
│   └── figures/             # Reproducible SVG plots from synthetic experiments
├── notebooks/               # Reserved for read-only empirical notebooks
├── scripts/                 # Runnable experiment entry points
├── src/
│   └── microstructure/
│       ├── orderbook/       # lob.py (L2 LimitOrderBook & invariants)
│       ├── flow/            # ofi.py (exact CKS OFI), baselines.py (signed trade volume)
│       ├── simulation/      # synthetic_lob.py (controlled-shock & balanced LOB streams)
│       └── evaluation/      # predictive.py (purged held-out OOS), plots.py (SVG charts)
└── tests/                   # Offline pytest unit & invariant tests
```

---

## Limitations & Planned Future Work

- **Synthetic Data Only:** No exchange MBO/MBP data has been downloaded or evaluated; live market microstructure exhibits non-stationary liquidity, tick-size regimes, implied spreads, and latency dynamics absent from a stylized simulator.
- **Unimplemented Planned Modules:** Volume-clock **VPIN**, MBO hidden-liquidity/iceberg replenishment estimation, scheduled execution footprint detection, L2 liquidity-shock diagnostics, and Hawkes-process arrival baselines remain future milestones.

---

## Data & Reproducibility Policy

- **No commercial market data files, private execution logs, employer references, or API credentials are committed.**
- All `data/raw/`, `data/processed/`, `.env`, and binary tick files are excluded via `.gitignore`.

## License

This project is licensed under the [MIT License](LICENSE).
