# Market Microstructure Intelligence

**Status:** Research Design & Repository Initialization (Pre-Implementation)

Quantitative research on market microstructure, order flow, liquidity dynamics, and unusual trading activity detection in electronic futures markets.

---

## Project Description

This repository is an independent, clean-room empirical research framework investigating limit order book (LOB) dynamics, order flow toxicity, hidden liquidity replenishment, and algorithmic execution footprints using granular Level-2 (Market-by-Price) and Level-3 (Market-by-Order) futures data.

All estimators and anomaly detectors are derived from academic market-microstructure literature and evaluated strictly with causal baselines, diurnal seasonality normalization, and synthetic planted-anomaly benchmarks.

---

## Core Research Objectives

1. **Order-Book Reconstruction & Invariants:** Reconstruct deterministic Level-1/Level-2 order book states from Market-by-Order (MBO) and Market-by-Price (MBP) event streams with strict timestamp ordering and crossed-book validation.
2. **Order Flow & Toxicity Modeling:** Implement multi-level **Order Flow Imbalance (OFI)** (Cont, Kukanov & Stoikov, 2014), trade-signed **Volume Delta**, and volume-clock **VPIN** (Easley, López de Prado & O'Hara, 2012), benchmarking their out-of-sample predictive power over short horizons (1s–60s).
3. **Hidden Liquidity & Execution Footprinting:** Develop statistical detectors for order-book replenishment (iceberg behavior) and scheduled execution footprints (e.g., TWAP slicing) tested against diurnal volume curves and randomized Poisson/Hawkes arrival null models.
4. **Liquidity Shocks & Quoting-Grid Diagnostics:** Measure sudden total-book depth withdrawals, price-level liquidity deltas, and uniform multi-level quoting grids alongside cancellation-to-fill ratios to study short-horizon volatility and spread expansion.
5. **Causal Event Studies & Synthetic Validation:** Evaluate detectors using both a synthetic LOB simulator with known ground-truth anomalies (precision/recall) and causal empirical event studies (forward mid-price drift, spread widening, and realized volatility impulse responses).

---

## Planned Repository Structure

```text
market-microstructure-intelligence/
├── README.md
├── LICENSE
├── .gitignore
├── configs/                 # Instrument tick metadata, session windows, detector configs
├── data/                    # Gitignored local MBO/MBP sample cache + synthetic test fixtures
├── docs/                    # Microstructure methodology notes and references
├── notebooks/               # Read-only empirical diagnostic reports
├── src/
│   ├── data/                # MBO/MBP stream ingestion, aggressor side & session alignment
│   ├── orderbook/           # Deterministic L2/L3 book state tracker and spread/depth metrics
│   ├── flow/                # Multi-level OFI, VPIN, volume delta, inside-spread sweep metrics
│   ├── detectors/           # Clean-room iceberg, TWAP footprint, liquidity shock & grid models
│   ├── simulation/          # Synthetic LOB & planted-anomaly benchmark generator
│   └── evaluation/          # Causal event studies, impulse responses, precision/recall, IC
└── tests/                   # Exact LOB invariant, OFI math, and zero-leakage unit tests
```

---

## Data & Reproducibility Policy

- **No commercial market data files, private execution logs, or API credentials are committed to this repository.**
- All `data/raw/`, `data/processed/`, `.env`, and binary tick files are excluded via `.gitignore`.
- Implementation will begin following final review of the research specification.

---

## License

This project is licensed under the [MIT License](LICENSE).
