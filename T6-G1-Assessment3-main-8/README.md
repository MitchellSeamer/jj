# FINM3406 Assessment 3 – Risk & Derivatives Modelling Platform

A prototype risk and derivatives modelling platform for a graduate trading/risk desk at an investment bank.

The platform builds a zero-coupon yield curve from RBA government bond data, prices a range of equity options over two ASX-listed underlyings (Santos and Woodside), and computes portfolio-level risk metrics including Value at Risk, Expected Shortfall, maximum drawdown, and scenario P&L.

---

## Installation

Requires Python 3.10+. Install dependencies with:

```bash
pip install numpy pandas scipy matplotlib
```

No other packages are required.

---

## Running the analysis

Open and run the main notebook from the project root:

```bash
jupyter notebook notebooks/trading_desk_analysis.ipynb
```

Run all cells top-to-bottom from a fresh kernel (`Kernel → Restart & Run All`).

---

## Module overview

| Module | Description |
|---|---|
| `src/yieldcurve.py` | `YieldCurve` class — linear-interpolated zero-coupon term structure and discount factors from RBA government bond yields. |
| `src/derivatives.py` | `Derivative` base class with shared Black–Scholes Greeks. Subclasses: `EuropeanCall`/`EuropeanPut` (Black–Scholes), `AmericanCall`/`AmericanPut` (CRR binomial tree), `MonteCarloCall`/`MonteCarloPut` (risk-neutral Monte Carlo with confidence intervals), `ButterflySpread`. |
| `src/new_portfolio.py` | `EquityPosition` and `Portfolio` classes — position tracking, portfolio value and Greeks, historical VaR, parametric VaR, Expected Shortfall, maximum drawdown, parallel yield-curve scenario builder. |

---

## Data

| File | Description |
|---|---|
| `data/RBA BOND.csv` | RBA government bond yields across 9 maturities (3m – 15y), used to construct the yield curve. |
| `data/SANTOS.csv` | ~760 days of daily Santos (STO.AX) close prices and dividend yield. |
| `data/WDS.csv` | ~760 days of daily Woodside (WDS.AX) close prices and dividend yield. |

---

## Project structure

```
├── data/
│   ├── RBA BOND.csv
│   ├── SANTOS.csv
│   └── WDS.csv
├── notebooks/
│   └── trading_desk_analysis.ipynb   ← main submission notebook
├── src/
│   ├── yieldcurve.py
│   ├── derivatives.py
│   └── new_portfolio.py
├── AI_USAGE.md
└── README.md
```
