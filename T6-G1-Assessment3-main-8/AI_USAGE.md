# AI Usage Declaration

## Tools used

- **ChatGPT (GPT-4o)** — conceptual explanations, debugging, docstring polish.
- **GitHub Copilot** — inline autocompletion in VS Code.
- **Claude (Anthropic)** — final code review and bug detection.

---

## How AI-generated code was validated

- All Black–Scholes pricing was verified against the put–call parity identity `C - P = S - K·D(T)` (see notebook §5 — residuals < 1e-14 for all tested maturities).
- American option prices were verified to be ≥ European prices at every maturity and for both underlyings; the early-exercise premium grows with maturity as expected by theory.
- Monte Carlo call prices were compared to Black–Scholes analytical prices and confirmed to fall within the reported 95% confidence interval.
- Portfolio Greeks from `risk_summary()` were cross-checked against the per-position breakdown in `position_table()` to confirm aggregation was correct.
- Historical VaR and parametric VaR were compared for order-of-magnitude consistency across both confidence levels (90% and 95%).
- All Python modules were syntax-checked via `python3 -c "from src.<module> import *"` before submitting.

---

## Individual usage

### Brian

[Add your individual AI usage here — tools used, what for, how you validated the result.]

### Thomas

- Used AI to explain how to set class attributes with a default of `None` and assign them conditionally; then personally implemented the pattern.
- When building `new_portfolio.py`, used AI to diagnose a CSV path error and understand the relative-path fix; subsequently simplified the solution independently.

### Tom

- Used AI to explain the need for `__init__.py` to make `src/` a Python package; wrote the file based on that explanation.
- Used AI to resolve import path issues across `src/` and `notebooks/` (the `sys.path.append` pattern).
- Used AI to derive the Black–Scholes gamma and vega formulas (N'(d1) / (S·σ·√T) and S·N'(d1)·√T respectively) and understand their financial interpretation; then implemented them in the `Derivative` base class.
- Used AI to help restructure the scenario builder (`build_scenario_portfolio`) into `src/new_portfolio.py`.
- Used AI to suggest an efficient approach to loading CSV data in the notebook.

### Jordan

- Used AI to diagnose a conflict between two derivative files that was causing import errors in the notebook.
- Used AI to understand the Black–Scholes European option pricing structure and then independently built the option pricing table in the notebook.
- Used AI to understand how a CRR binomial tree prices American options (early-exercise premium, backward induction); then implemented `AmericanCall` and `AmericanPut` in `src/derivatives.py` based on that understanding.

### Mitchell

[Add your individual AI usage here — tools used, what for, how you validated the result.]
