import numpy as np
import pandas as pd
from scipy.stats import norm

from src.yieldcurve import YieldCurve


def estimate_historical_volatility(prices, trading_days=252):
    """Estimate annualised historical volatility from a daily close price series."""
    log_returns = np.log(prices / prices.shift(1)).dropna()
    sigma_daily = log_returns.std()
    sigma = sigma_daily * np.sqrt(trading_days)
    return float(sigma)


class Derivative:
    """
    Base class for derivative instruments.
    Stores shared parameters and provides shared utilities.
    Subclasses implement price().
    """

    def __init__(self, spot, strike, maturity, volatility, yield_curve):
        """
        Define parameters
        spot, strike, maturity (years), annualised volatility, YieldCurve instance
        """
        self.spot = float(spot)
        self.strike = float(strike)
        self.maturity = float(maturity)
        self.volatility = float(volatility)
        self.yield_curve = yield_curve

    def price(self):
        raise NotImplementedError("price() must be implemented by subclass")

    def _compute_d1_d2(self):
        """Return (d1, d2) using Black-Scholes formula."""
        S, K, T, sigma = self.spot, self.strike, self.maturity, self.volatility
        r = self.yield_curve.get_zero_rate(T)
        # standard BSM d1/d2
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        return d1, d2
    
    def gamma(self):
        """Return Black-Scholes option gamma, equal to N'(d1) / (S*sigma*sqrt(T)).
        
        Gamma measures the sensitivity of delta to changes in the underlying price.
        Higher gamma means delta changes more rapidly as the underlying price changes."""

        d1, d2 = self._compute_d1_d2()
        S, sigma, T = self.spot, self.volatility, self.maturity
        return norm.pdf(d1) / (S * sigma * np.sqrt(T))
    
    def vega(self):
        """Return Black-Scholes option vega, equal to S*N'(d1)*sqrt(T).
        
        Vega measures the sensitivity of the option price to changes in volatility.
        Higher vega means the option price is more sensitive to changes in volatility."""

        d1, d2 = self._compute_d1_d2()
        S, T = self.spot, self.maturity
        return S * norm.pdf(d1) * np.sqrt(T) / 100
    


class EuropeanCall(Derivative):
    """European call option priced under Black-Scholes."""

    def price(self):
        """Return BSM call price: S*N(d1) - K*D(T)*N(d2)."""
        d1, d2 = self._compute_d1_d2()
        D = self.yield_curve.get_discount_factor(self.maturity)
        return self.spot * norm.cdf(d1) - self.strike * D * norm.cdf(d2)
    
    def delta(self):
        """Return Black-Scholes call option delta, equal to N(d1)."""
        d1, d2 = self._compute_d1_d2()
        return norm.cdf(d1)

    def payoff(self, S_T):
        """Intrinsic value at expiry."""
        return max(S_T - self.strike, 0)
    

class EuropeanPut(Derivative):
    """European put option priced under Black-Scholes."""

    def price(self):
        """Return BSM put price: K*D(T)*N(-d2) - S*N(-d1)."""
        d1, d2 = self._compute_d1_d2()
        D = self.yield_curve.get_discount_factor(self.maturity)
        return self.strike * D * norm.cdf(-d2) - self.spot * norm.cdf(-d1)

    def delta(self):
        """Return Black-Scholes put option delta, equal to N(d1) - 1."""
        d1, d2 = self._compute_d1_d2()
        return norm.cdf(d1) - 1

    def payoff(self, S_T):
        """Intrinsic value at expiry."""
        return max(self.strike - S_T, 0)

class AmericanCall(Derivative):
    """
    American call option priced using a binomial tree to extrapolate 
    probabilites of future prices using volatitlity.
    Unlike European calls, early exercise is possible.
    """

    def price(self, steps=10000):
        """
        Price via binomial tree with early exercise check at every node.
        steps: number of time steps in the tree (more steps = more accurate)
        """
        S     = self.spot
        K     = self.strike
        T     = self.maturity
        sigma = self.volatility
        r     = self.yield_curve.get_zero_rate(T)

        # --- build tree parameters ---
        dt = T / steps                      # length of each time step in years
        u  = np.exp(sigma * np.sqrt(dt))    # up move multiplier
        d  = 1.0 / u                        # down move multiplier (symmetric)
        p  = (np.exp(r * dt) - d) / (u - d)  # risk-neutral probability of up move
        discount = np.exp(-r * dt)          # discount factor for one step


        # --- stock prices at expiry (final nodes of tree) ---
        # at step N, there are N+1 possible prices
        prices = np.array([
            S * (u ** (steps - 2 * i))
            for i in range(steps + 1)
        ])

        # --- option values at expiry ---
        # call payoff: max(S - K, 0)
        values = np.maximum(prices - K, 0)

        # --- work backwards through the tree ---
        
        for step in range(steps - 1, -1, -1):
            t        = (step + 1) * dt
            r_t      = self.yield_curve.get_zero_rate(t)
            discount = np.exp(-r_t * dt)
            prices   = prices[:-1] / u
            hold     = discount * (p * values[:-1] + (1 - p) * values[1:])
            exercise = np.maximum(prices - K, 0)
            values   = np.maximum(hold, exercise)

        return float(values[0])   # ← must be at THIS indentation level, outside the for loop

    def payoff(self, S_T):
        """Intrinsic value at expiry."""
        return max(S_T - self.strike, 0)

class AmericanPut(Derivative):
    """
    American put option priced using a Cox-Ross-Rubinstein (CRR) binomial tree.
    Early exercise is often optimal for puts, so American put > European put in price.
    """

    def price(self, steps=10000):
        """
        Price via binomial tree with early exercise check at every node.
        steps: number of time steps in the tree (more steps = more accurate)
        """
        S     = self.spot
        K     = self.strike
        T     = self.maturity
        sigma = self.volatility
        r     = self.yield_curve.get_zero_rate(T)

        # --- build tree parameters ---
        dt       = T / steps
        u        = np.exp(sigma * np.sqrt(dt))
        d        = 1.0 / u
        p        = (np.exp(r * dt) - d) / (u - d)
        discount = np.exp(-r * dt)

        # --- stock prices at expiry ---
        prices = np.array([
            S * (u ** (steps - 2 * i))
            for i in range(steps + 1)
        ])

        # --- put payoff at expiry: max(K - S, 0) ---
        values = np.maximum(K - prices, 0)

        # --- work backwards through the tree ---
        for step in range(steps - 1, -1, -1):
            t        = (step + 1) * dt
            r_t      = self.yield_curve.get_zero_rate(t)
            discount = np.exp(-r_t * dt)
            prices   = prices[:-1] / u
            hold     = discount * (p * values[:-1] + (1 - p) * values[1:])
            exercise = np.maximum(K - prices, 0)   # put exercise value
            values   = np.maximum(hold, exercise)

        return float(values[0])

    def payoff(self, S_T):
        """Intrinsic value at expiry."""
        return max(self.strike - S_T, 0)
    
class ButterflySpread(Derivative):
    """
    Long butterfly spread using European calls:
        +1 call at K_low
        -2 calls at K_mid  (ATM)
        +1 call at K_high
    where K_mid = (K_low + K_high) / 2
    """

    def __init__(self, spot, strike_low, strike_mid, strike_high,
                 maturity, volatility, yield_curve):
        # Use strike_mid as the "main" strike for the base class
        super().__init__(spot, strike_mid, maturity, volatility, yield_curve)
        self.strike_low  = float(strike_low)
        self.strike_mid  = float(strike_mid)
        self.strike_high = float(strike_high)

    def price(self):
        """Price as sum of BSM call prices: C(K_low) - 2*C(K_mid) + C(K_high)"""
        c_low  = EuropeanCall(self.spot, self.strike_low,  self.maturity,
                              self.volatility, self.yield_curve).price()
        c_mid  = EuropeanCall(self.spot, self.strike_mid,  self.maturity,
                              self.volatility, self.yield_curve).price()
        c_high = EuropeanCall(self.spot, self.strike_high, self.maturity,
                              self.volatility, self.yield_curve).price()
        return c_low - 2 * c_mid + c_high

    def payoff(self, S_T):
        """Payoff at expiry."""
        return (max(S_T - self.strike_low,  0)
              - 2 * max(S_T - self.strike_mid,  0)
              + max(S_T - self.strike_high, 0))

class MonteCarloCall(Derivative):
    """

    Under the risk-neutral measure, the terminal stock price follows geometric brownian motion 
    (models stock prices as growing over time with both a predictable trend and random fluctuations.):
        S_T = S_0 * exp[(r - 0.5*sigma^2)*T + sigma*sqrt(T)*Z],  Z ~ N(0,1)

    The call price is the discounted average payoff across n_paths simulated paths:
        price = D(T) * mean(max(S_T - K, 0))

    n_paths and seed are set in __init__ so price() takes no extra arguments,
    matching the interface of EuropeanCall and all other instrument classes.
    """

    def __init__(self, spot, strike, maturity, volatility, yield_curve,
                 n_paths=10_000, seed=42):
        super().__init__(spot, strike, maturity, volatility, yield_curve)
        self.n_paths = int(n_paths)
        self.seed    = seed

    def _simulate_terminal(self):
        """Simulate n_paths terminal stock prices under the risk-neutral measure."""
        S, T, sigma = self.spot, self.maturity, self.volatility
        r   = self.yield_curve.get_zero_rate(T)
        rng = np.random.default_rng(self.seed)
        Z   = rng.standard_normal(self.n_paths)
        return S * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)

    def price(self):
        """Return the Monte Carlo call price estimate."""
        D   = self.yield_curve.get_discount_factor(self.maturity)
        S_T = self._simulate_terminal()
        return float(D * np.maximum(S_T - self.strike, 0.0).mean())

    def price_with_ci(self, confidence=0.95):
        """
        Return (price, lower, upper) confidence interval.
        Uses the CLT standard error: SE = std(discounted payoffs) / sqrt(n_paths).
        """
        D       = self.yield_curve.get_discount_factor(self.maturity)
        S_T     = self._simulate_terminal()
        payoffs = D * np.maximum(S_T - self.strike, 0.0)
        mean    = payoffs.mean()
        se      = payoffs.std() / np.sqrt(self.n_paths)
        z       = norm.ppf((1 + confidence) / 2)
        return float(mean), float(mean - z * se), float(mean + z * se)

    def delta(self):
        """Analytical Black Scholes delta (exact for European options)."""
        d1, _ = self._compute_d1_d2()
        return float(norm.cdf(d1))

    def payoff(self, S_T):
        """Intrinsic value at expiry."""
        return max(S_T - self.strike, 0)


class MonteCarloPut(Derivative):
    """
    European put option priced by Monte Carlo simulation.

    Price = D(T) * mean(max(K - S_T, 0))
    estimated as the discounted average payoff across n_paths simulated paths.
    """

    def __init__(self, spot, strike, maturity, volatility, yield_curve,
                 n_paths=10_000, seed=42):
        super().__init__(spot, strike, maturity, volatility, yield_curve)
        self.n_paths = int(n_paths)
        self.seed    = seed

    def _simulate_terminal(self):
        """Simulate n_paths terminal stock prices under the risk-neutral measure."""
        S, T, sigma = self.spot, self.maturity, self.volatility
        r   = self.yield_curve.get_zero_rate(T)
        rng = np.random.default_rng(self.seed)
        Z   = rng.standard_normal(self.n_paths)
        return S * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)

    def price(self):
        """Return the Monte Carlo put price estimate."""
        D   = self.yield_curve.get_discount_factor(self.maturity)
        S_T = self._simulate_terminal()
        return float(D * np.maximum(self.strike - S_T, 0.0).mean())

    def price_with_ci(self, confidence=0.95):
        """
        Return (price, lower, upper) confidence interval.
        Uses the CLT standard error: SE = std(discounted payoffs) / sqrt(n_paths).
        """
        D       = self.yield_curve.get_discount_factor(self.maturity)
        S_T     = self._simulate_terminal()
        payoffs = D * np.maximum(self.strike - S_T, 0.0)
        mean    = payoffs.mean()
        se      = payoffs.std() / np.sqrt(self.n_paths)
        z       = norm.ppf((1 + confidence) / 2)
        return float(mean), float(mean - z * se), float(mean + z * se)

    def delta(self):
        """Analytical Black scholes delta (exact for European options)."""
        d1, _ = self._compute_d1_d2()
        return float(norm.cdf(d1) - 1)

    def payoff(self, S_T):
        """Intrinsic value at expiry."""
        return max(self.strike - S_T, 0)
