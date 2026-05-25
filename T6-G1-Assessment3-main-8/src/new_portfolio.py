from scipy.stats import norm
import numpy as np
import pandas as pd

# we skip a lot of docstrings in this tute, please add later. Want to define ticker and spot. 
class EquityPosition:
    """
    Simple equity object for the portfolio layer
    """
    def __init__(self, ticker, spot):
        self.ticker = ticker
        self.spot = spot 

    def get_ticker(self):
        return self.ticker
    
    def price(self):
        return self.spot
    
    def delta(self):
        # equity moves 1-1 with itself
        return 1.0
    
    def gamma(self):
        # equity has no gamma
        return 0.0
    
    def vega(self):
        # equity has no vega
        return 0.0


class Portfolio:
    """
    Simple portfolio class 

    This class is going to store positions, compute the total return of the portfolio, 
    compute the total delta of the portfolio,
    calculate historical VaR,
    create a position table
    """
    # scenario analysis should be done in the notebook. Don't define scenario analysis here. 

    def __init__(self):

    
        # positions added through method add_position()

        self.positions = []

    def add_position(self, instrument, quantity, label = None):
        """
        Set quantity = negative for short position.

        add an instrument position to the portfolio
        
        """
        self.positions.append({
            "instrument": instrument,
            "quantity": quantity,
            "label": label
        })

    def value(self):
        """
        compute the portfolio value
        """
        total_value = 0.0

        for position in self.positions:
            instrument = position["instrument"]
            quantity = position["quantity"]

            total_value += quantity * instrument.price()
        
        return total_value 

    def delta(self):
        """Compute the portfolio delta (sum of quantity * instrument delta)."""
        total_delta = 0.0
        for position in self.positions:
            total_delta += position["quantity"] * position["instrument"].delta()
        return total_delta

    def gamma(self):
        """Compute the portfolio gamma (sum of quantity * instrument gamma)."""
        total_gamma = 0.0
        for position in self.positions:
            total_gamma += position["quantity"] * position["instrument"].gamma()
        return total_gamma

    def vega(self):
        """Compute the portfolio vega (sum of quantity * instrument vega)."""
        total_vega = 0.0
        for position in self.positions:
            total_vega += position["quantity"] * position["instrument"].vega()
        return total_vega

    def position_table(self):
        """
        Return a DataFrame showing each position's contribution
        to value, delta, gamma, and vega.
        """
        rows = []

        for position in self.positions:
            instrument = position["instrument"]
            quantity = position["quantity"]

            if position["label"] is not None:
                name = position["label"]
            elif hasattr(instrument, "ticker"):
                name = instrument.get_ticker()
            else:
                name = instrument.__class__.__name__

            unit_value = instrument.price()
            unit_delta = instrument.delta()
            unit_gamma = instrument.gamma()
            unit_vega = instrument.vega()

            rows.append({
                "Position": name,
                "Quantity": quantity,
                "Unit Value": unit_value,
                "Position Value": unit_value * quantity,
                "Unit Delta": unit_delta,
                "Position Delta": unit_delta * quantity,
                "Unit Gamma": unit_gamma,
                "Position Gamma": unit_gamma * quantity,
                "Unit Vega": unit_vega,
                "Position Vega": unit_vega * quantity
            })

        df = pd.DataFrame(rows)

        if len(df) > 0:
            total_row = pd.DataFrame([{
                "Position": "TOTAL",
                "Quantity": np.nan,
                "Unit Value": np.nan,
                "Position Value": df["Position Value"].sum(),
                "Unit Delta": np.nan,
                "Position Delta": df["Position Delta"].sum(),
                "Unit Gamma": np.nan,
                "Position Gamma": df["Position Gamma"].sum(),
                "Unit Vega": np.nan,
                "Position Vega": df["Position Vega"].sum()
            }])

            df = pd.concat([df, total_row], ignore_index=True)

        return df

    def historical_var(self, returns, alpha=0.95, horizon_days=1):
        """
        Compute historical VaR

        Parameters

        Returns: Array
            Historical return series
        alpha: float
            represent confidence level
        horizon_days: integer
         represent the time interval

        Return : float
            Historical VaR in dollars

        """

        returns = pd.Series(returns).dropna()

        if len(returns) == 0:
            raise ValueError("Returns series is empty")

        if horizon_days <= 0:
            raise ValueError("Horizon days must be positive")

        scaled_returns = returns * np.sqrt(horizon_days)

        q = scaled_returns.quantile(1 - alpha)
        var_dollar = -q * self.value()

        return max(var_dollar, 0)

        # if you get a var of 0, you've probably done something wrong.
    
    def parametric_var(self, returns, alpha=0.95, horizon_days=1):
        """
        Compute parametric VaR
        
        Parameters
        
        Returns: Array
            Historical return series
        alpha: float 
            represent confidence level 
        horizon_days: integer
            represent the time interval
        Return: float 
            Parametric VaR in dollars
         """
        returns = pd.Series(returns).dropna()

        if len(returns) == 0:
            raise ValueError("Returns series is empty")

        if horizon_days <= 0:
            raise ValueError("Horizon days must be positive")

        sigma = returns.std()
        scaled_sigma = sigma * np.sqrt(horizon_days)

        #scaled sigma, consistent with historical VaR. Volatility depends on time horizon. 

        z_score = norm.ppf(alpha)

        var_dollar = z_score * scaled_sigma * self.value()

        return max(var_dollar, 0)

    def expected_shortfall(self, returns, alpha=0.95, horizon_days=1):
        """
        Compute expected shortfall (CVaR)
        
        Tells us the expected loss in the worst (1-alpha)% of cases.
        
        Parameters 
        
        Returns: Array
            Historical return series
        alpha: float
            represent confidence level
        horizon_days: integer
            represent the time interval
        Return: float
            Expected shortfall in dollars
        """

        returns = pd.Series(returns).dropna()

        if len(returns) == 0:
            raise ValueError("Returns series is empty")

        if horizon_days <= 0:
            raise ValueError("Horizon days must be positive")

        tail_returns = returns * np.sqrt(horizon_days)

        q = tail_returns.quantile(1 - alpha)

        es_dollar = -tail_returns[tail_returns <= q].mean() * self.value()

        return max(es_dollar, 0)

    def maximum_drawdown(self, returns):
        """
        Compute maximum drawdown from a return series. The worst fall from a previous peak to a later trough. 

        Parameters
        Returns: Array
            Historical return series

        Return: float
            Maximum drawdown as a negative decimal (e.g. -0.2 for a 20% drawdown)
        """

        returns = pd.Series(returns).dropna()

        if len(returns) == 0:
            raise ValueError("Returns series is empty")

        wealth_index = (1 + returns).cumprod()
        running_peak = wealth_index.cummax()
        drawdowns = (wealth_index - running_peak) / running_peak

        return drawdowns.min()
    
    def shift_curve(self, base_curve, rate_shift):
        """
        Create a new yield curve with a simple parallel shift.
        """
        shocked_rates = [r + rate_shift for r in base_curve.zero_rates]

        shocked_curve = base_curve.__class__(
            maturities=base_curve.maturities, 
            zero_rates=shocked_rates,
        )
        
        return shocked_curve
    

    def build_scenario_portfolio(self, price_shock=0.0, rate_shift=0.0, volatility_shock=0.0):
        """Rebuild the same portfolio under shocked inputs."""
        shocked_portfolio = Portfolio()

        for position in self.positions:
            instrument = position["instrument"]
            quantity   = position["quantity"]
            label      = position["label"]

            if isinstance(instrument, EquityPosition):
                shocked_instrument = EquityPosition(
                    ticker=instrument.ticker,
                    spot=instrument.spot * (1 + price_shock),
                )
            else:
                shocked_curve = self.shift_curve(instrument.yield_curve, rate_shift)
                shocked_instrument = instrument.__class__(
                    spot=instrument.spot * (1 + price_shock),
                    strike=instrument.strike,
                    maturity=instrument.maturity,
                    volatility=instrument.volatility * (1 + volatility_shock),
                    yield_curve=shocked_curve,
                )

            shocked_portfolio.add_position(shocked_instrument, quantity=quantity, label=label)
        
        return shocked_portfolio
    
    def risk_summary(self, returns, alpha = 0.95, horizon_days = 1):
        """
        Create a summary table of portfolio values, Greeks and risk measures. 

        Parameters

        returns: Array
            Historical portfolio return series
        alpha: float
            represent confidence level
        horizon_days: integer
            represent the time interval

        Return : DataFrame
            Portfolio risk summary table
        """
        hist_var = self.historical_var(
        returns=returns,
        alpha=alpha,
        horizon_days=horizon_days
        )

        param_var = self.parametric_var(
            returns=returns,
            alpha=alpha,
         horizon_days=horizon_days
        )

        expected_shortfall = self.expected_shortfall(
            returns=returns,
            alpha=alpha,
            horizon_days=horizon_days
        )

        max_drawdown = self.maximum_drawdown(
            returns=returns
        )

        summary = pd.DataFrame({
        "Metric": [
            "Portfolio Value",
            "Portfolio Delta",
            "Portfolio Gamma",
            "Portfolio Vega",
            f"Historical VaR ({int(alpha * 100)}%, {horizon_days}-day)",
            f"Parametric VaR ({int(alpha * 100)}%, {horizon_days}-day)",
            f"Expected Shortfall ({int(alpha * 100)}%, {horizon_days}-day)",
            "Maximum Drawdown"
        ],
        "Value": [
            self.value(),
            self.delta(),
            self.gamma(),
            self.vega(),
            hist_var,
            param_var,
            expected_shortfall,
            max_drawdown
        ]
        })
        
        return summary



    





    


    

       



    
