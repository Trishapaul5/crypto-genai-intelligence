"""
Value-at-Risk (VaR) and Conditional Value-at-Risk (CVaR) Calculator
Implements multiple VaR methodologies with backtesting
"""
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Tuple
from config import VAR_CONFIG


class VaRCalculator:
    """
    Comprehensive VaR calculation framework
    Implements Historical, Parametric, and Monte Carlo VaR
    """

    def __init__(self, returns_data: pd.DataFrame, confidence_level: float = None):
        self.returns_data = returns_data
        self.confidence_level = confidence_level or VAR_CONFIG['confidence_level']
        self.alpha = 1 - self.confidence_level

    def calculate_historical_var(self, portfolio_value: float = 1000000) -> pd.DataFrame:
        """
        Calculate Historical VaR using empirical distribution
        
        Args:
            portfolio_value: Portfolio value in USD
        
        Returns:
            DataFrame with VaR for each cryptocurrency
        """
        var_results = {}

        for crypto in self.returns_data.columns:
            returns = self.returns_data[crypto].dropna()

            # Calculate VaR as the quantile of historical returns
            var_return = returns.quantile(self.alpha)
            var_dollar = portfolio_value * var_return

            var_results[crypto] = {
                'VaR (%)': var_return * 100,
                'VaR ($)': var_dollar,
                'Confidence Level': self.confidence_level
            }

        return pd.DataFrame(var_results).T

    def calculate_parametric_var(self, portfolio_value: float = 1000000,
                                 distribution: str = 'normal') -> pd.DataFrame:
        """
        Calculate Parametric VaR assuming normal or t-distribution
        
        Args:
            portfolio_value: Portfolio value in USD
            distribution: 'normal' or 't'
        
        Returns:
            DataFrame with VaR for each cryptocurrency
        """
        var_results = {}

        for crypto in self.returns_data.columns:
            returns = self.returns_data[crypto].dropna()

            mu = returns.mean()
            sigma = returns.std()

            if distribution == 'normal':
                z_score = stats.norm.ppf(self.alpha)
                var_return = mu + z_score * sigma

            elif distribution == 't':
                # Fit t-distribution
                params = stats.t.fit(returns)
                df = params[0]  # degrees of freedom
                loc = params[1]  # location
                scale = params[2]  # scale

                t_score = stats.t.ppf(self.alpha, df)
                var_return = loc + t_score * scale

            var_dollar = portfolio_value * var_return

            var_results[crypto] = {
                'VaR (%)': var_return * 100,
                'VaR ($)': var_dollar,
                'Mean Return (%)': mu * 100,
                'Std Dev (%)': sigma * 100,
                'Distribution': distribution
            }

        return pd.DataFrame(var_results).T

    def calculate_cvar(self, portfolio_value: float = 1000000) -> pd.DataFrame:
        """
        Calculate Conditional VaR (Expected Shortfall)
        Average of losses exceeding VaR
        
        Args:
            portfolio_value: Portfolio value in USD
        
        Returns:
            DataFrame with CVaR for each cryptocurrency
        """
        cvar_results = {}

        for crypto in self.returns_data.columns:
            returns = self.returns_data[crypto].dropna()

            # Calculate VaR threshold
            var_threshold = returns.quantile(self.alpha)

            # Calculate CVaR as mean of returns below VaR
            tail_losses = returns[returns <= var_threshold]
            cvar_return = tail_losses.mean()
            cvar_dollar = portfolio_value * cvar_return

            cvar_results[crypto] = {
                'CVaR (%)': cvar_return * 100,
                'CVaR ($)': cvar_dollar,
                'VaR (%)': var_threshold * 100,
                'VaR ($)': portfolio_value * var_threshold,
                'Number of Tail Events': len(tail_losses)
            }

        return pd.DataFrame(cvar_results).T

    def calculate_portfolio_var(self, weights: Dict[str, float],
                                portfolio_value: float = 1000000) -> Dict:
        """
        Calculate Portfolio VaR considering correlations
        
        Args:
            weights: Dictionary of portfolio weights {crypto: weight}
            portfolio_value: Portfolio value in USD
        
        Returns:
            Dictionary with portfolio VaR metrics
        """
        # Extract returns for portfolio constituents
        portfolio_cryptos = list(weights.keys())
        portfolio_returns = self.returns_data[portfolio_cryptos]

        # Calculate portfolio returns
        weights_array = np.array([weights[crypto] for crypto in portfolio_cryptos])
        portfolio_return_series = portfolio_returns.dot(weights_array)

        # Calculate VaR
        var_return = portfolio_return_series.quantile(self.alpha)
        var_dollar = portfolio_value * var_return

        # Calculate CVaR
        tail_losses = portfolio_return_series[portfolio_return_series <= var_return]
        cvar_return = tail_losses.mean()
        cvar_dollar = portfolio_value * cvar_return

        # Diversification benefit
        individual_vars = []
        for crypto in portfolio_cryptos:
            crypto_var = self.returns_data[crypto].quantile(self.alpha)
            individual_vars.append(weights[crypto] * crypto_var * portfolio_value)

        sum_individual_vars = sum(individual_vars)
        diversification_benefit = sum_individual_vars - var_dollar

        return {
            'Portfolio VaR (%)': var_return * 100,
            'Portfolio VaR ($)': var_dollar,
            'Portfolio CVaR (%)': cvar_return * 100,
            'Portfolio CVaR ($)': cvar_dollar,
            'Sum of Individual VaRs ($)': sum_individual_vars,
            'Diversification Benefit ($)': diversification_benefit,
            'Diversification Ratio': (diversification_benefit / sum_individual_vars) * 100 if sum_individual_vars != 0 else 0
        }

    def backtest_var(self, var_forecasts: pd.Series) -> Dict:
        """
        Backtest VaR model using violations approach
        
        Args:
            var_forecasts: Series of VaR forecasts
        
        Returns:
            Dictionary with backtesting results
        """
        # Align forecasts with actual returns
        aligned_data = pd.concat([var_forecasts, self.returns_data], axis=1, join='inner')

        results = {}

        for crypto in self.returns_data.columns:
            if crypto not in aligned_data.columns:
                continue

            actual_returns = aligned_data[crypto]
            var_values = aligned_data[var_forecasts.name] if isinstance(var_forecasts, pd.Series) else var_forecasts

            # Count violations (actual return < VaR)
            violations = (actual_returns < var_values).sum()
            total_observations = len(actual_returns)
            violation_rate = violations / total_observations

            # Expected violations under confidence level
            expected_violations = total_observations * self.alpha

            # Kupiec's POF Test
            likelihood_ratio = -2 * np.log(
                (((1 - self.alpha) ** (total_observations - violations)) * (self.alpha ** violations)) /
                (((1 - violation_rate) ** (total_observations - violations)) * (violation_rate ** violations))
            ) if violations > 0 else 0

            pof_pvalue = 1 - stats.chi2.cdf(likelihood_ratio, df=1)

            results[crypto] = {
                'Violations': violations,
                'Expected Violations': expected_violations,
                'Violation Rate (%)': violation_rate * 100,
                'Expected Rate (%)': self.alpha * 100,
                'POF LR Statistic': likelihood_ratio,
                'POF p-value': pof_pvalue,
                'Model Adequate': pof_pvalue > 0.05
            }

        return results

    def calculate_marginal_var(self, weights: Dict[str, float],
                               portfolio_value: float = 1000000) -> pd.DataFrame:
        """
        Calculate Marginal VaR (contribution of each asset to portfolio VaR)
        
        Args:
            weights: Dictionary of portfolio weights
            portfolio_value: Portfolio value in USD
        
        Returns:
            DataFrame with marginal VaR contributions
        """
        portfolio_cryptos = list(weights.keys())
        portfolio_returns = self.returns_data[portfolio_cryptos]

        # Covariance matrix
        cov_matrix = portfolio_returns.cov()

        # Portfolio variance
        weights_array = np.array([weights[crypto] for crypto in portfolio_cryptos])
        portfolio_variance = weights_array.T @ cov_matrix @ weights_array
        portfolio_std = np.sqrt(portfolio_variance)

        # Marginal VaR
        z_score = stats.norm.ppf(self.alpha)

        marginal_vars = {}
        for i, crypto in enumerate(portfolio_cryptos):
            # Marginal contribution to variance
            marginal_var = (cov_matrix.iloc[:, i] @ weights_array) / portfolio_std
            marginal_var_dollar = portfolio_value * z_score * marginal_var

            # Component VaR
            component_var = weights[crypto] * marginal_var_dollar

            marginal_vars[crypto] = {
                'Marginal VaR ($)': marginal_var_dollar,
                'Component VaR ($)': component_var,
                'Weight (%)': weights[crypto] * 100,
                'Contribution to Risk (%)': (component_var / (portfolio_value * portfolio_std * abs(z_score))) * 100
            }

        return pd.DataFrame(marginal_vars).T

    def calculate_incremental_var(self, base_weights: Dict[str, float],
                                  new_weights: Dict[str, float],
                                  portfolio_value: float = 1000000) -> Dict:
        """
        Calculate Incremental VaR from changing portfolio weights
        
        Args:
            base_weights: Current portfolio weights
            new_weights: Proposed portfolio weights
            portfolio_value: Portfolio value in USD
        
        Returns:
            Dictionary with incremental VaR analysis
        """
        # Calculate VaR for both portfolios
        base_var = self.calculate_portfolio_var(base_weights, portfolio_value)
        new_var = self.calculate_portfolio_var(new_weights, portfolio_value)

        incremental_var = new_var['Portfolio VaR ($)'] - base_var['Portfolio VaR ($)']

        return {
            'Base Portfolio VaR ($)': base_var['Portfolio VaR ($)'],
            'New Portfolio VaR ($)': new_var['Portfolio VaR ($)'],
            'Incremental VaR ($)': incremental_var,
            'Incremental VaR (%)': (incremental_var / base_var['Portfolio VaR ($)']) * 100,
            'Risk Change': 'Increased' if incremental_var > 0 else 'Decreased'
        }


if __name__ == "__main__":
    # Test VaR calculator
    import sys
    sys.path.append('..')
    from data_pipeline.data_fetcher import CryptoDataFetcher

    # Fetch data
    fetcher = CryptoDataFetcher()
    if not fetcher.load_processed_data():
        fetcher.fetch_historical_data()
        fetcher.calculate_returns()
        fetcher.save_processed_data()

    # Initialize VaR calculator
    var_calc = VaRCalculator(fetcher.returns_data, confidence_level=0.95)

    # Historical VaR
    hist_var = var_calc.calculate_historical_var()
    print("\n📊 Historical VaR (95% confidence):")
    print(hist_var)

    # Parametric VaR
    param_var = var_calc.calculate_parametric_var(distribution='normal')
    print("\n📈 Parametric VaR (Normal distribution):")
    print(param_var)

    # CVaR
    cvar = var_calc.calculate_cvar()
    print("\n⚠️ Conditional VaR (Expected Shortfall):")
    print(cvar)

    # Portfolio VaR
    weights = {'Bitcoin': 0.5, 'Ethereum': 0.3, 'Solana': 0.2}
    portfolio_var = var_calc.calculate_portfolio_var(weights)
    print("\n💼 Portfolio VaR:")
    for key, value in portfolio_var.items():
        print(f"  {key}: {value:.2f}")

    # Marginal VaR
    marginal_var = var_calc.calculate_marginal_var(weights)
    print("\n🔍 Marginal VaR:")
    print(marginal_var)

