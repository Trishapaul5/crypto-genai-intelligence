"""
Monte Carlo Simulation Engine for Cryptocurrency Price Forecasting
Implements GBM, Jump-Diffusion, and GARCH-based simulations
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
from scipy import stats
from config import MONTE_CARLO_CONFIG


class MonteCarloSimulator:
    """
    Advanced Monte Carlo simulation framework
    Multiple stochastic processes for price evolution
    """

    def __init__(self, returns_data: pd.DataFrame, prices_data: pd.DataFrame):
        self.returns_data = returns_data
        self.prices_data = prices_data
        self.simulations = {}

    def geometric_brownian_motion(self, crypto: str,
                                  n_simulations: int = None,
                                  time_horizon: int = None,
                                  initial_price: float = None) -> np.ndarray:
        """
        Simulate price paths using Geometric Brownian Motion (GBM)
        dS = μS dt + σS dW
        
        Args:
            crypto: Cryptocurrency name
            n_simulations: Number of simulation paths
            time_horizon: Forecast horizon in days
            initial_price: Starting price (defaults to last price)
        
        Returns:
            Array of simulated price paths (n_simulations x time_horizon)
        """
        n_sim = n_simulations or MONTE_CARLO_CONFIG['simulations']
        T = time_horizon or MONTE_CARLO_CONFIG['time_horizon']
        S0 = initial_price or self.prices_data[crypto].iloc[-1]

        # Estimate parameters from historical data
        returns = self.returns_data[crypto].dropna()
        mu = returns.mean()  # drift
        sigma = returns.std()  # volatility

        # Time step
        dt = 1  # 1 day

        # Generate random shocks
        np.random.seed(MONTE_CARLO_CONFIG['random_seed'])
        Z = np.random.standard_normal((n_sim, T))

        # Initialize price paths
        paths = np.zeros((n_sim, T + 1))
        paths[:, 0] = S0

        # Simulate paths
        for t in range(1, T + 1):
            paths[:, t] = paths[:, t-1] * np.exp(
                (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z[:, t-1]
            )

        self.simulations[crypto] = paths
        return paths

    def jump_diffusion_model(self, crypto: str,
                             n_simulations: int = None,
                             time_horizon: int = None,
                             lambda_jump: float = 0.1,
                             jump_mean: float = -0.02,
                             jump_std: float = 0.05) -> np.ndarray:
        """
        Simulate price paths using Jump-Diffusion Model (Merton)
        Captures sudden price jumps in addition to continuous diffusion
        
        Args:
            crypto: Cryptocurrency name
            n_simulations: Number of simulation paths
            time_horizon: Forecast horizon in days
            lambda_jump: Jump intensity (jumps per day)
            jump_mean: Mean jump size
            jump_std: Jump size standard deviation
        
        Returns:
            Array of simulated price paths
        """
        n_sim = n_simulations or MONTE_CARLO_CONFIG['simulations']
        T = time_horizon or MONTE_CARLO_CONFIG['time_horizon']
        S0 = self.prices_data[crypto].iloc[-1]

        # Estimate parameters
        returns = self.returns_data[crypto].dropna()
        mu = returns.mean()
        sigma = returns.std()

        dt = 1

        # Initialize
        np.random.seed(MONTE_CARLO_CONFIG['random_seed'])
        paths = np.zeros((n_sim, T + 1))
        paths[:, 0] = S0

        for t in range(1, T + 1):
            # Diffusion component
            Z = np.random.standard_normal(n_sim)
            diffusion = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z

            # Jump component
            N = np.random.poisson(lambda_jump * dt, n_sim)  # Number of jumps
            jump = np.array([
                np.sum(np.random.normal(jump_mean, jump_std, n)) if n > 0 else 0
                for n in N
            ])

            paths[:, t] = paths[:, t-1] * np.exp(diffusion + jump)

        return paths

    def garch_based_simulation(self, crypto: str,
                               fitted_garch_model,
                               n_simulations: int = None,
                               time_horizon: int = None) -> np.ndarray:
        """
        Simulate price paths using GARCH model for volatility
        More realistic volatility clustering
        
        Args:
            crypto: Cryptocurrency name
            fitted_garch_model: Fitted GARCH model from GARCHAnalyzer
            n_simulations: Number of simulation paths
            time_horizon: Forecast horizon in days
        
        Returns:
            Array of simulated price paths
        """
        n_sim = n_simulations or MONTE_CARLO_CONFIG['simulations']
        T = time_horizon or MONTE_CARLO_CONFIG['time_horizon']
        S0 = self.prices_data[crypto].iloc[-1]

        # Extract GARCH parameters
        params = fitted_garch_model.params
        omega = params['omega']
        alpha = params.get('alpha[1]', 0)
        beta = params.get('beta[1]', 0)

        # Mean return
        mu = self.returns_data[crypto].mean()

        # Initialize
        np.random.seed(MONTE_CARLO_CONFIG['random_seed'])
        paths = np.zeros((n_sim, T + 1))
        paths[:, 0] = S0

        # Initial conditional variance
        h0 = fitted_garch_model.conditional_volatility.iloc[-1] ** 2

        for i in range(n_sim):
            h = h0  # Initial variance
            epsilon_prev = 0

            for t in range(1, T + 1):
                # Generate standardized shock
                z = np.random.standard_normal()

                # Calculate conditional volatility
                h = omega + alpha * epsilon_prev**2 + beta * h
                sigma_t = np.sqrt(h)

                # Generate return
                epsilon = sigma_t * z
                return_t = mu + epsilon / 100  # Convert from percentage

                # Update price
                paths[i, t] = paths[i, t-1] * np.exp(return_t)

                epsilon_prev = epsilon

        return paths

    def calculate_simulation_statistics(self, paths: np.ndarray,
                                      confidence_level: float = 0.95) -> Dict:
        """
        Calculate statistics from simulation paths
        
        Args:
            paths: Simulated price paths
            confidence_level: Confidence level for intervals
        
        Returns:
            Dictionary with simulation statistics
        """
        final_prices = paths[:, -1]

        alpha = (1 - confidence_level) / 2

        stats_dict = {
            'Mean Final Price': np.mean(final_prices),
            'Median Final Price': np.median(final_prices),
            'Std Dev Final Price': np.std(final_prices),
            f'{confidence_level*100}% CI Lower': np.quantile(final_prices, alpha),
            f'{confidence_level*100}% CI Upper': np.quantile(final_prices, 1-alpha),
            'Min Final Price': np.min(final_prices),
            'Max Final Price': np.max(final_prices),
            'Probability of Gain': np.mean(final_prices > paths[:, 0]) * 100,
            'Expected Return (%)': ((np.mean(final_prices) / paths[0, 0]) - 1) * 100,
            'VaR (95%)': np.quantile(final_prices, 0.05),
            'CVaR (95%)': np.mean(final_prices[final_prices <= np.quantile(final_prices, 0.05)])
        }

        return stats_dict

    def calculate_path_statistics(self, paths: np.ndarray) -> pd.DataFrame:
        """
        Calculate time series statistics across simulation paths
        
        Args:
            paths: Simulated price paths
        
        Returns:
            DataFrame with mean, quantiles over time
        """
        time_stats = pd.DataFrame({
            'Mean': paths.mean(axis=0),
            'Median': np.median(paths, axis=0),
            'Q5': np.quantile(paths, 0.05, axis=0),
            'Q25': np.quantile(paths, 0.25, axis=0),
            'Q75': np.quantile(paths, 0.75, axis=0),
            'Q95': np.quantile(paths, 0.95, axis=0),
            'Std Dev': paths.std(axis=0)
        })

        return time_stats

    def compare_models(self, crypto: str, fitted_garch_model=None) -> pd.DataFrame:
        """
        Compare different simulation models
        
        Args:
            crypto: Cryptocurrency name
            fitted_garch_model: Optional GARCH model
        
        Returns:
            DataFrame comparing model statistics
        """
        results = {}

        # GBM simulation
        gbm_paths = self.geometric_brownian_motion(crypto)
        results['GBM'] = self.calculate_simulation_statistics(gbm_paths)

        # Jump-Diffusion simulation
        jd_paths = self.jump_diffusion_model(crypto)
        results['Jump-Diffusion'] = self.calculate_simulation_statistics(jd_paths)

        # GARCH-based simulation (if model provided)
        if fitted_garch_model:
            garch_paths = self.garch_based_simulation(crypto, fitted_garch_model)
            results['GARCH-MC'] = self.calculate_simulation_statistics(garch_paths)

        return pd.DataFrame(results).T

    def scenario_analysis(self, crypto: str,
                          scenarios: Dict[str, Dict]) -> pd.DataFrame:
        """
        Perform scenario analysis with different parameter assumptions
        
        Args:
            crypto: Cryptocurrency name
            scenarios: Dictionary of scenarios with parameters
                       e.g., {'Bull': {'mu': 0.001, 'sigma': 0.02}}
        
        Returns:
            DataFrame with scenario results
        """
        S0 = self.prices_data[crypto].iloc[-1]
        results = {}

        for scenario_name, params in scenarios.items():
            mu = params.get('mu', self.returns_data[crypto].mean())
            sigma = params.get('sigma', self.returns_data[crypto].std())

            # Run GBM with scenario parameters
            T = MONTE_CARLO_CONFIG['time_horizon']
            n_sim = MONTE_CARLO_CONFIG['simulations']
            dt = 1

            np.random.seed(MONTE_CARLO_CONFIG['random_seed'])
            Z = np.random.standard_normal((n_sim, T))

            paths = np.zeros((n_sim, T + 1))
            paths[:, 0] = S0

            for t in range(1, T + 1):
                paths[:, t] = paths[:, t-1] * np.exp(
                    (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z[:, t-1]
                )

            results[scenario_name] = self.calculate_simulation_statistics(paths)

        return pd.DataFrame(results).T


if __name__ == "__main__":
    # Test Monte Carlo simulator
    import sys
    sys.path.append('..')
    from data_pipeline.data_fetcher import CryptoDataFetcher

    # Fetch data
    fetcher = CryptoDataFetcher()
    if not fetcher.load_processed_data():
        fetcher.fetch_historical_data()
        fetcher.calculate_returns()
        fetcher.save_processed_data()

    # Initialize simulator
    simulator = MonteCarloSimulator(fetcher.returns_data, fetcher.raw_data)

    # Run GBM simulation
    print("🎲 Running Monte Carlo Simulations...")
    btc_paths = simulator.geometric_brownian_motion('Bitcoin', n_simulations=1000, time_horizon=30)

    # Calculate statistics
    stats = simulator.calculate_simulation_statistics(btc_paths)
    print("\n📊 Bitcoin 30-Day Forecast Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value:.2f}")

    # Compare models
    comparison = simulator.compare_models('Bitcoin')
    print("\n🔍 Model Comparison:")
    print(comparison)

    # Scenario analysis
    scenarios = {
        'Bull Market': {'mu': 0.002, 'sigma': 0.025},
        'Bear Market': {'mu': -0.002, 'sigma': 0.04},
        'Neutral': {'mu': 0, 'sigma': 0.03}
    }
    scenario_results = simulator.scenario_analysis('Bitcoin', scenarios)
    print("\n📈 Scenario Analysis:")
    print(scenario_results)

