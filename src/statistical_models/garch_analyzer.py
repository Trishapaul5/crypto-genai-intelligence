"""
Advanced GARCH Volatility Modeling
Implements multiple GARCH variants with statistical diagnostics
"""
import numpy as np
import pandas as pd
from arch import arch_model
from typing import Dict
from config import GARCH_CONFIG

class GARCHAnalyzer:
    """
    Comprehensive GARCH modeling framework
    Supports GARCH, EGARCH, GJR-GARCH with multiple distributions
    """
    
    def __init__(self, returns_data: pd.DataFrame):
        self.returns_data = returns_data * 100  # Convert to percentage for model stability
        self.fitted_models = {}
        
    def fit_garch_models(self) -> None:
        """Fit GARCH models for all cryptocurrencies defined in the configuration."""
        print("🔄 Fitting GARCH models...")
        for crypto in self.returns_data.columns:
            try:
                returns = self.returns_data[crypto].dropna()
                # Define the GARCH(1,1) model using parameters from config.py
                model = arch_model(
                    returns,
                    vol=GARCH_CONFIG['vol'],
                    p=GARCH_CONFIG['p'],
                    q=GARCH_CONFIG['q'],
                    dist=GARCH_CONFIG['dist']
                )
                # Fit the model and store it
                self.fitted_models[crypto] = model.fit(disp='off', show_warning=False)
                print(f"✅ GARCH model fitted for {crypto}")
            except Exception as e:
                print(f"❌ Error fitting GARCH for {crypto}: {str(e)}")

    def get_model_parameters(self) -> pd.DataFrame:
        """
        Extract and organize model parameters into a clean DataFrame.
        Keys are changed to be valid Python identifiers for easier use in string formatting.
        """
        params_dict = {}
        for crypto, model in self.fitted_models.items():
            params = model.params
            # Use clean keys (e.g., 'alpha_1' instead of 'alpha[1]')
            alpha = params.get('alpha[1]', 0)
            beta = params.get('beta[1]', 0)
            persistence = alpha + beta
            
            params_dict[crypto] = {
                'omega': params.get('omega', np.nan),
                'alpha_1': alpha,
                'beta_1': beta,
                'persistence': persistence,
                'half_life': np.log(0.5) / np.log(persistence) if persistence < 1 else np.inf
            }
        return pd.DataFrame(params_dict).T

    def forecast_volatility(self, horizon: int = 1) -> pd.DataFrame:
        """Forecast volatility for a given horizon."""
        forecasts_dict = {}
        for crypto, model in self.fitted_models.items():
            forecast = model.forecast(horizon=horizon, reindex=False)
            # Extract variance, convert to standard deviation (volatility)
            variance_forecast = forecast.variance.values[-1]
            volatility_forecast = np.sqrt(variance_forecast)
            forecasts_dict[crypto] = {f'Day_{i+1}_Vol': vol for i, vol in enumerate(volatility_forecast)}
        return pd.DataFrame(forecasts_dict).T

    def calculate_conditional_volatility(self) -> pd.DataFrame:
        """Calculate historical conditional volatility from the fitted models."""
        cond_vol = {crypto: model.conditional_volatility for crypto, model in self.fitted_models.items()}
        return pd.DataFrame(cond_vol)

