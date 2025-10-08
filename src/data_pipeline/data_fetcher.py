"""
Advanced Data Fetching Module with Statistical Preprocessing
Implements robust data retrieval with quality checks and transformations
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Tuple
import warnings
import time

warnings.filterwarnings('ignore')

from config import CRYPTO_TICKERS, DATA_FETCH_CONFIG, PROCESSED_DATA_DIR


class CryptoDataFetcher:
    """
    Fetches and preprocesses cryptocurrency data with statistical rigor.
    Implements data quality checks, outlier detection, and transformation pipelines.
    """

    def __init__(self):
        self.tickers = CRYPTO_TICKERS
        self.raw_data = None
        self.returns_data = None
        self.log_returns_data = None

    def fetch_historical_data(self, period: str = None, interval: str = None) -> pd.DataFrame:
        """
        Fetch historical price data for all cryptocurrencies with robust error handling
        
        Args:
            period: Time period (e.g., '2y', '1y', '6mo')
            interval: Data interval (e.g., '1d', '1h')
        
        Returns:
            DataFrame with OHLCV data for all cryptos
        """
        period = period or DATA_FETCH_CONFIG['period']
        interval = interval or DATA_FETCH_CONFIG['interval']

        print("🔄 Fetching cryptocurrency data...")
        all_data = {}

        for name, ticker in self.tickers.items():
            try:
                # Rate limiting to avoid API throttling
                time.sleep(1)

                # Try using yf.download with better error handling
                print(f"Fetching {name} ({ticker})...")
                data = yf.download(ticker, period=period, interval=interval, progress=False, show_errors=False)

                if not data.empty and 'Close' in data.columns:
                    all_data[name] = data['Close']
                    print(f"✅ {name}: {len(data)} records fetched")
                else:
                    # Fallback: Try shorter period
                    print(f"⚠️ {name}: No data with {period}, trying 1 month...")
                    data = yf.download(ticker, period='1mo', interval=interval, progress=False, show_errors=False)

                    if not data.empty and 'Close' in data.columns:
                        all_data[name] = data['Close']
                        print(f"✅ {name}: {len(data)} records fetched (1 month)")
                    else:
                        print(f"❌ {name}: Could not fetch data")

            except Exception as e:
                print(f"❌ {name}: Error - {str(e)}")
                continue

        # If no data was fetched, create demo data
        if not all_data:
            print("\n⚠️ WARNING: Could not fetch data from Yahoo Finance!")
            print("📝 Creating sample demonstration data...")
            all_data = self._create_demo_data()

        self.raw_data = pd.DataFrame(all_data)
        return self.raw_data

    def _create_demo_data(self) -> Dict[str, pd.Series]:
        """
        Create realistic demo cryptocurrency data for demonstration
        
        Returns:
            Dictionary of demo price series
        """
        np.random.seed(42)

        # Create date range
        end_date = pd.Timestamp.now()
        start_date = end_date - timedelta(days=500)
        dates = pd.date_range(start=start_date, end=end_date, freq='D')

        demo_data = {}

        # Define realistic starting prices and volatilities
        crypto_params = {
            'Bitcoin': {'price': 30000, 'drift': 0.0008, 'volatility': 0.025},
            'Ethereum': {'price': 2000, 'drift': 0.0010, 'volatility': 0.030},
            'Solana': {'price': 100, 'drift': 0.0015, 'volatility': 0.040}
        }

        for name, params in crypto_params.items():
            if name in self.tickers:
                # Generate realistic price path using Geometric Brownian Motion
                returns = np.random.normal(params['drift'], params['volatility'], len(dates))
                price_path = params['price'] * np.exp(np.cumsum(returns))

                demo_data[name] = pd.Series(price_path, index=dates)

        print("✅ Demo data created successfully!")
        print(f"📊 Generated {len(dates)} days of realistic price data")
        print("ℹ️ This is simulated data for demonstration purposes")

        return demo_data

    def calculate_returns(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Calculate simple and log returns
        
        Returns:
            Tuple of (simple_returns, log_returns)
        """
        if self.raw_data is None or len(self.raw_data) == 0:
            raise ValueError("No data available. Call fetch_historical_data() first.")

        # Simple returns: (P_t - P_{t-1}) / P_{t-1}
        self.returns_data = self.raw_data.pct_change().dropna()

        # Log returns: ln(P_t / P_{t-1})
        self.log_returns_data = np.log(self.raw_data / self.raw_data.shift(1)).dropna()

        return self.returns_data, self.log_returns_data

    def detect_outliers(self, method: str = 'iqr', threshold: float = 3.0) -> Dict[str, pd.Series]:
        """
        Detect outliers using statistical methods
        
        Args:
            method: 'iqr' for IQR method or 'zscore' for Z-score method
            threshold: Threshold for outlier detection
        
        Returns:
            Dictionary of outlier masks for each crypto
        """
        if self.returns_data is None:
            self.calculate_returns()

        outliers = {}

        for col in self.returns_data.columns:
            if method == 'iqr':
                Q1 = self.returns_data[col].quantile(0.25)
                Q3 = self.returns_data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                outliers[col] = (self.returns_data[col] < lower_bound) | (self.returns_data[col] > upper_bound)

            elif method == 'zscore':
                z_scores = np.abs((self.returns_data[col] - self.returns_data[col].mean()) / self.returns_data[col].std())
                outliers[col] = z_scores > threshold

        return outliers

    def get_descriptive_statistics(self) -> pd.DataFrame:
        """
        Calculate comprehensive descriptive statistics
        
        Returns:
            DataFrame with statistical measures
        """
        if self.returns_data is None:
            self.calculate_returns()

        from scipy import stats

        stats_dict = {}

        for col in self.returns_data.columns:
            data = self.returns_data[col].dropna()

            stats_dict[col] = {
                'Mean': data.mean(),
                'Std Dev': data.std(),
                'Variance': data.var(),
                'Skewness': stats.skew(data),
                'Kurtosis': stats.kurtosis(data),
                'Min': data.min(),
                'Max': data.max(),
                'Median': data.median(),
                'Q1': data.quantile(0.25),
                'Q3': data.quantile(0.75),
                'IQR': data.quantile(0.75) - data.quantile(0.25),
                'Jarque-Bera': stats.jarque_bera(data)[0],
                'JB p-value': stats.jarque_bera(data)[1]
            }

        return pd.DataFrame(stats_dict).T

    def test_stationarity(self) -> Dict[str, Dict]:
        """
        Perform Augmented Dickey-Fuller test for stationarity
        
        Returns:
            Dictionary with ADF test results
        """
        from statsmodels.tsa.stattools import adfuller

        if self.returns_data is None:
            self.calculate_returns()

        results = {}

        for col in self.returns_data.columns:
            data = self.returns_data[col].dropna()
            adf_result = adfuller(data)

            results[col] = {
                'ADF Statistic': adf_result[0],
                'p-value': adf_result[1],
                'Critical Values': adf_result[4],
                'Is Stationary': adf_result[1] < 0.05
            }

        return results

    def save_processed_data(self):
        """Save processed data to disk"""
        try:
            if self.raw_data is not None and len(self.raw_data) > 0:
                self.raw_data.to_csv(PROCESSED_DATA_DIR / 'prices.csv')
            if self.returns_data is not None and len(self.returns_data) > 0:
                self.returns_data.to_csv(PROCESSED_DATA_DIR / 'returns.csv')
            if self.log_returns_data is not None and len(self.log_returns_data) > 0:
                self.log_returns_data.to_csv(PROCESSED_DATA_DIR / 'log_returns.csv')

            print("💾 Data saved successfully!")
        except Exception as e:
            print(f"⚠️ Error saving data: {str(e)}")

    def load_processed_data(self):
        """Load processed data from disk"""
        try:
            prices_file = PROCESSED_DATA_DIR / 'prices.csv'
            returns_file = PROCESSED_DATA_DIR / 'returns.csv'
            log_returns_file = PROCESSED_DATA_DIR / 'log_returns.csv'

            if prices_file.exists():
                self.raw_data = pd.read_csv(prices_file, index_col=0, parse_dates=True)
                print(f"✅ Loaded prices: {len(self.raw_data)} records")

            if returns_file.exists():
                self.returns_data = pd.read_csv(returns_file, index_col=0, parse_dates=True)
                print(f"✅ Loaded returns: {len(self.returns_data)} records")

            if log_returns_file.exists():
                self.log_returns_data = pd.read_csv(log_returns_file, index_col=0, parse_dates=True)
                print(f"✅ Loaded log returns: {len(self.log_returns_data)} records")

            if self.raw_data is not None and len(self.raw_data) > 0:
                print("✅ Data loaded successfully from cache!")
                return True
            else:
                print("⚠️ No valid cached data found. Will fetch fresh data...")
                return False

        except FileNotFoundError:
            print("⚠️ No processed data found. Fetching fresh data...")
            return False
        except Exception as e:
            print(f"⚠️ Error loading data: {str(e)}")
            return False


if __name__ == "__main__":
    # Test the data fetcher
    fetcher = CryptoDataFetcher()

    # Try to load cached data first
    if not fetcher.load_processed_data():
        # Fetch fresh data if no cache
        prices = fetcher.fetch_historical_data()
        print(f"\n📊 Fetched {len(prices)} days of data")

        # Calculate returns
        returns, log_returns = fetcher.calculate_returns()
        print(f"\n📈 Calculated returns for {len(returns.columns)} cryptocurrencies")

        # Save data
        fetcher.save_processed_data()

    # Get statistics
    stats = fetcher.get_descriptive_statistics()
    print("\n📊 Descriptive Statistics:")
    print(stats)

    # Test stationarity
    stationarity = fetcher.test_stationarity()
    print("\n🔍 Stationarity Tests:")
    for crypto, result in stationarity.items():
        print(f"{crypto}: Stationary = {result['Is Stationary']} (p-value: {result['p-value']:.4f})")

