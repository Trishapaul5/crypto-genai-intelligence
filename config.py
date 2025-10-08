"""
Configuration file for Crypto GenAI Intelligence Platform
Author: Statistics Student | Advanced Financial Analytics
"""
import os
from pathlib import Path

# Project Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
STATISTICAL_MODELS_DIR = MODELS_DIR / "statistical"
EMBEDDINGS_DIR = MODELS_DIR / "embeddings"

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, STATISTICAL_MODELS_DIR, EMBEDDINGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Cryptocurrency Configuration (Focused on BTC, ETH, SOL)
CRYPTO_TICKERS = {
    'Bitcoin': 'BTC-USD',
    'Ethereum': 'ETH-USD',
    'Solana': 'SOL-USD'
}

# Statistical Model Parameters
GARCH_CONFIG = {
    'p': 1,  # ARCH term
    'q': 1,  # GARCH term
    'dist': 'normal',  # Distribution: normal, t, skewt
    'vol': 'Garch'
}

VAR_CONFIG = {
    'confidence_level': 0.95,
    'holding_period': 1
}

MONTE_CARLO_CONFIG = {
    'simulations': 10000,
    'time_horizon': 30,  # days
    'random_seed': 42
}

# GenAI Configuration (Local - No API Key Required)
GENAI_CONFIG = {
    'model_name': 'sentence-transformers/all-MiniLM-L6-v2',
    'max_response_length': 500,
    'temperature': 0.7,
    'context_window': 3
}

# Prompt Engineering Templates
SYSTEM_PROMPTS = {
    'analyst': """You are an expert cryptocurrency analyst with deep knowledge in:
    - Time series analysis and volatility modeling (GARCH, EGARCH)
    - Risk metrics (VaR, CVaR, Expected Shortfall)
    - Statistical inference and hypothesis testing
    - Monte Carlo simulations and stochastic modeling
    - Portfolio optimization and diversification strategies
    
    Always provide data-driven insights with statistical rigor.""",

    'educator': """You are a statistical educator explaining complex financial concepts.
    Break down technical concepts into understandable explanations while maintaining
    mathematical accuracy. Use analogies and real-world examples.""",

    'risk_manager': """You are a quantitative risk manager. Focus on:
    - Downside risk assessment
    - Tail risk analysis
    - Stress testing scenarios
    - Correlation and dependency structures
    Provide actionable risk management recommendations."""
}

# Dashboard Configuration
DASHBOARD_CONFIG = {
    'refresh_interval': 300,  # seconds
    'chart_height': 400,
    'color_scheme': {
        'positive': '#00FF00',
        'negative': '#FF0000',
        'neutral': '#FFA500',
        'background': '#0E1117'
    }
}

# Data Fetching Configuration
DATA_FETCH_CONFIG = {
    'period': '2y',  # 2 years of historical data
    'interval': '1d',  # Daily data
    'auto_adjust': True
}

