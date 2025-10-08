🚀 Cryptocurrency GenAI Intelligence Platform
Advanced Statistical Analysis & AI-Powered Investment Insights
A sophisticated cryptocurrency analysis platform that combines advanced statistical modeling with local GenAI capabilities. Designed to showcase expertise in quantitative finance, time series analysis, and modern AI technologies — ideal for data science, analytics, and financial engineering roles.

🎯 Project Highlights
Technical Stack

Statistical Models: GARCH(1,1), EGARCH, GJR-GARCH, Value-at-Risk (VaR), Monte Carlo Simulations
GenAI Integration: Local LLM with Sentence Transformers (no API key required)
Data Pipeline: Real-time cryptocurrency data fetching and preprocessing
Visualization: Interactive Plotly dashboards
Framework: Streamlit for production-ready web interface

Key Features

✅ Advanced Volatility Forecasting with GARCH models
✅ Comprehensive Risk Assessment (VaR/CVaR)
✅ Monte Carlo Simulations with multiple stochastic processes
✅ GenAI-Powered Chat for natural language analysis
✅ Real-time Data Processing from Yahoo Finance
✅ Professional Statistical Reports with downloadable outputs


📊 Statistical Methodologies
1. GARCH Volatility Modeling

Implements GARCH(1,1), EGARCH, GJR-GARCH
Captures volatility clustering in cryptocurrency markets
Multi-day ahead forecasts
Comprehensive model diagnostics (Ljung-Box, ARCH-LM tests)

2. Risk Analytics

Historical VaR (non-parametric)
Parametric VaR (Normal & Student-t distributions)
CVaR (Expected Shortfall)
Portfolio VaR for multi-asset risk

3. Monte Carlo Simulation

Geometric Brownian Motion (GBM)
Jump-Diffusion Models for sudden price movements
GARCH-based simulations for time-varying volatility
Scenario analysis & stress testing

4. GenAI Engine

Semantic Search with Sentence-Transformers
Prompt Engineering with advanced templates
Chain-of-Thought multi-step reasoning
Context-aware responses with conversation history
Fully local processing (no API dependencies)


🚀 Quick Start Guide
Prerequisites

Python 3.8+
pip (Python package manager)

Installation
# Clone the repository
git clone <repo-url>
cd crypto-genai-intelligence

# Install dependencies
pip install -r requirements.txt

Run the Application
streamlit run app.py

Access the Dashboard
Open your browser at: http://localhost:8501
📁 Project Structure
crypto-genai-intelligence/
│
├── app.py                      # Main Streamlit application
├── config.py                   # Configuration settings
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
│
├── data/
│   ├── raw/                    # Raw data storage
│   └── processed/              # Cleaned datasets
│       ├── prices.csv
│       ├── returns.csv
│       └── log_returns.csv
│
├── models/
│   ├── statistical/            # Fitted statistical models
│   │   ├── garch_models.pkl
│   │   └── var_models.pkl
│   └── embeddings/             # GenAI embeddings
│       └── crypto_knowledge_base.pkl
│
└── src/
    ├── data_pipeline/
    │   ├── data_fetcher.py
    │   └── preprocessor.py
    │
    ├── statistical_models/
    │   ├── garch_analyzer.py
    │   ├── var_calculator.py
    │   ├── monte_carlo.py
    │   └── copula_modeling.py
    │
    ├── genai_engine/
    │   ├── prompt_templates.py
    │   ├── response_generator.py
    │   └── chain_orchestrator.py
    │
    └── visualization/
        └── dashboard_components.py

💡 Usage Examples

Volatility Analysis
from src.statistical_models.garch_analyzer import GARCHAnalyzer

analyzer = GARCHAnalyzer(returns_data)
analyzer.fit_garch_models()
forecasts = analyzer.forecast_volatility(horizon=5)
print(forecasts)


Risk Assessment
from src.statistical_models.var_calculator import VaRCalculator

var_calc = VaRCalculator(returns_data, confidence_level=0.95)
var_metrics = var_calc.calculate_historical_var(portfolio_value=100000)
print(var_metrics)


Monte Carlo Simulation
from src.statistical_models.monte_carlo import MonteCarloSimulator

simulator = MonteCarloSimulator(returns_data, prices_data)
paths = simulator.geometric_brownian_motion('Bitcoin', n_simulations=10000, time_horizon=30)
stats = simulator.calculate_simulation_statistics(paths)
print(stats)


GenAI Query
from src.genai_engine.response_generator import LocalResponseGenerator

generator = LocalResponseGenerator()
response = generator.generate_response(
    query="What does high GARCH persistence mean for Bitcoin risk?",
    context={'persistence': 0.95, 'volatility': 2.5}
)
print(response)



📊 Dashboard Features



Tab
Features



Market Overview
Real-time prices, interactive charts, Sharpe ratio, drawdowns


Volatility Analysis
GARCH parameters, conditional volatility, multi-day forecasts


Risk Metrics
Historical/Parametric/CVaR, portfolio diversification, marginal VaR


Monte Carlo Simulations
Configurable simulations, multiple models, confidence intervals


GenAI Chat
Context-aware AI chat, semantic search, conversation history


Statistical Reports
Descriptive statistics, ADF tests, correlation heatmaps, CSV export


🎓 Educational & Portfolio Value

Statistics Students: Time series modeling, risk management, Monte Carlo methods
Data Science Interviews: End-to-end ML pipeline, statistical programming, GenAI integration
Portfolio/Resume: Showcases production-ready code, modular design, interactive dashboards

🔧 Customization Guide

Add New Cryptocurrencies: Update CRYPTO_TICKERS in config.py
Adjust Model Parameters: Edit GARCH_CONFIG in config.py
Customize GenAI Responses: Modify or add templates in src/genai_engine/prompt_templates.py

📈 Performance Metrics

Data fetching: 5–10s for 2 years of data
GARCH fitting: 2–3s per crypto
Monte Carlo (10,000 sims): 3–5s
GenAI response: <1s (local)

🎯 Resume/Portfolio Highlights
Technical Skills:

Statistical Modeling (GARCH, VaR, Monte Carlo)
Python (NumPy, Pandas, SciPy, Statsmodels, arch)
Machine Learning & GenAI (Sentence Transformers, Semantic Search)
Data Visualization (Plotly, interactive dashboards)
Financial Knowledge (Risk Management, Portfolio Optimization)

Key Achievements:

Production-ready cryptocurrency intelligence platform
Implemented advanced statistical models from scratch
Integrated fully local GenAI engine
Interactive dashboard with 6 analysis modules
Demonstrates quantitative finance & data science expertise

🐛 Troubleshooting



Issue
Solution



ModuleNotFoundError: arch
pip install arch --upgrade


Data fetching fails
Check internet connection; Yahoo Finance rate limits may apply


GARCH warnings
Ensure >100 data points


Slow simulations
Reduce Monte Carlo iterations or use cached results


📚 References & Resources

Engle, R.F. (1982). Autoregressive Conditional Heteroscedasticity
Bollerslev, T. (1986). Generalized Autoregressive Conditional Heteroskedasticity
Artzner et al. (1999). Coherent Measures of Risk
Python libraries: arch, statsmodels, sentence-transformers, streamlit

🤝 Contributing
This is a portfolio/educational project. Suggestions and improvements are welcome!
📄 License
MIT License – Free for educational and portfolio use
👤 Author
TRISHA PAUL| Msc Big Data Analytics 


Focus: Time Series Analysis, Risk Management, GenAI  
Skills: Python, Statistical Modeling, ML, Financial Analytics  
Career Goal: Data Science, Quantitative Analysis, Financial Engineering

🎓 Project Alignment with KPMG JD

✅ GenAI Awareness: Local LLM, semantic search, prompt engineering
✅ Python Proficiency: Advanced use of NumPy, Pandas, statistical libraries
✅ Statistical Knowledge: GARCH, VaR, Monte Carlo, hypothesis testing
✅ Data Visualization: Interactive dashboards, professional UI
✅ Business Context: Risk management, investment analytics
✅ Problem Solving: End-to-end solution from data to insights

📧 Contact

Email: trishapaul2502@gmail.com


  
⭐ Star this project if you find it useful! ⭐  
Built with ❤️ and ☕  
