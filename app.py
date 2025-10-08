"""
Advanced Cryptocurrency Intelligence Platform with GenAI
Author: Statistics Student | Quantitative Finance Analyst
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path

# --- Setup and Initialization ---
# Add src directory to Python path to find custom modules
sys.path.append(str(Path(__file__).resolve().parents[0]))

from src.data_pipeline.data_fetcher import CryptoDataFetcher
from src.statistical_models.garch_analyzer import GARCHAnalyzer
from src.statistical_models.var_calculator import VaRCalculator
from src.genai_engine.prompt_templates import COMMON_QUERIES
from src.genai_engine.response_generator import LocalResponseGenerator
from config import CRYPTO_TICKERS

# --- Page Configuration ---
st.set_page_config(
    page_title="Crypto GenAI Intelligence Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem; font-weight: 700;
        background: linear-gradient(120deg, #1e3c72 0%, #2a5298 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .stChatMessage {
        border-radius: 10px; padding: 1rem; margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# --- Caching and System Initialization ---
@st.cache_resource
def initialize_system():
    """
    Loads all necessary data and pre-trains all models.
    This function runs only once and caches the results.
    """
    with st.spinner("Initializing system... Fetching data and training models..."):
        fetcher = CryptoDataFetcher()
        if not fetcher.load_processed_data():
            fetcher.fetch_historical_data()
            fetcher.calculate_returns()
            fetcher.save_processed_data()

        garch_analyzer = GARCHAnalyzer(fetcher.returns_data)
        garch_analyzer.fit_garch_models()

        response_generator = LocalResponseGenerator()
    return fetcher, garch_analyzer, response_generator

# --- Main Application ---
st.markdown('<h1 class="main-header">🤖 Crypto GenAI Intelligence Platform</h1>', unsafe_allow_html=True)

# Sidebar for user controls
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/bitcoin.png", width=80)
    st.title("Control Panel")
    selected_crypto = st.selectbox("Select Cryptocurrency", list(CRYPTO_TICKERS.keys()))
    portfolio_value = st.number_input("Portfolio Value ($)", min_value=1000, value=100000, step=10000)
    confidence_level = st.slider("VaR Confidence Level", 0.90, 0.99, 0.95, 0.01)

# Initialize all core components
try:
    fetcher, garch_analyzer, response_generator = initialize_system()
except Exception as e:
    st.error(f"❌ **Critical Error during Initialization:** {str(e)}")
    st.stop()

# --- Helper Functions for Plotting ---
def generate_forecast_plot(crypto, horizon=7):
    """Generates a Plotly chart for the volatility forecast."""
    forecast_data = garch_analyzer.forecast_volatility(horizon=horizon)
    vol_forecast = forecast_data.loc[crypto].values
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[f"Day {i+1}" for i in range(horizon)],
        y=vol_forecast,
        mode='lines+markers',
        name='Forecasted Volatility'
    ))
    fig.update_layout(
        title=f"{horizon}-Day Volatility Forecast for {crypto}",
        xaxis_title="Forecast Horizon",
        yaxis_title="Volatility (%)",
        template="plotly_white"
    )
    return fig

# --- Chatbot Context and Logic ---
def build_chatbot_context():
    """Gathers all necessary data from analyses to provide context to the chatbot."""
    context = {'crypto': selected_crypto, 'portfolio_value': portfolio_value}
    try:
        garch_params = garch_analyzer.get_model_parameters().loc[selected_crypto].to_dict()
        context.update(garch_params)
        forecasts = garch_analyzer.forecast_volatility(horizon=1)
        latest_vols = garch_analyzer.calculate_conditional_volatility().iloc[-1]
        context.update({
            'btc_forecast': forecasts.loc['Bitcoin', 'Day_1_Vol'],
            'eth_forecast': forecasts.loc['Ethereum', 'Day_1_Vol'],
            'sol_forecast': forecasts.loc['Solana', 'Day_1_Vol'],
            'most_volatile': latest_vols.idxmax(),
            'least_volatile': latest_vols.idxmin(),
            'last_update_date': fetcher.raw_data.index[-1].strftime('%Y-%m-%d')
        })
        var_calc = VaRCalculator(fetcher.returns_data, confidence_level=confidence_level)
        var_data = var_calc.calculate_historical_var(portfolio_value).loc[selected_crypto]
        avg_vol = fetcher.returns_data[selected_crypto].std() * 100
        forecast = forecasts.loc[selected_crypto, 'Day_1_Vol']
        context.update({
            'var_dollar': var_data.get('VaR ($)', 'N/A'),
            'forecast': forecast, 'avg_vol': avg_vol,
            'comparison_to_avg': "above" if forecast > avg_vol else "below",
            'risk_level': "elevated" if forecast > avg_vol * 1.1 else "normal"
        })
    except Exception as e:
        st.toast(f"Warning: Could not build full chatbot context. Error: {e}", icon="⚠️")
    return context

def handle_chat_message(prompt):
    """Adds user message, gets bot response, and updates chat history."""
    st.session_state.messages.append({"role": "user", "content": prompt})
    context = build_chatbot_context()
    response_text, action = response_generator.generate_response(prompt, context)
    
    st.session_state.messages.append({"role": "assistant", "content": response_text})

    if action == "plot_forecast":
        fig = generate_forecast_plot(selected_crypto)
        st.session_state.messages.append({"role": "assistant", "chart": fig})

# --- UI Layout ---
tab_titles = ["💬 Chatbot", "📊 Dashboard & Reports"]
tabs = st.tabs(tab_titles)

with tabs[0]:
    st.header("💬 GenAI Financial Analyst Chatbot")
    if "messages" not in st.session_state:
        st.session_state["messages"] = [{"role": "assistant", "content": f"Hello! All models are trained. How can I help you analyze {selected_crypto}?"}]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if "content" in msg:
                # Use st.markdown() to correctly render formatted text
                st.markdown(msg["content"])
            if "chart" in msg:
                st.plotly_chart(msg["chart"], use_container_width=True)

    st.write("---")
    cols = st.columns(4)
    if cols[0].button("Predict Volatility", use_container_width=True):
        handle_chat_message(COMMON_QUERIES["predict_tomorrow"])
        st.rerun()
    if cols[1].button("Show Volatility Trend", use_container_width=True):
        handle_chat_message("Plot the 7-day volatility forecast")
        st.rerun()
    if cols[2].button("Explain GARCH", use_container_width=True):
        handle_chat_message(COMMON_QUERIES["explain_garch"])
        st.rerun()
    if cols[3].button("Help", use_container_width=True):
        handle_chat_message(COMMON_QUERIES["help"])
        st.rerun()

with tabs[1]:
    st.header(f"📊 Market Overview for {selected_crypto}")
    st.plotly_chart(px.line(fetcher.raw_data[selected_crypto], title=f"{selected_crypto} Price History"), use_container_width=True)
    st.header("Deep Dive Analytics")
    with st.expander("📈 Volatility & Return Analysis"):
        st.subheader("30-Day Rolling Volatility")
        st.line_chart((fetcher.returns_data[selected_crypto].rolling(window=30).std() * 100).dropna(), use_container_width=True)
        st.subheader("Distribution of Daily Returns")
        st.plotly_chart(px.histogram(fetcher.returns_data[selected_crypto], nbins=100, title=f"{selected_crypto} Daily Returns Distribution"), use_container_width=True)
    with st.expander("🔗 Correlation and Dependency"):
        st.subheader("Asset Correlation Matrix")
        corr_matrix = fetcher.returns_data.corr()
        fig_corr = go.Figure(data=go.Heatmap(z=corr_matrix, x=corr_matrix.columns, y=corr_matrix.columns, colorscale='RdBu', zmid=0, text=corr_matrix.values, texttemplate="%{text:.2f}"))
        st.plotly_chart(fig_corr, use_container_width=True)
    with st.expander("🔬 Statistical Tests and Model Reports"):
        st.subheader("GARCH(1,1) Model Parameters")
        st.dataframe(garch_analyzer.get_model_parameters())
        st.subheader("Stationarity Tests (Augmented Dickey-Fuller)")
        st.dataframe(pd.DataFrame(fetcher.test_stationarity()).T)

if prompt := st.chat_input("Ask a question..."):
    handle_chat_message(prompt)
    st.rerun()

