"""
Local GenAI Response Generator (No API Key Required)
Uses semantic similarity and template-based generation with sentence transformers
"""
import numpy as np
from typing import Dict, List, Tuple
from sentence_transformers import SentenceTransformer, util

class LocalResponseGenerator:
    """
    Generates intelligent responses without external API calls
    Uses semantic search and template-based generation
    """
    
    def __init__(self):
        print("🔄 Loading local language model...")
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.knowledge_base = self._build_knowledge_base()
        self.knowledge_embeddings = self._embed_knowledge_base()
        print("✅ Model loaded successfully!")
        
    def _build_knowledge_base(self) -> List[Dict]:
        """Build a comprehensive knowledge base with various templates for crypto analysis."""
        return [
            {
                "topic": "GARCH Volatility Modeling",
                "keywords": ["garch", "alpha", "beta", "persistence", "interpret", "model"],
                "response_template": """
                **GARCH(1,1) Volatility Analysis for {crypto}:**

                The GARCH(1,1) model provides deep insights into {crypto}'s volatility behavior. Here's a breakdown of its key parameters:

                - **α (alpha_1):** At `{alpha_1:.4f}`, this shows the immediate impact of recent market shocks on volatility.
                - **β (beta_1):** At `{beta_1:.4f}`, this indicates how much past volatility influences current volatility (i.e., persistence).
                - **Persistence (α + β):** The sum is `{persistence:.4f}`. Since this is close to 1, it signifies that volatility shocks take a long time to die down.
                """,
                "action": None # No special action needed
            },
            {
                "topic": "Volatility Forecast",
                "keywords": ["predict", "forecast", "tomorrow", "next day", "what is the predicted volatility"],
                "response_template": """
                **Volatility Forecast for Tomorrow:**

                Based on the GARCH(1,1) model, here is the predicted daily volatility for the next trading day:

                - **Bitcoin (BTC):** `{btc_forecast:.4f}%`
                - **Ethereum (ETH):** `{eth_forecast:.4f}%`
                - **Solana (SOL):** `{sol_forecast:.4f}%`

                *Insight:* Currently, **{most_volatile}** is forecasted to be the most volatile, while **{least_volatile}** is the most stable. This is based on data up to {last_update_date}.
                """,
                "action": None
            },
            {
                "topic": "Risk Assessment",
                "keywords": ["risk", "risky", "safe", "invest", "good time", "value-at-risk"],
                "response_template": """
                **Disclaimer:** This is a statistical risk assessment, not financial advice.

                **Risk Assessment for {crypto}:**

                - **Value-at-Risk (95% VaR):** For a ${portfolio_value:,.0f} portfolio, there's a 5% chance of losing more than **${var_dollar:,.2f}** in a single day.
                - **Forecasted Volatility:** Tomorrow's predicted volatility is `{forecast:.4f}%`, which is currently **{comparison_to_avg}** its historical average.

                *Interpretation:* A state of `{risk_level}` volatility suggests that price swings could be significant.
                """,
                "action": None
            },
            {
                "topic": "Volatility Trend Visualization",
                "keywords": ["plot", "chart", "visualize", "trend", "show me the forecast"],
                "response_template": "Certainly! Here is the 7-day volatility forecast chart for {crypto}:",
                "action": "plot_forecast"  # Special action to trigger plotting
            },
            {
                "topic": "Bot Capabilities",
                "keywords": ["help", "what can you do", "features", "explain your method", "capabilities"],
                "response_template": """
                **My Capabilities:**

                As a specialized financial AI, I can help you with:

                1.  **Volatility Forecasting:** Using GARCH models to predict next-day volatility.
                2.  **Risk Assessment:** Calculating Value-at-Risk (VaR) to quantify potential losses.
                3.  **Trend Visualization:** Plotting volatility forecasts directly in the chat.
                4.  **Model Explanation:** Explaining the statistical models I use.
                """,
                "action": None
            }
        ]
    
    def _embed_knowledge_base(self) -> np.ndarray:
        """Create semantic embeddings for the knowledge base."""
        texts = [f"{item['topic']}: {' '.join(item['keywords'])}" for item in self.knowledge_base]
        return self.model.encode(texts, convert_to_tensor=True)

    def find_relevant_template(self, query: str) -> Tuple[Dict, float]:
        """Find the most relevant template using cosine similarity."""
        if not query: return None, 0.0
        
        query_embedding = self.model.encode(query, convert_to_tensor=True)
        similarities = util.cos_sim(query_embedding, self.knowledge_embeddings)[0]
        
        top_result_index = similarities.argmax()
        top_score = similarities[top_result_index].item()
        
        return (self.knowledge_base[top_result_index], top_score) if top_score > 0.4 else (None, top_score)

    def generate_response(self, query: str, context: Dict = None) -> Tuple[str, str]:
        """
        Generate an intelligent response.
        Returns a tuple of (response_text, action_to_take).
        """
        context = context or {}
        template_item, _ = self.find_relevant_template(query)
        
        if not template_item:
            return "I'm not sure how to answer that. Please ask about volatility, risk, or model comparisons.", None
        
        try:
            response_text = template_item['response_template'].format(**context)
            action = template_item.get('action') # Get the action, defaults to None
            return response_text, action
        except KeyError as e:
            missing_key = str(e).strip("'")
            error_message = f"I'm sorry, the data required to answer that ('{missing_key}') hasn't been calculated correctly. Please check the data pipeline."
            return error_message, None

