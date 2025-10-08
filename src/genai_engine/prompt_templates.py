"""
Advanced Prompt Engineering Templates for Crypto Intelligence Platform
Demonstrates sophisticated prompt design for GenAI responses
This file is less critical now as we are using a template-based local model,
but it's kept for structure and potential future use with more powerful LLMs.
"""
from typing import Dict, List

# This class is currently not being used by the LocalResponseGenerator but is good practice to keep.
class PromptTemplateEngine:
    """
    Manages prompt templates for more advanced LLMs.
    """
    def __init__(self):
        # This would contain system prompts for models like GPT-4, Claude, or Gemini API
        self.system_prompts = {
            'analyst': "You are an expert cryptocurrency analyst...",
            'educator': "You are a statistical educator...",
            'risk_manager': "You are a quantitative risk manager..."
        }

# A dictionary of common, predefined questions that can be used for "Quick Action" buttons.
COMMON_QUERIES = {
    "explain_garch": "What is a GARCH model and how does it work?",
    "compare_volatility": "Compare the current volatility of Bitcoin, Ethereum, and Solana.",
    "predict_tomorrow": "What is the predicted volatility for tomorrow?",
    "ask_about_data": "Where does your data come from and how often is it updated?",
    "help": "What can you do?"
}

