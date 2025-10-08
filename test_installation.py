"""Test script to verify installation"""
import sys

def test_imports():
    print("Testing imports...")
    try:
        import pandas as pd
        print("✅ pandas")
        import numpy as np
        print("✅ numpy")
        import yfinance as yf
        print("✅ yfinance")
        from arch import arch_model
        print("✅ arch")
        import streamlit as st
        print("✅ streamlit")
        from sentence_transformers import SentenceTransformer
        print("✅ sentence-transformers")
        import plotly.graph_objects as go
        print("✅ plotly")
        print("\n🎉 All imports successful!")
        return True
    except Exception as e:
        print(f"\n❌ Import failed: {e}")
        return False

def test_data_fetch():
    print("\nTesting data fetch...")
    try:
        import yfinance as yf
        btc = yf.Ticker("BTC-USD")
        hist = btc.history(period="5d")
        print(f"✅ Fetched {len(hist)} days of Bitcoin data")
        return True
    except Exception as e:
        print(f"❌ Data fetch failed: {e}")
        return False

def test_model_loading():
    print("\nTesting GenAI model...")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        print("✅ GenAI model loaded successfully")
        return True
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

if __name__ == "__main__":
    print("="*60)
    print("CRYPTO GENAI PLATFORM - INSTALLATION TEST")
    print("="*60)
    
    all_passed = True
    all_passed &= test_imports()
    all_passed &= test_data_fetch()
    all_passed &= test_model_loading()
    
    print("\n" + "="*60)
    if all_passed:
        print("🎉 ALL TESTS PASSED! Ready to run the application.")
        print("\nNext step: streamlit run app.py")
    else:
        print("❌ Some tests failed. Please check error messages above.")
    print("="*60)

