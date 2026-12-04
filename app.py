import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="Hệ thống Dự báo Khách hàng Rời bỏ",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== PREMIUM DASHBOARD CSS ====================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

div[data-testid="stDecoration"] { display: none; }
footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

.stApp {
    background-color: #f1f5f9;
}

.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
    border-radius: 16px;
    padding: 1.75rem 2rem;
    color: #ffffff;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px -5px rgba(30, 58, 138, 0.25);
}
.hero-banner h1 {
    font-size: 1.75rem;
    font-weight: 800;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.02em;
    color: #ffffff;
}
.hero-banner p {
    font-size: 0.95rem;
    color: #cbd5e1;
    margin: 0 0 1rem 0;
}
.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.hero-badge {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.22);
    backdrop-filter: blur(6px);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #f8fafc;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background-color: #e2e8f0;
    padding: 5px;
    border-radius: 12px;
    width: fit-content;
    margin-bottom: 1.25rem;
}
.stTabs [data-baseweb="tab"] {
    height: 40px;
    padding: 0 22px;
    border-radius: 9px;
    font-weight: 600;
    font-size: 0.9rem;
    color: #475569;
    background-color: transparent;
    border: none;
}
.stTabs [aria-selected="true"] {
    background-color: #ffffff !important;
    color: #1d4ed8 !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
}
.stTabs [data-baseweb="tab-highlight"] { display: none; }

.kpi-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 1.15rem 1.35rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
    height: 100%;
}
.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
}
.kpi-accent-blue { border-top: 4px solid #2563eb; }
.kpi-accent-red { border-top: 4px solid #dc2626; }
.kpi-accent-amber { border-top: 4px solid #d97706; }
.kpi-accent-green { border-top: 4px solid #16a34a; }
.kpi-label {
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748b;
    margin-bottom: 0.4rem;
}
.kpi-value {
    font-size: 1.75rem;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.2;
}
.kpi-sub {
    font-size: 0.82rem;
    color: #64748b;
    margin-top: 0.3rem;
    font-weight: 500;
}

div[data-testid="stForm"] {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 1.6rem;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
}
.form-section-title {
    font-size: 0.82rem;
    font-weight: 700;
    color: #1d4ed8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding-bottom: 0.5rem;
    margin-bottom: 0.85rem;
    border-bottom: 2px solid #eff6ff;
}

.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.15s ease !important;
}

.policy-box {
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-top: 1rem;
    font-size: 0.92rem;
    line-height: 1.55;
}
.policy-high {
    background: #fef2f2;
    border: 1px solid #fecaca;
    border-left: 5px solid #dc2626;
    color: #7f1d1d;
}
.policy-med {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 5px solid #d97706;
    color: #78350f;
}
.policy-low {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-left: 5px solid #16a34a;
    color: #14532d;
}
.policy-title {
    font-weight: 700;
    font-size: 0.95rem;
    margin-bottom: 0.3rem;
}

.driver-card-risk {
    background-color: #ffffff;
    border: 1px solid #fee2e2;
    border-left: 4px solid #ef4444;
    border-radius: 10px;
    padding: 11px 15px;
    margin-bottom: 9px;
    font-size: 0.9rem;
    color: #334155;
    box-shadow: 0
