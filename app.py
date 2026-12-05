
import streamlit as st
import pandas as pd
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re
from ats_checker import run_ats_check, render_ats_report

from interview_monitoring import show_interview_page


st.set_page_config(
    page_title="Hire Path",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==============================
# NAVIGATION - FIXED
# ==============================

if "navigation" not in st.session_state:
    st.session_state["navigation"] = "Home"

# Apply page navigation before creating the radio widget
if "next_page" in st.session_state:
    next_page = st.session_state.pop("next_page")
    st.session_state["navigation"] = next_page


# ==============================
# DESIGN
# ==============================

st.markdown("""
<style>
    .stApp {
        background-color: #F5F7FB;
    }

    [data-testid="stSidebar"] {
        background-color: #172554;
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    .main-header {
        background: linear-gradient(120deg, #172554, #2563EB);
        padding: 35px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }

    .main-header h1 {
        color: white;
        font-size: 36px;
    }

    .main-header p {
        color: #DBEAFE;
        font-size: 16px;
    }

    .service-card {
        background-color: white;
        padding: 22px;
        border-radius: 15px;
        border: 1px solid #E2E8F0;
        min-height: 170px;
        margin-bottom: 15px;
    }

    .service-card h3 {
        color: #172554;
    }

    .service-card p {
        color: #64748B;
    }

    [data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }

    .footer {
        text-align: center;
        color: #94A3B8;
