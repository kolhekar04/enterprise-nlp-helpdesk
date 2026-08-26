import streamlit as st
from dotenv import load_dotenv

import database
import nlp_engine
import ui_components

# ---------------- UI & ENV CONFIG ----------------
st.set_page_config(
    page_title="Enterprise NLP Helpdesk", page_icon="🏢", layout="wide"
)
load_dotenv()

# Initialize Database
database.init_db()

# Initialize Models
llm, embeddings = nlp_engine.get_llm_and_embeddings()

# ---------------- SESSION STATE ----------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = nlp_engine.load_vector_store(embeddings)

# ---------------- MAIN UI & TABS ----------------
st.title("🏢 Enterprise NLP Helpdesk & Analytics")

tab1, tab2, tab3 = st.tabs(
    ["📥 Data Intake", "💬 RAG Chatbot", "📊 Database Dashboard"]
)

with tab1:
    ui_components.render_intake_tab(llm, embeddings)

with tab2:
    ui_components.render_chat_tab(llm)

with tab3:
    ui_components.render_dashboard_tab()