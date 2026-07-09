import streamlit as st

def apply():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&display=swap');
        .logo-row { display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem; }
        .logo-icon { font-size: 1.8rem; }
        .logo-text { font-family: Syne, sans-serif; font-size: 1.2rem; font-weight: 800; color: #00e5ff; }
        .page-header { padding: 1.5rem 0 1rem; border-bottom: 1px solid rgba(0,229,255,0.15); margin-bottom: 1.5rem; }
        .page-header h1 { font-family: Syne, sans-serif; font-size: 2rem; font-weight: 800; margin: 0;
            background: linear-gradient(135deg, #00e5ff, #7c3aed);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .page-header p { color: #6b7280; margin: 0.3rem 0 0; }
        .shield-card { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08);
            border-radius: 12px; padding: 1.2rem; margin-bottom: 1rem; }
        .metric-card { background: rgba(0,229,255,0.05); border: 1px solid rgba(0,229,255,0.15);
            border-radius: 12px; padding: 1.2rem; text-align: center; }
        .metric-num { font-family: Syne, sans-serif; font-size: 2rem; font-weight: 800; color: #00e5ff; }
        .metric-label { color: #6b7280; font-size: 0.85rem; }
        .alert-success { background: rgba(46,213,115,0.1); border: 1px solid rgba(46,213,115,0.3);
            color: #2ed573; border-radius: 10px; padding: 1rem; margin: 1rem 0; }
        .alert-danger { background: rgba(255,71,87,0.1); border: 1px solid rgba(255,71,87,0.3);
            color: #ff4757; border-radius: 10px; padding: 1rem; margin: 1rem 0; }
        .badge { display: inline-block; padding: 0.25rem 0.75rem; border-radius: 20px; font-size: 0.8rem; font-weight: 600; }
        .badge-success { background: rgba(46,213,115,0.15); color: #2ed573; }
        .badge-danger  { background: rgba(255,71,87,0.15);  color: #ff4757; }
        .badge-warn    { background: rgba(255,165,0,0.15);  color: #ffa500; }
    </style>
    """, unsafe_allow_html=True)