"""Entry point and page router for the Streamlit app (Phase 10).

Run from the repo root:  streamlit run app/streamlit_app.py
(Streamlit Community Cloud uses the same file as the main module.)

Each page is its own script: the home map in ``app/home.py`` and the rest in
``app/pages/``. Shared loaders and helpers are in ``app/common.py``.
"""

import streamlit as st

st.set_page_config(page_title="PA County Polarization", page_icon="🗳️", layout="wide")

pages = [
    st.Page("home.py", title="County Map", icon=":material/map:", default=True),
    st.Page("pages/1_County_Profile.py", title="County Profile", icon=":material/location_on:"),
    st.Page("pages/2_What_If.py", title="What-If Predictor", icon=":material/tune:"),
    st.Page("pages/3_Clusters.py", title="County Types", icon=":material/scatter_plot:"),
    st.Page("pages/4_Over_Time.py", title="Over Time", icon=":material/timeline:"),
    st.Page("pages/5_Models.py", title="Model Comparison", icon=":material/leaderboard:"),
    st.Page("pages/6_About.py", title="About & Method", icon=":material/info:"),
]
st.navigation(pages).run()
