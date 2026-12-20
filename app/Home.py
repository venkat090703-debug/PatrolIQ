"""SPD - States Patrol Delta: smart safety analytics (Streamlit entry point).

Run locally:   streamlit run app/Home.py
"""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="SPD · States Patrol Delta", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="collapsed")

from app_utils import PAGES, warm_up  # noqa: E402

warm_up()  # preload data and page themes in the background, so the first visit to each page is fast
st.logo(str(Path(__file__).parent / "assets" / "logo.svg"), size="large")

pages = [st.Page("views/home.py", title="Home", icon=":material/space_dashboard:", default=True)]
pages += [st.Page(p["path"], title=p["title"], icon=p["nav_icon"]) for p in PAGES]
st.navigation(pages, position="top").run()
