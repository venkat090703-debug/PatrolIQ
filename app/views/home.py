"""Home: the SPD (States Patrol Delta) launch screen - a blue command-centre hero and one card per module.

Only navigation lives here: every card is a link to its page, drawn in that page's own colour.
"""
import streamlit as st

from app_utils import PAGES, load_summary, nav_card, page_theme
from theme import HOME_CSS

page_theme("blue")
st.markdown(HOME_CSS, unsafe_allow_html=True)
s = load_summary()

# animated radar emblem (sweep + blips); the page background carries the large radar and city grid
EMBLEM = """
<svg viewBox="0 0 156 156" aria-hidden="true">
  <defs>
    <radialGradient id="eg" cx=".5" cy=".5" r=".5"><stop offset="0" stop-color="#1f5fd6" stop-opacity=".55"/>
      <stop offset="1" stop-color="#0a1a44" stop-opacity=".95"/></radialGradient>
    <linearGradient id="es" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#4f9dff" stop-opacity="0"/>
      <stop offset="1" stop-color="#9dc8f7" stop-opacity=".85"/></linearGradient>
  </defs>
  <circle cx="78" cy="78" r="74" fill="url(#eg)" stroke="#f2c14e" stroke-width="2.5"/>
  <circle cx="78" cy="78" r="52" stroke="#4f9dff" stroke-opacity=".45" fill="none"/>
  <circle cx="78" cy="78" r="30" stroke="#4f9dff" stroke-opacity=".45" fill="none"/>
  <path d="M8 78h140M78 8v140" stroke="#4f9dff" stroke-opacity=".3"/>
  <g class="sweep"><path d="M78 78L148 78A70 70 0 0 0 127.5 28.5Z" fill="url(#es)" opacity=".55"/>
    <line x1="78" y1="78" x2="148" y2="78" stroke="#cce3fd" stroke-width="2"/></g>
  <circle class="blip" cx="110" cy="52" r="5" fill="#ff6b6b"/>
  <circle class="blip b2" cx="52" cy="104" r="4.5" fill="#f2c14e"/>
  <circle class="blip" cx="96" cy="112" r="3.5" fill="#9dc8f7"/>
  <circle cx="78" cy="78" r="5" fill="#f2c14e"/>
</svg>"""
EMBLEM = " ".join(EMBLEM.split())  # one line, so markdown never reads indentation as a code block

st.markdown(
    f'<div class="piq-sweep"></div><div class="piq-home"><div class="piq-emblem">{EMBLEM}</div>'
    f'<div class="eyebrow"><span class="piq-dot"></span>Smart safety analytics · Chicago</div>'
    f'<h1>SP<span class="iq">D</span></h1>'
    f'<div class="expand"><b>S</b>tates <i>·</i> <b>P</b>atrol <i>·</i> <b>D</b>elta</div>'
    f'<p class="tag">Crime intelligence learned from <b>{s["total_crimes"]:,}</b> incidents. '
    f'Choose a module to begin.</p></div>'
    f'<div class="piq-divider"><span>Modules</span></div>', unsafe_allow_html=True)

for i, (col, page) in enumerate(zip(st.columns(len(PAGES)), PAGES), start=1):
    with col:
        nav_card(i, page)
