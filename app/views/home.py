# Landing page of the app.

import streamlit as st

import common
from common import html, t

common.apply_style(dark_page=True)
pages = st.session_state["_pages"]

html(f"<div class='hero'>{common.img('logo_primary_color.png', width=300)}"
     f"<div class='hero-t'>{t('hero_title')}</div></div>")
_, b1, b2, _ = st.columns([1.6, 1, 1, 1.6])
if b1.button(t("cta_check"), type="primary", width="stretch"):
    st.switch_page(pages["employee"])
if b2.button(t("cta_admin"), width="stretch"):
    st.switch_page(pages["dash"])
