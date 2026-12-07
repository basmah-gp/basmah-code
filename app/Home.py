# Entry point of the BASMAH web app (Streamlit): navigation and sidebar.

from pathlib import Path

import streamlit as st

import common
from common import t

APP = Path(__file__).resolve().parent
st.set_page_config(page_title="BASMAH بصمة", page_icon=str(APP / "assets" / "favicon.png"),
                   layout="wide", initial_sidebar_state="expanded")
common.lang()

pages = {
    "home": st.Page("views/home.py", title=t("nav_home"), icon=":material/home:", default=True),
    "employee": st.Page("views/employee.py", title=t("nav_employee"), icon=":material/shield:",
                        url_path="employee"),
    "dash": st.Page("views/dashboard.py", title=t("nav_dash"), icon=":material/monitoring:",
                    url_path="dashboard"),
    "inc": st.Page("views/incidents.py", title=t("nav_inc"), icon=":material/list_alt:",
                   url_path="incidents"),
    "docs": st.Page("views/documents.py", title=t("nav_docs"), icon=":material/description:",
                    url_path="documents"),
}
st.session_state["_pages"] = pages
nav = st.navigation(list(pages.values()), position="hidden")

with st.sidebar:
    common.html(f"<div style='padding:.2rem .3rem .6rem'>{common.img('icon_white.png', width=64)}</div>")
    common.html(f"<div class='side-label'>{t('sec_employee')}</div>")
    st.page_link(pages["home"])
    st.page_link(pages["employee"])
    common.html(f"<div class='side-label'>{t('sec_admin')}</div>")
    st.page_link(pages["dash"])
    st.page_link(pages["inc"])
    st.page_link(pages["docs"])
    st.write("")
    st.radio(t("language"), ["ar", "en"], key="lang", horizontal=True,
             format_func=lambda x: "العربية" if x == "ar" else "English")
    if st.session_state.get("admin_ok"):
        if st.button(t("logout"), width="stretch"):
            st.session_state["admin_ok"] = False
            st.rerun()

nav.run()
