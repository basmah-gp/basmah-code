# Employee page: checks a prompt before it is sent to an AI tool.

import streamlit as st

import common
from basma import incidents
from common import STATUS, html, icon, t

common.apply_style()
html(f"<div class='b-title'>{t('emp_title')}</div>")

with st.container(border=True):
    tool = st.selectbox(t("tool"), ["ChatGPT", "Claude", "Gemini"])
    prompt = st.text_area(t("prompt"), height=280, placeholder=t("prompt_ph"))
    go = st.button(t("check_send"), type="primary")
if go and prompt.strip():
    with st.spinner(t("loading")):
        eng = common.get_engine()
        st.session_state["last"] = eng.check(prompt, user_ref="employee-demo", ai_tool=tool)
        st.session_state["last_tool"] = tool
        st.session_state.pop("choice", None)

r = st.session_state.get("last")
if r:
    eng = common.get_engine()
    a = r["action"]
    s = STATUS[a]
    ic = {"SAFE": "check", "WARN": "alert", "BLOCK": "ban"}[a]
    reasons = "".join(f"<div>{x}</div>" for x in common.reasons_ui(r, eng))
    html(f"<div class='res' style='background:{s['bg']};border-color:{s['fg']}33'>"
         f"<div class='res-head'><div class='res-ic' style='background:{s['fg']}1A'>"
         f"{icon(ic, 30, s['fg'], 2.4)}</div><div>"
         f"<div class='res-t' style='color:{s['fg']}'>{t(a)}</div>"
         f"<div class='res-s'>{t(a + '_sub')}</div></div></div>"
         f"<div class='res-reason'>{reasons}</div></div>")

    used = st.session_state.get("last_tool", tool)
    st.write("")
    if a == "SAFE":
        st.success(t("sent", tool=used))
    elif a == "BLOCK":
        st.error(t("not_sent"))
    elif st.session_state.get("choice") == "sent_anyway":
        st.warning(t("sent_anyway", tool=used))
    else:
        c1, c2, _ = st.columns([1, 1, 2])
        if c1.button(t("edit"), type="primary", width="stretch"):
            incidents.set_choice(r["incident_id"], "edited")
            st.session_state.pop("last")
            st.rerun()
        if c2.button(t("send_anyway"), width="stretch"):
            incidents.set_choice(r["incident_id"], "sent_anyway")
            st.session_state["choice"] = "sent_anyway"
            st.rerun()
