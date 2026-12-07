# Admin page showing the incident table.

import streamlit as st

import common
from basma import incidents
from common import STATUS, html, t

common.apply_style()
common.require_admin()
html(f"<div class='b-title'>{t('inc_title')}</div>")

df = incidents.list_incidents()
with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    act = c1.multiselect(t("f_action"), ["SAFE", "WARN", "BLOCK"], default=["WARN", "BLOCK"],
                         format_func=t)
    docs = c2.multiselect(t("f_doc"), sorted(d for d in df["source_doc_id"].dropna().unique() if d))
    day = c3.text_input(t("f_day"))
if act:
    df = df[df["action"].isin(act)]
if docs:
    df = df[df["source_doc_id"].isin(docs)]
if day:
    df = df[df["ts"].str.startswith(day)]

ar = common.lang() == "ar"
names = common.messages.TYPE_NAMES
choice = {"edited": t("ch_edited"), "sent_anyway": t("ch_sent")}
view = df.copy()
view["explicit_types"] = view["explicit_types"].fillna("").map(
    lambda v: "، ".join(names.get(x, (x, x))[0 if ar else 1] for x in v.split(";") if x))
view["user_choice"] = view["user_choice"].fillna("").map(lambda v: choice.get(v, v))
view["action_label"] = view["action"].map(lambda v: t(v) if v in STATUS else v)
labels = {"incident_id": "i_id", "ts": "i_ts", "user_ref": "i_user", "ai_tool": "i_tool",
          "action_label": "i_action", "explicit_types": "i_types", "source_doc_id": "i_doc",
          "doc_classification": "i_class", "user_choice": "i_choice"}
view = view[[c for c in labels if c in view.columns] + ["action"]]
cfg = {c: st.column_config.Column(t(k)) for c, k in labels.items() if c in view.columns}
cfg["action"] = None
colour = {t(k): v["fg"] for k, v in STATUS.items()}
styled = view.style.map(lambda v: f"color:{colour[v]};font-weight:700" if v in colour else "",
                        subset=["action_label"])
st.dataframe(styled, width="stretch", hide_index=True, column_config=cfg, height=430)

a, b = st.columns([3, 1])
a.caption(t("rows", n=len(df)))
b.download_button(t("export"), df.to_csv(index=False).encode("utf-8-sig"),
                  file_name="basma_incidents.csv", mime="text/csv", width="stretch")
