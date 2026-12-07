# Admin page listing the protected documents (IDs and metadata only).

import streamlit as st

import common
from basma.data import load_registry
from common import html, t

common.apply_style()
common.require_admin()
html(f"<div class='b-title'>{t('docs_title')}</div>")

reg = load_registry()
prot = reg[reg["class_group"] == "protected"].copy()

k = st.columns(3)
common.kpi(k[0], len(prot), t("k_docs"), "file")
common.kpi(k[1], prot["department"].nunique() if "department" in prot else 0, t("k_depts"), "layers")
common.kpi(k[2], prot["language_value"].nunique() if "language_value" in prot else 0, t("k_langs"), "globe")
st.write("")

labels = {"doc_id": "c_doc_id", "title_value": "c_title", "department": "c_dept",
          "classification_value": "c_class", "language_value": "c_lang"}
cols = [c for c in labels if c in prot.columns]
cfg = {c: st.column_config.Column(t(labels[c])) for c in cols}
st.dataframe(prot[cols], width="stretch", hide_index=True, column_config=cfg, height=460)
