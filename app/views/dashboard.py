# Admin dashboard showing SAFE / WARN / BLOCK counts from the incident log.

import altair as alt
import pandas as pd
import streamlit as st

import common
from basma import incidents
from basma.data import protected_ids
from common import BLUSH, DUSTY, MAUVE, PLUM, STATUS, html, t

common.apply_style(page_bg=BLUSH)
common.require_admin()

order = ["SAFE", "WARN", "BLOCK"]
c = incidents.counts()
total = sum(c.values())
inc = incidents.list_incidents()
pct = {a: (round(100 * c[a] / total) if total else 0) for a in order}

html(f"<div style='display:flex;justify-content:space-between;align-items:center;gap:1rem;margin-bottom:1rem'>"
     f"<div class='b-title' style='margin:0'>{t('dash_title')}</div>"
     f"<span style='background:#fff;border:1px solid #E5DADF;border-radius:999px;padding:.35rem 1rem;"
     f"color:{DUSTY};font-size:.9rem;white-space:nowrap'>{t('docs_badge', n=len(protected_ids()))}</span></div>")

seg = "".join(f"<span style='width:{pct[a]}%;background:{STATUS[a]['fg']}'></span>" for a in order)
cards = [f"<div style='background:{PLUM};border-radius:16px;padding:1rem 1.2rem;color:#fff;height:100%'>"
         f"<div style='font-size:.85rem;color:#D4B6C0'>{t('k_checks')}</div>"
         f"<div style='font-size:2.1rem;font-weight:800;color:#fff'>{total}</div>"
         f"<div style='height:7px;border-radius:7px;overflow:hidden;display:flex;direction:ltr;background:#5A3A4A'>{seg}</div></div>"]
for a in order:
    fg = STATUS[a]["fg"]
    cards.append(f"<div style='background:#fff;border:1px solid #EDE3E6;border-top:4px solid {fg};"
                 f"border-radius:0 0 16px 16px;padding:1rem 1.2rem;height:100%'>"
                 f"<div style='font-size:.85rem;color:#6B5A62'>{t(a)}</div>"
                 f"<div style='font-size:2.1rem;font-weight:800;color:{fg}'>{c[a]}</div>"
                 f"<div style='font-size:.8rem;color:#6B5A62'>{t('of_checks', p=pct[a])}</div></div>")
for col, card in zip(st.columns(4), cards):
    col.markdown(card, unsafe_allow_html=True)

st.write("")

legend = "".join(f"<span style='display:inline-flex;align-items:center;gap:.35rem;margin-inline-start:1rem'>"
                 f"<span style='width:10px;height:10px;border-radius:3px;background:{STATUS[a]['fg']}'></span>{t(a)}</span>"
                 for a in order)
with st.container(border=True, key="card"):
    html(f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap'>"
         f"<div class='b-h' style='font-size:1.15rem;font-weight:700'>{t('by_day')} · "
         f"<span style='font-size:.85rem;color:{MAUVE};font-weight:400'>{t('last7')}</span></div>"
         f"<div style='font-size:.85rem;color:#6B5A62'>{legend}</div></div>")
    daily = incidents.daily_table()
    if daily.empty:
        st.caption(t("empty"))
    else:
        days = sorted(daily["day"].unique())[-7:]
        grid = pd.MultiIndex.from_product([days, order], names=["day", "action"]).to_frame(index=False)
        d = grid.merge(daily, on=["day", "action"], how="left").fillna({"n": 0})
        d["n"] = d["n"].astype(int)
        d["d"] = d["day"].str[8:10] + "/" + d["day"].str[5:7]
        d["label"] = d["action"].map(t)
        labels = [t(a) for a in order]
        chart = alt.Chart(d).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=16).encode(
            x=alt.X("d:N", title=None, sort=[x[8:10] + "/" + x[5:7] for x in days],
                    axis=alt.Axis(labelAngle=0, labelColor="#6B5A62", domainColor="#D9CDD2", ticks=False)),
            xOffset=alt.XOffset("label:N", sort=labels),
            y=alt.Y("n:Q", title=None, axis=alt.Axis(gridColor="#EFE6DA", labelColor=DUSTY,
                                                      domain=False, ticks=False, tickMinStep=1)),
            color=alt.Color("label:N", scale=alt.Scale(domain=labels,
                                                       range=[STATUS[a]["fg"] for a in order]), legend=None),
            tooltip=[alt.Tooltip("d:N", title=" "), alt.Tooltip("label:N", title=" "),
                     alt.Tooltip("n:Q", title=t("n"))],
        ).properties(height=280).configure_view(strokeWidth=0)
        st.altair_chart(chart, width="stretch")

st.write("")
left, right = st.columns([1.3, 1])
alerts = inc[inc["action"] != "SAFE"]
top = alerts[alerts["source_doc_id"].fillna("") != ""]["source_doc_id"].value_counts().head(5)
mx = int(top.max()) if len(top) else 1
rows = "".join(
    f"<div style='display:flex;align-items:center;gap:.7rem;margin:.55rem 0'>"
    f"<span style='width:72px;font-size:.85rem;color:#6B5A62;direction:ltr;text-align:start'>{doc}</span>"
    f"<div style='flex:1;background:{BLUSH};border-radius:8px;height:16px'>"
    f"<div style='width:{100 * n / mx:.0f}%;height:16px;border-radius:8px;background:{DUSTY}'></div></div>"
    f"<span style='width:20px;font-weight:700;color:{PLUM}'>{n}</span></div>"
    for doc, n in top.items()) or f"<div style='color:#6B5A62'>{t('empty')}</div>"
left.markdown(f"<div class='b-card' style='height:100%'><div class='b-h' style='font-weight:700;"
              f"font-size:1.05rem;margin-bottom:.4rem'>{t('top_docs')}</div>{rows}</div>",
              unsafe_allow_html=True)

w = inc[inc["action"] == "WARN"]["user_choice"].fillna("")
ed, sa = int((w == "edited").sum()), int((w == "sent_anyway").sum())
tot = max(ed + sa, 1)
right.markdown(
    f"<div class='b-card' style='height:100%'><div class='b-h' style='font-weight:700;font-size:1.05rem;"
    f"margin-bottom:.8rem'>{t('choices')}</div><div style='display:flex;gap:.7rem'>"
    f"<div class='ctr' style='flex:1;background:{BLUSH};border-radius:12px;padding:.8rem'>"
    f"<div style='font-size:1.8rem;font-weight:800;color:{PLUM}'>{ed}</div>"
    f"<div style='font-size:.85rem;color:#6B5A62'>{t('ch_edited')}</div></div>"
    f"<div class='ctr' style='flex:1;background:{STATUS['WARN']['bg']};border-radius:12px;padding:.8rem'>"
    f"<div style='font-size:1.8rem;font-weight:800;color:{STATUS['WARN']['fg']}'>{sa}</div>"
    f"<div style='font-size:.85rem;color:#6B5A62'>{t('ch_sent')}</div></div></div>"
    f"<div style='height:9px;border-radius:9px;overflow:hidden;display:flex;margin-top:1rem;direction:ltr;background:#EEE'>"
    f"<span style='width:{100 * ed / tot:.0f}%;background:{PLUM}'></span>"
    f"<span style='width:{100 * sa / tot:.0f}%;background:{STATUS['WARN']['fg']}'></span></div></div>",
    unsafe_allow_html=True)
