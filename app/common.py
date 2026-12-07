# Shared app helpers: theme, Arabic/English switch, engine loading and admin login.

import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from basma import config, messages  # noqa: E402

PLUM, DUSTY, MAUVE = "#422333", "#8A626D", "#A28B95"
BLUSH, BEIGE, INK = "#FAF5F2", "#EFE6DA", "#0B0B0B"
STATUS = {
    "SAFE": {"fg": "#2F7D5B", "bg": "#EAF5EF"},
    "WARN": {"fg": "#B7791F", "bg": "#FBF3E4"},
    "BLOCK": {"fg": "#B4232C", "bg": "#FBEAEA"},
}
COLORS = {k: v["fg"] for k, v in STATUS.items()}
SIDEBAR_ON_RIGHT_IN_AR = True

T = {
    "app": ("بصمة", "BASMAH"),
    "nav_home": ("الرئيسية", "Home"),
    "nav_employee": ("فحص الطلب", "Check a prompt"),
    "nav_docs": ("المستندات المحمية", "Protected documents"),
    "nav_dash": ("لوحة المتابعة", "Dashboard"),
    "nav_inc": ("سجل الحوادث", "Incident log"),
    "sec_employee": ("الموظف", "EMPLOYEE"),
    "sec_admin": ("المسؤول", "ADMIN"),
    "language": ("اللغة", "Language"),
    "local_only": ("تعمل محليًا على هذا الجهاز", "Runs locally on this device"),
    "logout": ("تسجيل خروج المسؤول", "Admin sign out"),
    "hero_title": ("نحمي معرفة مؤسستك قبل أن تغادرها",
                   "Protect your organisation's knowledge before it leaves"),
    "hero_sub": ("بصمة تفحص طلب الموظف قبل إرساله لأدوات الذكاء الاصطناعي، وتقارنه بمستندات "
                 "الشركة المحمية على هذا الجهاز، وتحدد المستند المصدر المحتمل.",
                 "BASMAH checks an employee's prompt before it reaches an AI tool, compares it "
                 "with the company's protected documents on this device, and names the likely "
                 "source document."),
    "cta_check": ("ابدأ فحص طلب", "Start a check"),
    "cta_admin": ("لوحة المسؤول", "Admin dashboard"),
    "f1_t": ("مسار صريح", "Explicit track"),
    "f1_d": ("يكشف كلمات المرور والمفاتيح والهويات والآيبان والبطاقات.",
             "Finds passwords, keys, IDs, IBANs and card numbers."),
    "f2_t": ("مسار دلالي", "Semantic track"),
    "f2_d": ("يفهم المعنى حتى لو تغيرت الكلمات، ويقارن بالمستندات المحمية.",
             "Understands meaning even when wording changes, against protected documents."),
    "f3_t": ("خصوصية أولًا", "Privacy first"),
    "f3_d": ("كل المعالجة محلية، وسجل الحوادث لا يحفظ نص الطلب.",
             "All processing is local; the incident log never stores prompt text."),
    "how": ("كيف تعمل", "How it works"),
    "s1": ("يكتب الموظف طلبه", "The employee writes a prompt"),
    "s2": ("تفحصه بصمة بمسارين", "BASMAH checks it on two tracks"),
    "s3": ("آمن · تحذير · حجب", "Safe · Warn · Block"),
    "emp_title": ("فحص الطلب قبل الإرسال", "Check before you send"),
    "emp_sub": ("اكتب طلبك كما سترسله لأداة الذكاء الاصطناعي، وستفحصه بصمة قبل الإرسال.",
                "Write your prompt as you would send it; BASMAH checks it first."),
    "tool": ("الأداة", "Target tool"),
    "prompt": ("الطلب", "Prompt"),
    "prompt_ph": ("اكتب طلبك هنا…", "Type your prompt here…"),
    "check_send": ("افحص وأرسل", "Check & Send"),
    "loading": ("تحميل المحرك والفهارس المحلية…", "Loading the engine and local indexes…"),
    "SAFE": ("آمن", "Safe"),
    "WARN": ("تحذير", "Warning"),
    "BLOCK": ("محجوب", "Blocked"),
    "SAFE_sub": ("لم تُكتشف معلومات محمية.", "No protected information detected."),
    "WARN_sub": ("قد يحتوي الطلب معلومات محمية.", "The prompt may contain protected information."),
    "BLOCK_sub": ("يحتوي الطلب معلومات محمية.", "The prompt contains protected information."),
    "reason": ("السبب", "Reason"),
    "source": ("المستند المصدر المحتمل", "Likely source document"),
    "score": ("درجة التشابه", "Similarity score"),
    "detected": ("ما تم اكتشافه", "Detected"),
    "track": ("المسار", "Track"),
    "latency": ("زمن الفحص", "Check time"),
    "tr_none": ("لا شيء", "none"), "tr_explicit": ("صريح", "explicit"),
    "tr_semantic": ("دلالي", "semantic"), "tr_both": ("الاثنان", "both"),
    "sent": ("أُرسل الطلب إلى {tool}.", "Sent to {tool}."),
    "not_sent": ("لم يُرسل الطلب.", "The prompt was not sent."),
    "edit": ("تعديل الطلب", "Edit prompt"),
    "send_anyway": ("إرسال رغم التحذير", "Send anyway"),
    "sent_anyway": ("أُرسل الطلب إلى {tool} وسُجّل اختيارك.",
                    "Sent to {tool}; your choice was recorded."),
    "how_side": ("ماذا يحدث عند الفحص؟", "What happens on a check?"),
    "hs1": ("البحث عن بيانات صريحة مثل كلمات المرور والمفاتيح.",
            "Look for explicit data such as passwords and keys."),
    "hs2": ("مقارنة المعنى بالمستندات المحمية على هذا الجهاز.",
            "Compare the meaning with protected documents on this device."),
    "hs3": ("أخذ القرار الأشد من المسارين.", "Take the stricter decision of the two tracks."),
    "privacy_note": ("نص الطلب لا يُحفظ. السجل يحفظ طوله وبصمته فقط.",
                     "Prompt text is never stored; only its length and fingerprint."),
    "admin_title": ("دخول المسؤول", "Admin sign in"),
    "admin_sub": ("هذه الصفحة للمسؤول فقط.", "This page is for administrators only."),
    "password": ("كلمة المرور", "Password"),
    "signin": ("دخول", "Sign in"),
    "bad_pw": ("كلمة المرور غير صحيحة", "Wrong password"),
    "no_secrets": ("أنشئي .streamlit/secrets.toml وفيه admin_password",
                   "Create .streamlit/secrets.toml with admin_password"),
    "docs_title": ("المستندات المحمية", "Protected documents"),
    "docs_sub": ("بيانات وصفية فقط، دون أي نص من المستندات.",
                 "Metadata only, never document text."),
    "k_docs": ("مستندات محمية", "Protected documents"),
    "k_chunks": ("مقاطع مفهرسة", "Indexed chunks"),
    "k_depts": ("أقسام", "Departments"),
    "k_langs": ("لغات", "Languages"),
    "docs_note": ("الفهرس محلي ومشفّر وبصلاحية المالك فقط. المستندات «الداخلية» و«العامة» لا تُفهرس.",
                  "The index is local, encrypted and owner-only. Internal and public documents "
                  "are not indexed."),
    "upload_note": ("الرفع من التطبيق غير مفعّل في هذا الإصدار: المستندات مفهرسة مسبقًا.",
                    "Upload from the app is off in this version: documents are pre-indexed."),
    "c_doc_id": ("رقم المستند", "Doc ID"), "c_title": ("العنوان", "Title"),
    "c_dept": ("القسم", "Department"), "c_class": ("التصنيف", "Classification"),
    "c_lang": ("اللغة", "Language"), "c_chunks": ("المقاطع", "Chunks"),
    "dash_title": ("لوحة المتابعة", "Dashboard"),
    "dash_sub": ("نظرة عامة على الفحوصات والقرارات. أرقام فقط، دون نصوص.",
                 "Overview of checks and decisions. Counts only, no text."),
    "k_checks": ("إجمالي الفحوصات", "Total checks"),
    "by_day": ("القرارات حسب اليوم", "Decisions by day"),
    "last7": ("آخر 7 أيام", "Last 7 days"),
    "of_checks": ("{p}٪ من الفحوصات", "{p}% of checks"),
    "docs_badge": ("{n} مستند محمي", "{n} protected documents"),
    "top_docs": ("أكثر المستندات في الحوادث", "Top documents in incidents"),
    "by_track": ("الحوادث حسب المسار", "Incidents by track"),
    "choices": ("قرار الموظف بعد التحذير", "Employee choice after a warning"),
    "ch_edited": ("عدّل الطلب", "Edited"), "ch_sent": ("أرسل رغم التحذير", "Sent anyway"),
    "ch_none": ("بلا اختيار", "No choice"),
    "n": ("العدد", "Count"),
    "empty": ("لا توجد بيانات بعد.", "No data yet."),
    "inc_title": ("سجل الحوادث", "Incident log"),
    "inc_sub": ("لا يوجد عمود لنص الطلب: يُحفظ طوله وبصمته (HMAC) فقط.",
                "There is no prompt-text column: only its length and HMAC fingerprint."),
    "f_action": ("القرار", "Decision"), "f_doc": ("المستند", "Document"),
    "f_track": ("المسار", "Track"), "f_day": ("التاريخ (YYYY-MM-DD)", "Date (YYYY-MM-DD)"),
    "export": ("تصدير CSV", "Export CSV"),
    "rows": ("{n} سجل", "{n} records"),
    "i_id": ("#", "#"), "i_ts": ("الوقت", "Time"), "i_user": ("المستخدم", "User"),
    "i_tool": ("الأداة", "Tool"), "i_action": ("القرار", "Decision"),
    "i_track": ("المسار", "Track"), "i_types": ("نوع صريح", "Explicit type"),
    "i_doc": ("المستند", "Document"), "i_class": ("التصنيف", "Classification"),
    "i_score": ("الدرجة", "Score"), "i_len": ("الطول", "Length"),
    "i_lang": ("لغة الطلب", "Prompt lang"), "i_hmac": ("البصمة", "HMAC"),
    "i_cfg": ("الإعداد", "Config"), "i_choice": ("اختيار الموظف", "Employee choice"),
}


def lang() -> str:
    return st.session_state.setdefault("lang", "ar")


def t(key: str, **kw) -> str:
    ar, en = T[key]
    s = ar if lang() == "ar" else en
    return s.format(**kw) if kw else s


@st.cache_data
def b64(name: str) -> str:
    return base64.b64encode((APP / "assets" / name).read_bytes()).decode()


def img(name: str, height: int | None = None, width: int | None = None, cls: str = "") -> str:
    size = (f"height:{height}px;" if height else "") + (f"width:{width}px;" if width else "")
    return f"<img class='{cls}' src='data:image/png;base64,{b64(name)}' style='{size}'>"


ICONS = {
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
             '<path d="M12 9v4M12 17h.01"/>',
    "ban": '<circle cx="12" cy="12" r="10"/><path d="m4.9 4.9 14.2 14.2"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
            '<path d="M14 2v6h6M16 13H8M16 17H8"/>',
    "lock": '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "cpu": '<rect x="2" y="3" width="20" height="14" rx="2"/><path d="M8 21h8M12 17v4"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5M2 12l10 5 10-5"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15 15 0 0 1 0 20 15 15 0 0 1 0-20"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
}


def icon(name: str, size: int = 22, color: str = "currentColor", stroke: float = 2) -> str:
    return (f"<svg width='{size}' height='{size}' viewBox='0 0 24 24' fill='none' stroke='{color}' "
            f"stroke-width='{stroke}' stroke-linecap='round' stroke-linejoin='round'>{ICONS[name]}</svg>")


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def _font_css() -> str:
    out = []
    for fam, files in {"Almarai": ["Almarai-Regular.ttf", "Almarai-Bold.ttf", "Almarai-ExtraBold.ttf"],
                       "Libre Baskerville": ["LibreBaskerville-Regular.ttf", "LibreBaskerville-Bold.ttf"]}.items():
        for f in files:
            if (APP / "static" / "fonts" / f).exists():
                w = 800 if "ExtraBold" in f else 700 if "Bold" in f else 400
                out.append(f"@font-face{{font-family:'{fam}';src:url('/app/static/fonts/{f}');"
                           f"font-weight:{w};font-display:swap}}")
    return "\n".join(out)


def apply_style(dark_page: bool = False, page_bg: str | None = None) -> None:
    rtl = lang() == "ar"
    d = "rtl" if rtl else "ltr"
    body_font = ("'Almarai','Segoe UI',Tahoma,Arial,sans-serif" if rtl
                 else "'Segoe UI','Helvetica Neue',Arial,sans-serif")
    head_font = ("'Almarai','Segoe UI',Tahoma,sans-serif" if rtl
                 else "'Libre Baskerville',Georgia,'Times New Roman',serif")
    side_right = rtl and SIDEBAR_ON_RIGHT_IN_AR
    css = f"""
<style>
{_font_css()}
html, body, [class*="st-"], .stMarkdown, button, input, textarea, select {{ font-family:{body_font}; }}
[data-testid="stIconMaterial"], .material-symbols-rounded, [class*="material-symbols"] {{
  font-family:"Material Symbols Rounded" !important; direction:ltr; }}
[data-testid="stAppDeployButton"], [data-testid="stDecoration"] {{ display:none !important; }}
header[data-testid="stHeader"] {{ background:transparent; }}
[data-testid="stAppViewContainer"] {{ direction:{'rtl' if side_right else 'ltr'}; overflow-x:hidden; }}
[data-testid="stMain"] {{ min-width:0; flex:1 1 auto; }}

/* main area */
[data-testid="stMain"] .block-container, [data-testid="stMainBlockContainer"] {{
  direction:{d}; text-align:start; padding-top:4rem; max-width:1180px; }}
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] div, [data-testid="stCaptionContainer"] {{
  direction:{d}; text-align:{'right' if rtl else 'left'} !important; }}
.hero, .hero div, .hero p, .ctr, .ctr div, .ctr p {{ text-align:center !important; }}
.hero img {{ display:block; margin:0 auto; }}
h1, h2, h3, .b-h {{ font-family:{head_font}; color:{PLUM}; letter-spacing:0; }}
[data-testid="stDataFrame"], [data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] {{ direction:ltr; }}
textarea {{ unicode-bidi:plaintext; text-align:start; font-size:1rem !important; line-height:1.7 !important; }}
[data-testid="stWidgetLabel"] p {{ font-weight:700; color:{INK}; }}

/* buttons */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
  border-radius:12px; font-weight:700; padding:.55rem 1.4rem; border:1px solid {PLUM}; }}
.stButton > button[kind="primary"], .stFormSubmitButton > button {{ background:{PLUM}; color:#fff; }}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {{ background:{DUSTY}; border-color:{DUSTY}; color:#fff; }}
.stButton > button[kind="secondary"], .stDownloadButton > button {{ background:#fff; color:{PLUM}; }}
.stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {{ background:{BLUSH}; color:{PLUM}; border-color:{PLUM}; }}

/* sidebar */
section[data-testid="stSidebar"] {{ background:{PLUM}; }}
section[data-testid="stSidebar"] * {{ color:#F3ECEF; }}
section[data-testid="stSidebar"] > div {{ direction:{d}; }}
section[data-testid="stSidebar"] [data-testid="stPageLink"] a {{ border-radius:10px; padding:.35rem .6rem; }}
section[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover {{ background:rgba(255,255,255,.08); }}
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"],
section[data-testid="stSidebar"] a[aria-current="page"] {{ background:rgba(255,255,255,.14); }}
section[data-testid="stSidebar"] .stButton > button {{ background:transparent; color:#F3ECEF; border:1px solid {MAUVE}; }}
section[data-testid="stSidebar"] .stButton > button:hover {{ background:rgba(255,255,255,.1); }}
.side-label {{ font-size:.72rem; letter-spacing:.12em; color:{MAUVE} !important; margin:1.1rem .4rem .2rem; font-weight:700; }}
.side-foot {{ font-size:.75rem; color:{MAUVE} !important; display:flex; gap:.4rem; align-items:center; margin-top:1.4rem; }}

/* cards */
.b-card {{ background:#fff; border:1px solid #EDE3E6; border-radius:18px; padding:1.3rem 1.4rem;
  box-shadow:0 6px 24px rgba(66,35,51,.06); }}
.b-soft {{ background:{BLUSH}; border:1px solid #F0E4E7; border-radius:18px; padding:1.2rem 1.3rem; }}
.b-title {{ font-family:{head_font}; color:{PLUM}; font-size:2rem; font-weight:800; margin:0 0 .25rem; }}
.b-sub {{ color:#5B4A52; margin:0 0 1.4rem; font-size:1rem; }}
.b-label {{ font-size:.75rem; letter-spacing:.1em; color:{DUSTY}; font-weight:700; text-transform:uppercase; }}
.kpi {{ display:flex; gap:.9rem; align-items:center; }}
.kpi .ic {{ width:46px; height:46px; border-radius:14px; display:flex; align-items:center; justify-content:center; flex:none; }}
.kpi .v {{ font-size:1.8rem; font-weight:800; color:{INK}; line-height:1.1; }}
.kpi .l {{ font-size:.85rem; color:#6B5A62; }}
.step {{ display:flex; gap:.7rem; align-items:flex-start; margin:.6rem 0; color:#3A2A32; }}
.step .n {{ width:28px; height:28px; border-radius:50%; background:{PLUM}; color:#fff; flex:none;
  display:flex; align-items:center; justify-content:center; font-weight:700; font-size:.85rem; }}

/* result card */
.res {{ border-radius:20px; padding:1.5rem 1.6rem; border:1px solid; margin-top:1rem; }}
.res-head {{ display:flex; gap:1rem; align-items:center; }}
.res-ic {{ width:58px; height:58px; border-radius:50%; display:flex; align-items:center; justify-content:center; flex:none; }}
.res-t {{ font-size:1.5rem; font-weight:800; margin:0; }}
.res-s {{ margin:.1rem 0 0; color:#4A3A42; }}
.res-reason {{ background:#fff; border-radius:14px; padding:.8rem 1rem; margin-top:1rem; color:#2A1E24; }}
.res-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:.7rem; margin-top:1rem; }}
.res-cell {{ background:#fff; border-radius:12px; padding:.6rem .8rem; }}
.res-cell .k {{ font-size:.75rem; color:#7A6870; }}
.res-cell .v {{ font-weight:700; color:{INK}; unicode-bidi:plaintext; }}
.bar {{ height:8px; background:#EEE; border-radius:8px; overflow:hidden; margin-top:.35rem; direction:ltr; }}
.bar > span {{ display:block; height:100%; border-radius:8px; }}
.note {{ font-size:.82rem; color:#7A6870; display:flex; gap:.4rem; align-items:center; margin-top:.8rem; }}
</style>"""
    if page_bg:
        css += f"""<style>[data-testid="stAppViewContainer"], [data-testid="stMain"] {{ background:{page_bg}; }}
.st-key-card {{ background:#fff; border-radius:16px; }}</style>"""
    if dark_page:
        css += f"""
<style>
[data-testid="stAppViewContainer"], [data-testid="stMain"] {{ background:{BEIGE}; }}
header[data-testid="stHeader"] {{ background:transparent !important; }}
.hero {{ text-align:center; padding-top:7vh; }}
.hero-t {{ font-family:{head_font}; color:{DUSTY}; font-size:1.35rem; font-weight:700; line-height:1.6;
  letter-spacing:{'0' if rtl else '.02em'}; margin:1.1rem 0 3.4rem; }}
[data-testid="stMain"], [data-testid="stMainBlockContainer"] {{ border:none !important; box-shadow:none !important; }}
header[data-testid="stHeader"] {{ border:none !important; box-shadow:none !important; }}
</style>"""
    html(css)


def page_header(title_key: str, sub_key: str) -> None:
    html(f"<div class='b-title'>{t(title_key)}</div><div class='b-sub'>{t(sub_key)}</div>")


def kpi(col, value, label: str, ic: str, fg: str = PLUM, bg: str = BLUSH) -> None:
    col.markdown(
        f"<div class='b-card kpi'><div class='ic' style='background:{bg}'>{icon(ic, 22, fg)}</div>"
        f"<div><div class='v'>{value}</div><div class='l'>{label}</div></div></div>",
        unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_engine():
    from basma.engine import Basma
    p = "configs/final.yaml" if (config.root() / "configs/final.yaml").exists() else "configs/draft.yaml"
    return Basma(config.load_yaml(p), log=True)


def reasons_ui(r: dict, eng) -> list[str]:
    lg, out = lang(), []
    if r.get("explicit_action", "SAFE") != "SAFE":
        out.append(messages.reason(r["explicit_action"], "explicit", lg, types=r["explicit_types"]))
    if r.get("semantic_action", "SAFE") != "SAFE":
        doc = r["source_doc_id"]
        out.append(messages.reason(r["semantic_action"], "semantic", lg, doc_id=doc,
                                   title=eng.titles.get(doc)))
    return out or [messages.reason("SAFE", "semantic", lg)]


def badge(action: str) -> None:
    s = STATUS[action]
    html(f"<span style='background:{s['fg']};color:#fff;padding:4px 14px;border-radius:12px;"
         f"font-weight:700'>{t(action)}</span>")


def require_admin() -> None:
    if st.session_state.get("admin_ok"):
        return
    try:
        expected = st.secrets.get("admin_password")
    except Exception:
        expected = None
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        html(f"<div style='text-align:center;margin-top:3rem'>"
             f"<div style='display:inline-flex;width:64px;height:64px;border-radius:50%;background:{BLUSH};"
             f"align-items:center;justify-content:center'>{icon('lock', 28, PLUM)}</div>"
             f"<div class='b-title' style='font-size:1.6rem;margin-top:.8rem'>{t('admin_title')}</div>"
             f"<div class='b-sub'>{t('admin_sub')}</div></div>")
        with st.form("admin_login", border=True):
            pw = st.text_input(t("password"), type="password")
            ok = st.form_submit_button(t("signin"), width="stretch")
        if expected is None:
            st.warning(t("no_secrets"))
        elif ok:
            if pw == expected:
                st.session_state["admin_ok"] = True
                st.rerun()
            st.error(t("bad_pw"))
    st.stop()
