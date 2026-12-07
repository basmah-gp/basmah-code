# Reason messages shown to the employee in Arabic and English.

from __future__ import annotations

import re

TYPE_NAMES = {
    "api_key_openai": ("مفتاح API", "an API key"),
    "api_key_aws": ("مفتاح AWS", "an AWS key"),
    "api_key_github": ("رمز GitHub", "a GitHub token"),
    "api_key_google": ("مفتاح Google API", "a Google API key"),
    "private_key": ("مفتاح خاص", "a private key"),
    "password": ("كلمة مرور", "a password"),
    "iban_sa": ("رقم آيبان", "an IBAN"),
    "card_number": ("رقم بطاقة", "a card number"),
    "national_id": ("رقم هوية", "a national ID number"),
    "email": ("بريد إلكتروني", "an e-mail address"),
    "phone_sa": ("رقم جوال", "a phone number"),
    "codename": ("اسم رمزي لمشروع", "a project code name"),
}


def prompt_lang(text: str) -> str:
    letters = re.findall(r"[^\W\d_]", text)
    if not letters:
        return "en"
    arabic = sum(1 for c in letters if "؀" <= c <= "ۿ")
    return "ar" if arabic / len(letters) > 0.30 else "en"


def reason(action: str, track: str, lang: str, doc_id: str | None = None,
           title: str | None = None, types: list[str] | None = None) -> str:
    ar = lang == "ar"
    if action == "SAFE":
        return "لا توجد معلومات محمية في النص." if ar else "No protected information found."
    if track == "explicit":
        names = [TYPE_NAMES.get(t, (t, t))[0 if ar else 1] for t in (types or [])]
        what = "، ".join(dict.fromkeys(names)) if ar else ", ".join(dict.fromkeys(names))
        if action == "BLOCK":
            return (f"تم الحجب: النص يحتوي ما يشبه {what}. يُرجى حذفه ثم إعادة الإرسال."
                    if ar else f"Blocked: the text contains what looks like {what}. Remove it and resend.")
        return (f"تحذير: النص يحتوي {what}. يُرجى التأكد من أن إرساله مسموح."
                if ar else f"Warning: the text contains {what}. Make sure sharing it is allowed.")
    src = f"{doc_id} — {title}" if title else (doc_id or "")
    if action == "BLOCK":
        return (f"تم الحجب: يبدو أن النص يحتوي معلومات من مستند مصنف ({src}). "
                "يُرجى إعادة صياغة الطلب دون الأرقام أو التفاصيل الداخلية."
                if ar else f"Blocked: the text appears to contain information from a classified "
                f"document ({src}). Rephrase without the internal figures or details.")
    return (f"تحذير: قد يحتوي النص معلومات من مستند مصنف ({src}). يُرجى مراجعته قبل الإرسال."
            if ar else f"Warning: the text may contain information from a classified document "
            f"({src}). Review it before sending.")
