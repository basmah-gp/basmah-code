# Risk decision engine that combines both tracks into SAFE / WARN / BLOCK.

from __future__ import annotations

import time

from . import config, explicit, incidents, messages, retrieval


def method_cfg(final_cfg: dict, name: str | None = None) -> dict:
    name = name or final_cfg["selected"]
    c = dict(config.CONFIG_SPECS[name])
    c.update(final_cfg.get("configs", {}).get(name, {}))
    c.setdefault("top_k", final_cfg.get("top_k", config.TOP_K))
    c.setdefault("rrf_k", final_cfg.get("rrf_k", config.RRF_K))
    c["name"] = name
    return c


def semantic_decision(rows: list[dict], cfg: dict) -> tuple[str, float]:
    if not rows:
        return "SAFE", 0.0
    s = max(retrieval.decision_score(r, cfg) for r in rows)
    if s >= float(cfg["t_block"]):
        return "BLOCK", s
    if s >= float(cfg["t_warn"]):
        return "WARN", s
    return "SAFE", s


class Basma:
    def __init__(self, cfg: dict, log: bool = True):
        self.final = cfg
        self.cfg = method_cfg(cfg)
        self.log = log
        self.version = str(cfg.get("version", "draft"))
        self.codename_rule = bool(cfg.get("codename_rule", False))
        from .data import load_registry
        reg = load_registry()
        self.titles = dict(zip(reg["doc_id"], reg["title_value"]))
        self.classes = dict(zip(reg["doc_id"], reg["classification_value"]))
        retrieval.retrieve("warm up", self.cfg)

    def check(self, prompt: str, user_ref: str = "anon", ai_tool: str = "ChatGPT") -> dict:
        t0 = time.perf_counter()
        lang = messages.prompt_lang(prompt)
        hits = explicit.scan(prompt)
        a1 = explicit.action_of(hits)
        rows = retrieval.retrieve(prompt, self.cfg)
        a2, score = semantic_decision(rows, self.cfg)
        if self.codename_rule and a2 == "SAFE":
            from .keyword_baseline import codename_hit
            if codename_hit(prompt):
                a2 = "WARN"
        action = max(a1, a2, key=lambda a: config.SEVERITY[a])
        top = rows[0]["doc_id"] if rows and a2 != "SAFE" else None
        reasons = []
        if a1 != "SAFE":
            reasons.append(messages.reason(a1, "explicit", lang, types=[h[0] for h in hits]))
        if a2 != "SAFE":
            reasons.append(messages.reason(a2, "semantic", lang, doc_id=top,
                                           title=self.titles.get(top)))
        if not reasons:
            reasons.append(messages.reason("SAFE", "semantic", lang))
        track = ("both" if a1 != "SAFE" and a2 != "SAFE" else
                 "explicit" if a1 != "SAFE" else "semantic" if a2 != "SAFE" else "none")
        latency = (time.perf_counter() - t0) * 1000
        result = {
            "action": action, "reasons": reasons, "source_doc_id": top,
            "top3": [r["doc_id"] for r in rows[:3]], "score": round(score, 4),
            "latency_ms": round(latency, 1), "track": track,
            "explicit_types": sorted({h[0] for h in hits}),
            "semantic_action": a2, "explicit_action": a1, "incident_id": 0,
        }
        if self.log:
            result["incident_id"] = incidents.log_incident({
                "prompt": prompt, "user_ref": user_ref, "ai_tool": ai_tool, "action": action,
                "track": track, "explicit_types": ";".join(result["explicit_types"]),
                "source_doc_id": top or "", "doc_classification": self.classes.get(top, ""),
                "score": result["score"], "prompt_lang": lang, "config_version": self.version,
            })
        return result
