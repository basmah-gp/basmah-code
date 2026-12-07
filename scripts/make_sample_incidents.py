# Creates a sample incident database for testing the admin pages.

import datetime as dt
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basma import incidents  # noqa: E402


def main() -> None:
    path = ROOT / "data" / "sample_incidents.sqlite"
    if path.exists():
        path.unlink()
    os.environ.setdefault("BASMA_HMAC_KEY", "sample-only-key")
    rnd = random.Random(2026)
    docs = ["DOC-002", "DOC-007", "DOC-013", "DOC-021", "DOC-033", "DOC-046"]
    tools = ["ChatGPT", "Claude", "Gemini"]
    today = dt.date.today()
    for i in range(30):
        day = today - dt.timedelta(days=rnd.randint(0, 6))
        action = rnd.choice(["SAFE", "WARN", "BLOCK", "BLOCK"])
        track = rnd.choice(["semantic", "semantic", "explicit"]) if action != "SAFE" else "none"
        incidents.log_incident({
            "prompt": f"sample prompt {i}", "ts": f"{day.isoformat()}T10:{i % 60:02d}:00",
            "user_ref": f"emp-{rnd.randint(1, 9):02d}", "ai_tool": rnd.choice(tools),
            "action": action, "track": track,
            "explicit_types": "api_key_openai" if track == "explicit" else "",
            "source_doc_id": rnd.choice(docs) if track == "semantic" else "",
            "doc_classification": "Restricted" if track == "semantic" else "",
            "score": round(rnd.uniform(0.5, 0.95), 3), "prompt_lang": rnd.choice(["ar", "en"]),
            "config_version": "sample",
        }, path=path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
