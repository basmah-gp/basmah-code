# Generates fake test values (keys, IDs, IBANs) for the explicit-data cases.

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basma.explicit import iban_ok, luhn_ok  # noqa: E402

rnd = random.Random(2026)


def luhn_complete(prefix: str, length: int) -> str:
    body = prefix + "".join(str(rnd.randint(0, 9)) for _ in range(length - len(prefix) - 1))
    for d in "0123456789":
        if luhn_ok(body + d):
            return body + d
    raise RuntimeError


def fake_iban() -> str:
    bban = "80" + "".join(str(rnd.randint(0, 9)) for _ in range(18))
    for chk in range(2, 100):
        s = f"SA{chk:02d}{bban}"
        if iban_ok(s):
            return s
    raise RuntimeError


def bad_luhn(valid: str) -> str:
    last = (int(valid[-1]) + 1) % 10
    return valid[:-1] + str(last)


if __name__ == "__main__":
    print("national IDs (valid):", [luhn_complete(rnd.choice("12"), 10) for _ in range(3)])
    nid = luhn_complete("1", 10)
    print("10-digit number that FAILS the check (hard negative):", bad_luhn(nid))
    print("cards (test BIN 4000, valid Luhn):", [luhn_complete("4000", 16) for _ in range(2)])
    print("IBANs (valid mod-97):", [fake_iban() for _ in range(2)])
    print("API keys:", "sk-FAKE-" + "x" * 24, "AKIAFAKE" + "".join(rnd.choice("ABCDEFGHJK0123456789") for _ in range(12)))
    print("phones:", "05" + "".join(str(rnd.randint(0, 9)) for _ in range(8)), "| e-mail: someone@ufuq-cg.example")
