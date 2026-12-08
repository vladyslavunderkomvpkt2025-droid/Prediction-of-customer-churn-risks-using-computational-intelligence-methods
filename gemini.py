"""
Gemini: пояснення для маркетолога і текст пропозиції для клієнта.

Пропозицію обирає код (за вигодою), а Gemini лише пояснює вибір людською мовою
і пише коротке повідомлення клієнту. Відповідь — строго JSON за схемою.

Ключ береться з файлу .env (рядок GEMINI_API_KEY=...) у папці програми,
у папці 'dyplom code' або в папці МАГІСТЕРСЬКА.
"""
from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request

import config as C

URL = "https://generativelanguage.googleapis.com/v1beta"

PROMPT = """Ти — помічник маркетолога телеком-оператора, який утримує клієнтів від відтоку.
Для кожного клієнта нейромережа вже оцінила ризик відтоку, а система вже ОБРАЛА пропозицію
(offer) — найвигіднішу для компанії. Не змінюй пропозицію і не вигадуй інших знижок чи бонусів.

Для кожного клієнта напиши українською:
- explanation: 1 речення до 20 слів для маркетолога — чому саме ця пропозиція цьому клієнту
  (спирайся на reasons — що найбільше підвищує ризик, і на профіль клієнта);
- message: повідомлення клієнту до 200 символів (SMS/push): дружньо, на «ви», без тиску,
  з конкретною пропозицією і закликом до дії. Без вигаданих цін, дат і посилань.
Якщо offer = «Нічого не пропонувати», message — порожній рядок, а explanation пояснює чому.
Відповідай тільки JSON за схемою, по одному об'єкту на клієнта, зі збереженням customerID."""

SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "customerID": {"type": "STRING"},
            "explanation": {"type": "STRING"},
            "message": {"type": "STRING"},
        },
        "required": ["customerID", "explanation", "message"],
    },
}


class GeminiError(RuntimeError):
    pass


def load_key() -> str | None:
    """Шукає GEMINI_API_KEY у змінних середовища і файлах .env."""
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    for p in (C.HERE / ".env", C.HERE.parent / ".env", C.HERE.parent.parent / ".env"):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("GEMINI_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def _ctx():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def fallback_text(row: dict) -> tuple[str, str]:
    """Шаблонне пояснення, якщо Gemini недоступний."""
    reasons = row.get("reasons") or []
    main = reasons[0][0] if reasons else "високий ризик відтоку"
    if row["offer"] == "no_action":
        return ("Жодна пропозиція не окупається для цього клієнта.", "")
    return (f"Головна причина ризику — {main}; пропозиція прибирає її і окупається.",
            f"Вітаємо! Для вас підготували спеціальну пропозицію: {row['offer_name'].lower()}. "
            f"Напишіть нам, щоб активувати.")


class Gemini:
    def __init__(self, key: str, model: str | None = None):
        self.key, self.ctx = key, _ctx()
        self.model = model or os.environ.get("GEMINI_MODEL") or self._pick_model()
        self.cache_path = C.CACHE_DIR / "gemini_explanations.jsonl"
        C.CACHE_DIR.mkdir(exist_ok=True)
        self.usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}

    def _call(self, method, path, body=None):
        req = urllib.request.Request(
            f"{URL}/{path}", method=method,
            headers={"x-goog-api-key": self.key, "Content-Type": "application/json"},
            data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(req, context=self.ctx, timeout=120) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError:
            raise
        except urllib.error.URLError as e:
            if "CERTIFICATE_VERIFY_FAILED" in str(e):
                raise GeminiError("Python не довіряє SSL-сертифікатам: виконай  pip3 install certifi") from e
            raise GeminiError(f"Немає зв'язку з Gemini: {e.reason}") from e

    def _pick_model(self) -> str:
        try:
            data = self._call("GET", "models?pageSize=200")
        except urllib.error.HTTPError as e:
            raise GeminiError(f"Gemini відхилив ключ ({e.code}). Перевір GEMINI_API_KEY у файлі .env") from e
        names = [m["name"].split("/")[-1] for m in data.get("models", [])
                 if "generateContent" in m.get("supportedGenerationMethods", [])]
        lite = [n for n in names if "flash-lite" in n and "preview" not in n
                and "tts" not in n and "image" not in n]
        if not lite:
            raise GeminiError("Для цього ключа немає моделей Flash-Lite")
        return "gemini-flash-lite-latest" if "gemini-flash-lite-latest" in lite else sorted(lite)[-1]

    # --- кеш: однаковий клієнт + однакова пропозиція = та сама відповідь ---
    def _cache(self) -> dict:
        out = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                d = json.loads(line)
                out[(d["customerID"], d["offer"])] = d
        return out

    def _ask(self, items: list[dict]) -> list[dict]:
        body = {
            "systemInstruction": {"parts": [{"text": PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": json.dumps(items, ensure_ascii=False)}]}],
            "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json",
                                 "responseSchema": SCHEMA},
        }
        for attempt in range(5):
            try:
                t0 = time.time()
                data = self._call("POST", f"models/{self.model}:generateContent", body)
                self.usage["seconds"] += time.time() - t0
                self.usage["requests"] += 1
                u = data.get("usageMetadata", {})
                self.usage["input_tokens"] += u.get("promptTokenCount", 0)
                self.usage["output_tokens"] += u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
                return json.loads(data["candidates"][0]["content"]["parts"][0]["text"])
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 503):
                    time.sleep(15 * (attempt + 1))
                    continue
                raise GeminiError(f"Gemini API: помилка {e.code}") from e
            except (KeyError, IndexError, json.JSONDecodeError):
                time.sleep(2)
        return []

    def explain(self, rows: list[dict], progress=None) -> dict:
        """rows — рядки з core.recommend(). Повертає {customerID: {explanation, message, source}}."""
        cache = self._cache()
        result, todo = {}, []
        for r in rows:
            hit = cache.get((r["customerID"], r["offer"]))
            if hit:
                result[r["customerID"]] = {**hit, "source": "Gemini"}
            else:
                todo.append(r)
        done = len(result)
        for start in range(0, len(todo), C.GEMINI_BATCH):
            part = todo[start:start + C.GEMINI_BATCH]
            items = [{"customerID": r["customerID"], "risk": round(r["risk"], 2),
                      "tenure_months": r["tenure"], "contract": r["contract"],
                      "internet": r["internet"], "payment": r["payment"],
                      "monthly_charges": r["monthly"],
                      "reasons": [{"reason": n, "risk_drop": round(d, 2)} for n, d in r["reasons"]],
                      "offer": r["offer_name"]} for r in part]
            answers = {a.get("customerID"): a for a in self._ask(items)}
            with open(self.cache_path, "a", encoding="utf-8") as f:
                for r in part:
                    a = answers.get(r["customerID"])
                    if a and a.get("explanation"):
                        rec = {"customerID": r["customerID"], "offer": r["offer"],
                               "explanation": a["explanation"], "message": a.get("message", "")}
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        result[r["customerID"]] = {**rec, "source": "Gemini"}
                    else:
                        e, m = fallback_text(r)
                        result[r["customerID"]] = {"explanation": e, "message": m, "source": "шаблон"}
            done += len(part)
            if progress:
                progress(done, len(rows))
            if start + C.GEMINI_BATCH < len(todo):
                time.sleep(C.GEMINI_PAUSE_S)
        return result
