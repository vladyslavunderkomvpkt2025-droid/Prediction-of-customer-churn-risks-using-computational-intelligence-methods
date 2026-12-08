"""
Налаштування системи. Усе, що варто змінювати руками, зібрано тут.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "model"        # збережена модель для оцінки нових клієнтів (CSV без Churn)
CACHE_DIR = HERE / "cache"        # відповіді Gemini, щоб не питати двічі

# Вбудований набір даних: лежить у папці МАГІСТЕРСЬКА (на два рівні вище)
_CSV = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_DATA = [HERE.parent.parent / _CSV, HERE.parent / _CSV, HERE / _CSV]

# ---------- Модель ----------
SEED = 42
TEST_SIZE = 0.30        # частка клієнтів для чесної перевірки
VAL_SIZE = 0.15         # частка навчальних клієнтів для ранньої зупинки
EPOCHS_MAX = 200
PATIENCE = 10
RISK_THRESHOLD = 0.60   # з якого ризику клієнт потрапляє в аудиторію утримання

# Колонки, які мають бути у файлі (формат Telco Customer Churn)
REQUIRED_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
]

# ---------- Економіка (значення за замовчуванням; на сайті їх можна змінити) ----------
ECONOMICS = {
    "horizon_months": 12,       # скільки місяців доходу «рятує» утриманий клієнт
    "contact_cost": 2.0,        # вартість доставити пропозицію одному клієнту, $
    "annual_discount": 0.20,    # знижка за перехід на річний контракт
    "support_cost": 15.0,       # 3 місяці техпідтримки, $
    "security_cost": 15.0,      # 3 місяці онлайн-безпеки, $
    "autopay_bonus": 10.0,      # бонус за автоплатіж, $
    "welcome_cost": 25.0,       # вітальний пакет, $
}

# ---------- Каталог пропозицій ----------
# eligible — кому пропозицію можна давати; apply — як зміниться профіль, якщо клієнт погодиться
OFFERS = {
    "annual_contract": {
        "name": "Знижка на перехід на річний контракт",
        "short": "Річний контракт",
        "reason": "помісячний контракт",
        "eligible": lambda r: r["Contract"] == "Month-to-month",
        "apply": {"Contract": "One year"},
    },
    "tech_support": {
        "name": "Безкоштовна техпідтримка на 3 місяці",
        "short": "Техпідтримка",
        "reason": "немає техпідтримки",
        "eligible": lambda r: r["InternetService"] != "No" and r["TechSupport"] == "No",
        "apply": {"TechSupport": "Yes"},
    },
    "online_security": {
        "name": "Безкоштовна онлайн-безпека на 3 місяці",
        "short": "Онлайн-безпека",
        "reason": "немає онлайн-безпеки",
        "eligible": lambda r: r["InternetService"] != "No" and r["OnlineSecurity"] == "No",
        "apply": {"OnlineSecurity": "Yes"},
    },
    "autopay_bonus": {
        "name": "Бонус за підключення автоплатежу карткою",
        "short": "Бонус за автоплатіж",
        "reason": "оплата чеком без автоплатежу",
        "eligible": lambda r: r["PaymentMethod"] in ("Electronic check", "Mailed check"),
        "apply": {"PaymentMethod": "Credit card (automatic)"},
    },
    "welcome_pack": {
        "name": "Вітальний пакет: налаштування, техпідтримка й онлайн-безпека на 3 місяці",
        "short": "Вітальний пакет",
        "reason": "новий клієнт без підтримки й безпеки",
        "eligible": lambda r: r["tenure"] <= 12 and r["InternetService"] != "No"
                              and (r["TechSupport"] == "No" or r["OnlineSecurity"] == "No"),
        "apply": {"TechSupport": "Yes", "OnlineSecurity": "Yes"},
    },
}
NO_ACTION = {"name": "Нічого не пропонувати", "short": "Нічого"}


def offer_cost(offer_id: str, monthly: float, eco: dict) -> float:
    """Вартість пропозиції для конкретного клієнта, $ (без вартості контакту)."""
    return {
        "annual_contract": eco["annual_discount"] * monthly * eco["horizon_months"],
        "tech_support": eco["support_cost"],
        "online_security": eco["security_cost"],
        "autopay_bonus": eco["autopay_bonus"],
        "welcome_pack": eco["welcome_cost"],
    }[offer_id]


# ---------- Gemini ----------
GEMINI_BATCH = 10      # клієнтів в одному запиті
GEMINI_PAUSE_S = 4.5   # пауза між запитами (безкоштовний тариф)
