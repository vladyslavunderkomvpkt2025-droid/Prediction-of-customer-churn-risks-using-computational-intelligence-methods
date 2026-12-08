"""
Сайт системи прогнозування відтоку клієнтів (відкривається локально в браузері).

Запуск:  python3 -m streamlit run app.py     (або подвійний клік по ЗАПУСТИТИ_САЙТ.command)
"""
from __future__ import annotations

import time

import altair as alt
import pandas as pd
import streamlit as st

import config as C
import core
import gemini

st.set_page_config(page_title="Прогноз відтоку клієнтів", page_icon="📉", layout="wide")

BLUE, ORANGE, GRAY = "#3987e5", "#d95926", "#8a8a85"
S = st.session_state


def money(x: float) -> str:
    return ("−" if x < 0 else "") + f"${abs(x):,.0f}".replace(",", " ")


def pct(x: float) -> str:
    return f"{100 * x:.1f} %".replace(".", ",")


# ======================================================================
# Бічна панель: дані й налаштування
# ======================================================================
with st.sidebar:
    st.header("1. Дані")
    source = st.radio("Звідки брати клієнтів", ["Вбудований набір Telco", "Завантажити свій CSV"],
                      label_visibility="collapsed")
    raw = None
    if source == "Вбудований набір Telco":
        path = next((p for p in C.DEFAULT_DATA if p.exists()), None)
        if path is None:
            st.error("Не знайшов WA_Fn-UseC_-Telco-Customer-Churn.csv у папці МАГІСТЕРСЬКА")
        else:
            raw = pd.read_csv(path)
            st.caption(f"{path.name} · {len(raw)} клієнтів")
    else:
        up = st.file_uploader("CSV у форматі Telco Customer Churn", type="csv")
        if up is not None:
            raw = pd.read_csv(up)
            st.caption(f"{up.name} · {len(raw)} рядків")
    if raw is not None:
        if "Churn" in raw.columns:
            st.success("Є колонка Churn → модель **навчиться** на цих даних і покаже точність")
        else:
            st.info("Немає колонки Churn → **готова модель** оцінить ризик кожного клієнта")

    st.header("2. Налаштування")
    threshold = st.slider("Поріг ризику для аудиторії утримання", 0.30, 0.90, C.RISK_THRESHOLD, 0.05,
                          help="Клієнти з прогнозованим ризиком від цього значення отримують пропозицію")
    with st.expander("Економічні припущення"):
        eco = dict(C.ECONOMICS)
        eco["horizon_months"] = st.number_input("Горизонт доходу утриманого клієнта, міс.", 1, 36,
                                                eco["horizon_months"])
        eco["contact_cost"] = st.number_input("Вартість контакту (реклама/розсилка), $", 0.0, 50.0,
                                              eco["contact_cost"], 0.5)
        eco["annual_discount"] = st.number_input("Знижка за річний контракт, частка", 0.0, 0.9,
                                                 eco["annual_discount"], 0.05)
        eco["support_cost"] = st.number_input("Техпідтримка 3 міс., $", 0.0, 200.0, eco["support_cost"])
        eco["security_cost"] = st.number_input("Онлайн-безпека 3 міс., $", 0.0, 200.0, eco["security_cost"])
        eco["autopay_bonus"] = st.number_input("Бонус за автоплатіж, $", 0.0, 200.0, eco["autopay_bonus"])
        eco["welcome_cost"] = st.number_input("Вітальний пакет, $", 0.0, 200.0, eco["welcome_cost"])

    st.header("3. Gemini")
    key = gemini.load_key()
    st.caption("Ключ знайдено у файлі .env ✓" if key else
               "Ключ не знайдено: додай рядок GEMINI_API_KEY=... у файл .env у папці 'dyplom code'")


# ======================================================================
# Запуск аналізу
# ======================================================================
st.title("Прогноз відтоку клієнтів і поради з утримання")
st.caption("Нейромережа знаходить клієнтів, які найімовірніше підуть, система обирає для кожного "
           "найвигіднішу пропозицію утримання, а Gemini пояснює вибір і пише повідомлення клієнту.")

run = st.button("▶  Запустити аналіз", type="primary", disabled=raw is None)

if run:
    try:
        df = core.prepare(raw)
    except core.DataError as e:
        st.error(str(e))
        st.stop()
    S.pop("expl", None)
    if core.has_labels(df):
        bar = st.progress(0.0, text="Навчаю нейромережу…")
        t0 = time.time()

        def on_epoch(epoch, logs):
            bar.progress(min(epoch / 40, 1.0),
                         text=f"Навчаю нейромережу… епоха {epoch}, помилка на перевірочних даних "
                              f"{logs.get('val_loss', 0):.3f}")
        try:
            model, scored = core.train(df, progress=on_epoch)
        except core.DataError as e:
            st.error(str(e))
            st.stop()
        core.save_model(model)
        bar.progress(1.0, text=f"Модель навчено за {time.time() - t0:.0f} с і збережено")
        S.mode = "train"
    else:
        model = core.load_model()
        if model is None:
            st.error("Ще немає збереженої моделі. Спершу запусти аналіз на файлі з колонкою Churn "
                     "(наприклад, на вбудованому наборі Telco).")
            st.stop()
        with st.spinner("Оцінюю ризик відтоку…"):
            scored = df.copy()
            scored["risk"] = model.predict(scored)
        S.mode = "score"
    S.model, S.scored, S.dropped = model, scored, df.attrs.get("dropped", 0)

if "scored" not in S:
    st.info("Обери дані зліва і натисни **«Запустити аналіз»**.")
    st.stop()

# Рекомендації перераховуються миттєво при зміні порогу чи економіки
rec = core.recommend(S.model, S.scored, threshold, eco)
S.rec = rec

# Перемикач розділів (на відміну від вкладок, не скидається після натискання кнопок)
PAGES = ["Модель", "Ризикові клієнти", "Поради Gemini", "Експорт"]
page = st.segmented_control("Розділ", PAGES, default=PAGES[0], key="page", label_visibility="collapsed") or PAGES[0]
st.divider()

# ======================================================================
# Вкладка 1: модель
# ======================================================================
if page == "Модель":
    m = S.model.metrics
    if S.mode == "train":
        st.subheader("Якість моделі на клієнтах, яких вона не бачила під час навчання")
    else:
        st.subheader("Використано збережену модель")
        st.caption("Показники нижче — з останнього навчання. Для нового файлу без Churn точність "
                   "порахувати не можна: невідомо, хто з цих клієнтів справді піде.")
    if m:
        c = st.columns(5)
        c[0].metric("ROC-AUC", f"{m['roc_auc']:.3f}".replace(".", ","), help="Наскільки добре модель ранжує клієнтів за ризиком (0,5 — випадково, 1 — ідеально)")
        c[1].metric("Recall", pct(m["recall"]), help="Яку частку клієнтів, що справді пішли, модель знайшла")
        c[2].metric("Precision", pct(m["precision"]), help="Яка частка позначених моделлю справді пішла")
        c[3].metric("F1", f"{m['f1']:.3f}".replace(".", ","), help="Баланс між Recall і Precision")
        c[4].metric("Accuracy", pct(m["accuracy"]), help="Частка правильних відповідей (при незбалансованих класах оманлива)")
        st.caption(
            f"Клієнтів: {m['n_clients']} (відтік {pct(m['churn_rate'])}) · навчання: {m['n_train']} реальних "
            f"→ {m['n_smote']} після SMOTE · рання зупинка: {m['n_val']} · тест: {m['n_test']} · "
            f"навчання зупинено на {m['epochs']}-й епосі, найкращі ваги — {m['best_epoch']}-ї"
            + (f" · пропущено рядків з порожніми даними: {S.dropped}" if S.dropped else ""))

        left, right = st.columns([3, 2])
        h = S.model.history
        if h.get("loss"):
            with left:
                st.markdown("**Помилка моделі під час навчання**")
                curve = pd.DataFrame({"Епоха": range(1, len(h["loss"]) + 1),
                                      "Навчальні дані": h["loss"], "Перевірочні дані": h["val_loss"]}
                                     ).melt("Епоха", var_name="Дані", value_name="Помилка")
                line = alt.Chart(curve).mark_line(strokeWidth=2).encode(
                    x=alt.X("Епоха:Q", title="Епоха"),
                    y=alt.Y("Помилка:Q", title="Помилка (binary cross-entropy)", scale=alt.Scale(zero=False)),
                    color=alt.Color("Дані:N", scale=alt.Scale(range=[BLUE, ORANGE]),
                                    legend=alt.Legend(orient="top", title=None)),
                    tooltip=["Епоха", "Дані", alt.Tooltip("Помилка:Q", format=".3f")])
                best = alt.Chart(pd.DataFrame({"x": [m["best_epoch"]]})).mark_rule(
                    color=GRAY, strokeDash=[4, 4]).encode(x=alt.X("x:Q", title="Епоха"))
                st.altair_chart(line + best, width="stretch")
                st.caption("Пунктир — епоха з найменшою помилкою на перевірочних даних; "
                           "далі починається перенавчання, тому навчання зупиняється автоматично.")
        with right:
            cm = m["confusion"]
            st.markdown("**Матриця помилок (поріг 0,5)**")
            st.table(pd.DataFrame(
                {"Модель: залишиться": [cm["tn"], cm["fn"]], "Модель: піде": [cm["fp"], cm["tp"]]},
                index=["Насправді залишився", "Насправді пішов"]))
            st.caption(f"Знайдено {cm['tp']} з {cm['tp'] + cm['fn']} клієнтів, що пішли; "
                       f"{cm['fp']} хибних тривог.")

# ======================================================================
# Вкладка 2: ризикові клієнти і пропозиції
# ======================================================================
if page == "Ризикові клієнти":
    n_scored = len(S.scored)
    scope = "тестових клієнтів" if S.mode == "train" else "клієнтів у файлі"
    if rec.empty:
        st.warning(f"Немає клієнтів з ризиком ≥ {threshold:.2f}. Зменш поріг зліва.".replace(".", ",", 1))
    else:
        c = st.columns(4)
        c[0].metric("Клієнтів у зоні ризику", f"{len(rec)}")
        c[1].metric("Середній ризик відтоку", pct(rec["risk"].mean()))
        c[2].metric("Бюджет кампанії", money(rec["cost"].sum()))
        c[3].metric("Очікувана вигода", money(rec["value"].sum()))
        note = f"Це {len(rec) / n_scored:.0%} з {n_scored} {scope}."
        if S.mode == "train":
            note += (f" Перевірка на реальних даних: з них справді пішли {pct(rec['churn_actual'].mean())} "
                     f"(у всій базі — {pct(S.model.metrics['churn_rate'])}).")
        st.caption(note)

        left, right = st.columns([1, 1])
        with left:
            st.markdown("**Які пропозиції обрала система**")
            dist = rec.groupby("offer_short").size().reset_index(name="Клієнтів")
            bars = alt.Chart(dist).mark_bar(color=BLUE, cornerRadiusEnd=4, height=22).encode(
                x=alt.X("Клієнтів:Q", title="Клієнтів"),
                y=alt.Y("offer_short:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
                tooltip=[alt.Tooltip("offer_short:N", title="Пропозиція"), "Клієнтів"])
            labels = bars.mark_text(align="left", dx=4, color="#c3c2b7").encode(text="Клієнтів:Q")
            st.altair_chart((bars + labels).properties(height=max(160, 44 * len(dist))),
                            width="stretch")
        with right:
            st.markdown("**Як система обирає пропозицію**")
            st.markdown(
                "1. Нейромережа оцінює ризик відтоку кожного клієнта.\n"
                f"2. Клієнти з ризиком від {str(round(threshold, 2)).replace('.', ',')} потрапляють в аудиторію утримання.\n"
                "3. Для кожного система «приміряє» кожну допустиму пропозицію (наприклад, підключає "
                "техпідтримку) і дивиться, наскільки знизиться ризик — так видно **причини ризику**.\n"
                f"4. Вигода = зниження ризику × місячний платіж × {eco['horizon_months']} міс. − вартість "
                f"пропозиції − ${eco['contact_cost']:g} за контакт. Обирається пропозиція з найбільшою вигодою.")

        st.markdown("**Клієнти з найвищим ризиком**")
        offers = st.multiselect("Показати пропозиції", sorted(rec["offer_short"].unique()),
                                placeholder="усі пропозиції")
        view = rec if not offers else rec[rec["offer_short"].isin(offers)]
        st.dataframe(pd.DataFrame({
            "Клієнт": view["customerID"],
            "Ризик": view["risk"],
            "Чек, $": view["monthly"],
            "Пропозиція": view["offer_short"],
            "Вигода, $": view["value"].round(0),
            "Вартість, $": view["cost"].round(0),
            "Причини ризику (на скільки знизиться ризик, якщо прибрати причину)": view["reasons"].map(core.reasons_text),
        }), hide_index=True, width="stretch", height=420,
            column_config={"Ризик": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})

# ======================================================================
# Вкладка 3: Gemini
# ======================================================================
if page == "Поради Gemini":
    if rec.empty:
        st.warning("Немає ризикових клієнтів для пояснень.")
    else:
        st.markdown("Gemini не змінює пропозицію — він пояснює маркетологу, **чому саме вона**, "
                    "і пише **готове повідомлення клієнту**.")
        n = st.slider("Скільки клієнтів з найвищим ризиком обробити", 1, len(rec), min(30, len(rec)))
        reqs = -(-n // C.GEMINI_BATCH)
        st.caption(f"≈{reqs} запит(ів) до Gemini, близько {max(5, reqs * 8)} с. Уже оброблені клієнти беруться з кешу.")
        go = st.button("✨  Згенерувати поради", type="primary", disabled=key is None)
        if key is None:
            st.warning("Немає ключа Gemini. Додай рядок GEMINI_API_KEY=... у файл .env у папці 'dyplom code'.")
        if go:
            rows = rec.head(n).to_dict("records")
            bar = st.progress(0.0, text="Питаю Gemini…")
            try:
                g = gemini.Gemini(key)
                S.expl = g.explain(rows, progress=lambda d, t: bar.progress(d / t, text=f"Оброблено {d} з {t}"))
                S.usage = {**g.usage, "model": g.model}
                bar.progress(1.0, text="Готово")
            except gemini.GeminiError as e:
                st.error(str(e))
        if S.get("expl"):
            shown = rec[rec["customerID"].isin(S.expl)].copy()
            shown["Пояснення для маркетолога"] = shown["customerID"].map(lambda c: S.expl[c]["explanation"])
            shown["Повідомлення клієнту"] = shown["customerID"].map(lambda c: S.expl[c]["message"])
            shown["Джерело"] = shown["customerID"].map(lambda c: S.expl[c]["source"])
            st.dataframe(shown[["customerID", "risk", "offer_short", "Пояснення для маркетолога",
                                "Повідомлення клієнту", "Джерело"]].rename(
                columns={"customerID": "Клієнт", "risk": "Ризик", "offer_short": "Пропозиція"}),
                hide_index=True, width="stretch", height=380,
                column_config={"Ризик": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1, width="small"),
                               "Пояснення для маркетолога": st.column_config.TextColumn(width="large"),
                               "Повідомлення клієнту": st.column_config.TextColumn(width="large")})
            u = S.get("usage")
            if u and u["requests"]:
                st.caption(f"Модель {u['model']} · запитів: {u['requests']} · токенів: "
                           f"{u['input_tokens'] + u['output_tokens']:,} · час відповіді: {u['seconds']:.0f} с"
                           .replace(",", " "))

            st.markdown("**Картка клієнта**")
            cid = st.selectbox("Клієнт", shown["customerID"].tolist(), label_visibility="collapsed")
            r = rec[rec["customerID"] == cid].iloc[0]
            e = S.expl[cid]
            with st.container(border=True):
                a, b, c2 = st.columns(3)
                a.metric("Ризик відтоку", pct(r["risk"]))
                b.metric("Пропозиція", r["offer_short"])
                c2.metric("Очікувана вигода", money(r["value"]))
                st.markdown(f"**Причини ризику:** {core.reasons_text(r['reasons'])}")
                st.markdown(f"**Чому ця пропозиція:** {e['explanation']}")
                if e["message"]:
                    st.markdown("**Повідомлення клієнту:**")
                    st.info(e["message"])

# ======================================================================
# Вкладка 4: експорт
# ======================================================================
if page == "Експорт":
    if rec.empty:
        st.warning("Немає даних для експорту.")
    else:
        expl = S.get("expl", {})
        out = pd.DataFrame({
            "customerID": rec["customerID"],
            "Ризик відтоку, %": (100 * rec["risk"]).round(1),
            "Чек, $": rec["monthly"],
            "Причини ризику": rec["reasons"].map(core.reasons_text),
            "Пропозиція": rec["offer_name"],
            "Вартість, $": rec["cost"].round(2),
            "Очікувана вигода, $": rec["value"].round(2),
            "Пояснення": rec["customerID"].map(lambda c: expl.get(c, {}).get("explanation", "")),
            "Повідомлення клієнту": rec["customerID"].map(lambda c: expl.get(c, {}).get("message", "")),
        })
        ads = out[out["Пропозиція"] != C.NO_ACTION["name"]][["customerID", "Пропозиція", "Повідомлення клієнту"]]
        st.markdown(f"**Аудиторія для рекламного кабінету:** {len(ads)} клієнтів")
        st.download_button("⬇  CSV для Meta / Google Ads", ads.to_csv(index=False).encode("utf-8-sig"),
                           "retention_audience_ads.csv", "text/csv", type="primary")
        st.download_button("⬇  Повна таблиця з причинами й порадами", out.to_csv(index=False).encode("utf-8-sig"),
                           "retention_full.csv", "text/csv")
        st.caption("Для завантаження в Meta Ads чи Google Ads у файлі мають бути email або телефон клієнта. "
                   "У наборі Telco їх немає, тому тут експорт за customerID — у реальній CRM до нього "
                   "додаються контакти.")
        st.dataframe(out.head(20), hide_index=True, width="stretch")
