import base64
import io
import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
TEAL = "#13776f"
INK = "#163838"
AMBER = "#b96236"
MUTED = "#a8c8c0"
SAT = "satisfaction"

CATEGORIES = {
    "Class": {"Business": "Бизнес", "Eco Plus": "Эконом плюс", "Eco": "Эконом"},
    "Type of Travel": {"Business travel": "Деловая", "Personal Travel": "Личная"},
    "Customer Type": {"Loyal Customer": "Лояльный", "disloyal Customer": "Нелояльный"},
    "Gender": {"Female": "Женский", "Male": "Мужской"},
}
LABELS = {
    "Class": "Класс перелёта", "Type of Travel": "Цель поездки", "Customer Type": "Тип клиента",
    "Gender": "Пол", "Age": "Возраст", "Flight Distance": "Дальность полёта",
    "Departure Delay in Minutes": "Задержка вылета", "Arrival Delay in Minutes": "Задержка прилёта",
}
SERVICES = {
    "Inflight wifi service": "Wi-Fi на борту", "Departure/Arrival time convenient": "Удобство расписания",
    "Ease of Online booking": "Онлайн-бронирование", "Gate location": "Расположение выхода",
    "Food and drink": "Еда и напитки", "Online boarding": "Онлайн-регистрация",
    "Seat comfort": "Комфорт кресла", "Inflight entertainment": "Развлечения на борту",
    "On-board service": "Сервис на борту", "Leg room service": "Место для ног",
    "Baggage handling": "Обработка багажа", "Checkin service": "Регистрация на стойке",
    "Inflight service": "Обслуживание в полёте", "Cleanliness": "Чистота",
}
LABELS.update(SERVICES)

st.set_page_config(page_title="Удовлетворённость пассажиров", layout="wide")
st.markdown("""<style>
.stMainBlockContainer {max-width:1380px; padding-top:2.3rem; padding-bottom:2rem}
h1 {font-size:clamp(1.65rem, 3vw, 2.65rem)!important; letter-spacing:-.045em; line-height:1.18}
h3 {font-size:1.15rem!important; letter-spacing:-.025em}
[data-testid="stMetric"] {background:white; border:1px solid #d8e4df; border-radius:12px; padding:12px 17px}
[data-testid="stMetricValue"] {color:#12534f; font-variant-numeric:tabular-nums; font-weight:650}
[data-testid="stVerticalBlockBorderWrapper"] {background:white; border-color:#d8e4df}
[data-testid="stCaptionContainer"] {color:#4b6461}
.st-key-page div[role="radiogroup"] {display:flex; gap:4px; flex-wrap:wrap}
.st-key-page label {margin:0!important; padding:6px 15px 6px 11px; border-radius:8px; color:#425d58}
.st-key-page label:has(input:checked) {background:#d5e9e2; color:#174e48}
.st-key-page label:focus-within {outline:2px solid #17766d; outline-offset:1px}
@media (max-width:700px) {.stMainBlockContainer {padding-top:2rem} }
</style>""", unsafe_allow_html=True)


def count(n):
    return f"{n:,}".replace(",", " ")


def percent(n):
    return f"{n:.1%}".replace(".", ",")


def metrics(items):
    for col, (name, value) in zip(st.columns(len(items)), items):
        col.metric(name, value)


def chart(plot, height):
    plot = (plot.properties(height=height, background="transparent")
            .configure_view(stroke=None)
            .configure_axis(gridColor="#e1e9e6", domain=False, tickSize=0,
                            labelColor="#465c59", titleColor="#465c59",
                            labelFontSize=12, labelPadding=6, titlePadding=10))
    st.altair_chart(plot, width="stretch", theme=None)


def choice(label, options, key, names=None):
    return st.selectbox(label, options, key=key, format_func=(names.get if names else str))


@st.cache_data(show_spinner=False)
def read_data(data_bytes):
    return pd.read_csv(io.BytesIO(data_bytes))


def overview(df):
    left, right = st.columns(2)
    with left:
        group = choice("Класс перелёта", ["Все", *CATEGORIES["Class"]], "filter_class",
                       {"Все": "Все классы", **CATEGORIES["Class"]})
    with right:
        trip = choice("Цель поездки", ["Все", *CATEGORIES["Type of Travel"]], "filter_trip",
                      {"Все": "Все поездки", **CATEGORIES["Type of Travel"]})
    subset = df
    if group != "Все":
        subset = subset[subset["Class"] == group]
    if trip != "Все":
        subset = subset[subset["Type of Travel"] == trip]
    if subset.empty:
        st.info("В этой группе нет пассажиров.")
        return
    satisfied = (subset[SAT] == "satisfied")
    metrics([("Пассажиры", count(len(subset))), ("Довольны полётом", percent(satisfied.mean())),
             ("Нейтральны или недовольны", percent(1 - satisfied.mean()))])
    left, right = st.columns([1, 1.15])
    with left, st.container(border=True):
        st.subheader("Довольные пассажиры по группам")
        category = choice("Группировать по", list(CATEGORIES), "cohort", LABELS)
        frame = (satisfied.groupby(subset[category]).agg(["mean", "size"]).reset_index()
                 .rename(columns={"mean": "Доля", "size": "Пассажиры"}))
        frame["Группа"] = frame[category].map(CATEGORIES[category])
        axis = alt.X("Доля:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%"), title=None)
        base = alt.Chart(frame).encode(x=axis, y=alt.Y("Группа:N", sort="-x", title=None),
                                       tooltip=["Группа", alt.Tooltip("Доля:Q", format=".1%"), "Пассажиры:Q"])
        chart(base.mark_bar(size=28, color=TEAL, cornerRadiusEnd=4) +
              base.mark_text(align="left", dx=5, color=INK).encode(text=alt.Text("Доля:Q", format=".1%")), 160)
    with right, st.container(border=True):
        st.subheader("Удовлетворённость по оценке услуги")
        service = choice("Услуга", ["Online boarding", *[s for s in SERVICES if s != "Online boarding"]],
                         "service", SERVICES)
        valid = subset[service].between(1, 5)
        ratings = satisfied[valid].groupby(subset.loc[valid, service]).agg(["mean", "size"]).reset_index()
        ratings.columns = ["Оценка", "Доля", "Пассажиры"]
        base = alt.Chart(ratings).encode(
            x=alt.X("Оценка:Q", scale=alt.Scale(domain=[1, 5]), axis=alt.Axis(values=[1, 2, 3, 4, 5]), title=None),
            y=alt.Y("Доля:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%"), title=None),
            tooltip=["Оценка:Q", alt.Tooltip("Доля:Q", format=".1%"), "Пассажиры:Q"])
        chart(base.mark_area(color=MUTED, opacity=.28) + base.mark_line(color=TEAL, strokeWidth=3, point=True), 160)
    left, right = st.columns([1, 1.15])
    with left, st.container(border=True):
        st.subheader("Оценки услуг")
        st.caption("Средний балл среди ответивших · шкала от 1 до 5")
        scores = subset[list(SERVICES)]
        values = scores.where((scores >= 1) & (scores <= 5))
        summary = pd.DataFrame({"Балл": values.mean(), "Ответы": values.count()})
        summary["Услуга"] = summary.index.map(SERVICES)
        base = alt.Chart(summary).encode(
            y=alt.Y("Услуга:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
            x=alt.X("Балл:Q", scale=alt.Scale(domain=[0, 5]), title=None),
            tooltip=["Услуга", alt.Tooltip("Балл", format=".2f"), "Ответы"])
        chart(base.mark_bar(color=TEAL, size=12, cornerRadiusEnd=3) +
              base.mark_text(dx=5, align="left", color=INK).encode(text=alt.Text("Балл", format=".2f")), 325)

    with right, st.container(border=True):
        st.subheader("Распределение пассажиров")
        bins = {
            "Возраст": ("Age", [0, 18, 30, 45, 60, float("inf")], ["До 18", "18–29", "30–44", "45–59", "60+"]),
            "Задержка прилёта, мин": ("Arrival Delay in Minutes", [0, 1, 16, 31, 61, float("inf")],
                                       ["0", "1–15", "16–30", "31–60", "61+"]),
            "Дальность полёта": ("Flight Distance", [0, 500, 1000, 2000, 3000, float("inf")],
                                 ["До 500", "500–999", "1000–1999", "2000–2999", "3000+"]),
        }
        dimension = st.selectbox("Показатель", list(bins), key="distribution")
        field, edges, labels = bins[dimension]
        buckets = pd.cut(subset[field], bins=edges, labels=labels, right=False)
        groups = satisfied.map({True: "Довольны", False: "Нейтральны или недовольны"})
        distribution = pd.crosstab(buckets, groups, dropna=False).rename_axis("Группа").reset_index()
        bars = distribution.melt(id_vars="Группа", var_name="Ответ", value_name="Пассажиры")
        bars_chart = alt.Chart(bars).mark_bar(size=26).encode(
            x=alt.X("Группа:O", sort=labels, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Пассажиры:Q", title="Пассажиры", axis=alt.Axis(format="~s")),
            color=alt.Color("Ответ:N", scale=alt.Scale(domain=["Довольны", "Нейтральны или недовольны"],
                                range=[TEAL, MUTED]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Группа", "Ответ", "Пассажиры:Q"])
        chart(bars_chart, 257)
        missing = int(subset[field].isna().sum())
        if missing:
            st.caption(f"Без данных: {count(missing)}")


@st.cache_data(show_spinner=False)
def report_data():
    # These tables and figures belong to the bundled, evaluated notebook export.
    html = (ROOT / "airline_classification_report.html").read_text(encoding="utf-8")
    tables = pd.read_html(io.StringIO(html), flavor="lxml")
    comparison = next(t for t in tables if "Модель" in t)
    calibration = next(t for t in tables if "После калибровки" in t).set_index("Unnamed: 0")
    images = [base64.b64decode(s) for s in re.findall(r'src="data:image/png;base64,([^"]+)', html)]
    return comparison, calibration, images


def model_page():
    comparison, calibration, images = report_data()
    st.caption("Результаты учебной работы · тестовая выборка: 25 976 пассажиров")
    results = comparison[comparison["Выборка"] == "test"]
    best = results.set_index("Модель").loc["LightGBM"]
    metrics([("Accuracy · LightGBM", percent(best["Accuracy"])), ("F1 · LightGBM", f'{best["F1"]:.3f}'),
             ("ROC-AUC · LightGBM", f'{best["ROC-AUC"]:.3f}')])
    with st.container(border=True):
        st.subheader("Сравнение моделей")
        metric = st.radio("Метрика", ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                          horizontal=True, label_visibility="collapsed", key="model_metric")
        base = alt.Chart(results).encode(
            y=alt.Y("Модель:N", sort="-x", title=None, axis=alt.Axis(labelLimit=180)),
            x=alt.X(f"{metric}:Q", scale=alt.Scale(domain=[0, 1.09]), axis=alt.Axis(values=[0,.25,.5,.75,1]), title=metric),
            tooltip=["Модель", alt.Tooltip(f"{metric}:Q", format=".4f")])
        chart(base.mark_bar(size=22, cornerRadiusEnd=4).encode(
            color=alt.condition(alt.datum["Модель"] == "LightGBM", alt.value(TEAL), alt.value(MUTED))) +
            base.mark_text(align="left", dx=5, color=INK).encode(text=alt.Text(f"{metric}:Q", format=".4f")), 140)
    with st.container(border=True):
        st.subheader("Диагностика моделей")
        view = st.selectbox("График", ["Матрица ошибок", "Калибровка", "Важность признаков · SHAP",
                                      "Влияние признаков · SHAP", "Примеры прогнозов · SHAP"], key="diagnostic")
        if view == "Матрица ошибок":
            plots = {"LightGBM": 7, "Случайный лес": 6, "Логистическая регрессия": 5}
            model = st.radio("Модель", plots, horizontal=True, key="matrix_model")
            st.image(images[plots[model]], width=540)
        elif view == "Калибровка":
            st.image(images[16], width="stretch")
            st.dataframe(calibration.rename_axis("Метрика").style.format("{:.4f}"), width="stretch")
        elif view == "Примеры прогнозов · SHAP":
            cases = {"Верно · нейтрален или недоволен": 12, "Верно · доволен": 13,
                     "Ошибка · предсказано «доволен»": 14, "Ошибка · предсказано «нейтрален или недоволен»": 15}
            case = st.selectbox("Пример из тестовой выборки", list(cases), key="error_case")
            st.image(images[cases[case]], width=800)
        else:
            st.image(images[8 if view.startswith("Важность") else 9], width=680)
    st.download_button("Скачать полный отчёт", (ROOT / "airline_classification_report.html").read_bytes(),
                       file_name="airline_classification_report.html", mime="text/html")


def prepare(df):
    data = df.drop(columns=["Unnamed: 0", "id"], errors="ignore").copy()
    encodings = {
        "Gender": {"Female": 0, "Male": 1},
        "Customer Type": {"disloyal Customer": 0, "Loyal Customer": 1},
        "Type of Travel": {"Personal Travel": 0, "Business travel": 1},
        "Class": {"Eco": 0, "Eco Plus": 1, "Business": 2},
    }
    for field, mapping in encodings.items():
        data[field] = data[field].map(mapping)
    if SAT in data:
        data[SAT] = data[SAT].map({"neutral or dissatisfied": 0, "satisfied": 1})
    data.columns = data.columns.str.replace(r"[ /-]", "_", regex=True)
    return data


@st.cache_resource(show_spinner=False)
def train_models(data_bytes):
    import shap
    from lightgbm import LGBMClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator
    from sklearn.model_selection import train_test_split

    data = prepare(read_data(data_bytes))
    target = data.pop(SAT)
    train, val, y_train, y_val = train_test_split(data, target, test_size=.2, stratify=target, random_state=42)
    delay = "Arrival_Delay_in_Minutes"
    fill = {delay: train[delay].median()}
    model = LGBMClassifier(random_state=42, verbose=-1, n_jobs=2).fit(train.fillna(fill), y_train)
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(val.fillna(fill), y_val)
    return model, calibrated, shap.TreeExplainer(model), list(data.columns)


def passenger_inputs():
    with st.container(border=True):
        st.subheader("Профиль пассажира")
        cols = st.columns(2)
        row = {}
        for i, key in enumerate(CATEGORIES):
            with cols[i % 2]:
                row[key] = choice(LABELS[key], list(CATEGORIES[key]), "p_" + key, CATEGORIES[key])
        st.session_state.setdefault("p_age", 40)
        st.session_state.setdefault("p_dist", 1000)
        with cols[0]:
            row["Age"] = st.number_input("Возраст, лет", 7, 85, key="p_age")
        with cols[1]:
            row["Flight Distance"] = st.number_input("Дальность полёта", 31, 5000, key="p_dist")
        with st.expander("Задержки рейса"):
            for key in ["Departure Delay in Minutes", "Arrival Delay in Minutes"]:
                row[key] = st.number_input(LABELS[key] + ", мин", 0, 1600, key="p_" + key)
        with st.expander("Оценки 14 услуг"):
            st.caption("0 — без оценки, от 1 до 5 — оценка пассажира")
            for key, name in SERVICES.items():
                st.session_state.setdefault("p_" + key, 3)
                row[key] = st.slider(name, 0, 5, key="p_" + key)
        return row


def forecast(data_bytes):
    left, right = st.columns([1, 1.45])
    with left:
        passenger = passenger_inputs()
    with right, st.container(border=True):
        st.subheader("Вероятность удовлетворённости")
        with st.spinner("Подготовка модели…"):
            model, calibrated, explainer, columns = train_models(data_bytes)
        row = prepare(pd.DataFrame([passenger]))[columns]
        raw = model.predict_proba(row)[0, 1]
        prob = calibrated.predict_proba(row)[0, 1]
        metrics([("После калибровки", percent(prob)), ("До калибровки", percent(raw))])
        st.progress(float(prob))
        verdict = "доволен" if prob >= .5 else "нейтрален или недоволен"
        st.markdown(f"Прогноз: **{verdict}** · порог 50%")
        st.divider()
        st.subheader("Что повлияло на прогноз")
        st.caption("8 наибольших вкладов SHAP до калибровки · логарифм шансов")
        explanation = explainer(row)
        if len(explanation.shape) == 3:
            explanation = explanation[:, :, 1]
        names = {re.sub(r"[ /-]", "_", key): label for key, label in LABELS.items()}
        factors = pd.DataFrame({"Признак": [names.get(c, c) for c in columns], "Вклад": explanation.values[0]})
        factors["Сила"] = factors["Вклад"].abs()
        factors = factors.nlargest(8, "Сила")
        factors["Направление"] = factors["Вклад"].map(lambda v: "Повышает" if v >= 0 else "Снижает")
        plot = alt.Chart(factors).mark_bar(size=16, cornerRadius=2).encode(
            y=alt.Y("Признак:N", sort=list(factors["Признак"]), title=None, axis=alt.Axis(labelLimit=170)),
            x=alt.X("Вклад:Q", title="Вклад SHAP", axis=alt.Axis(format="+.1f")),
            color=alt.Color("Направление:N", scale=alt.Scale(domain=["Повышает", "Снижает"], range=[TEAL, AMBER]),
                            legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["Признак", "Направление", alt.Tooltip("Вклад", format="+.2f")])
        zero = alt.Chart(pd.DataFrame({"ноль": [0]})).mark_rule(color=INK).encode(x="ноль:Q")
        chart(plot + zero, 210)


st.title("Удовлетворённость пассажиров")
# Preserve the user's settings when switching between sections.
for k in list(st.session_state):
    if k != "page" and (k.startswith(("filter_", "p_")) or k in {
            "cohort", "service", "distribution", "model_metric", "diagnostic", "matrix_model", "error_case"}):
        st.session_state[k] = st.session_state[k]
page = st.radio("Раздел", ["Обзор", "Модели", "Прогноз пассажира"], horizontal=True,
                label_visibility="collapsed", key="page")
if page == "Модели":
    model_page()
else:
    data_path = ROOT / "train.csv"
    if data_path.exists():
        data_bytes = data_path.read_bytes()
    else:
        uploaded = st.file_uploader("Загрузить train.csv", type="csv")
        if uploaded is None:
            st.stop()
        data_bytes = uploaded.getvalue()
    if page == "Обзор":
        overview(read_data(data_bytes))
    else:
        forecast(data_bytes)
