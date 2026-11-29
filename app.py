# Пункт 8 задания: оформление в Streamlit.
# Запуск:  streamlit run app.py
# Рядом с app.py должен лежать train.csv (или его можно загрузить на странице).
# Приложение обучает ту же модель, что и в отчёте: LightGBM + калибровка методом Платта (sigmoid).

import io
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
st.set_page_config(page_title='Удовлетворённость пассажиров', layout='wide')

RATING_COLS = ['Inflight wifi service', 'Departure/Arrival time convenient', 'Ease of Online booking',
               'Gate location', 'Food and drink', 'Online boarding', 'Seat comfort',
               'Inflight entertainment', 'On-board service', 'Leg room service', 'Baggage handling',
               'Checkin service', 'Inflight service', 'Cleanliness']


def prepare(df):
    """Та же подготовка данных, что и в отчёте."""
    df = df.drop(columns=['Unnamed: 0', 'id'], errors='ignore').copy()
    df['Gender'] = df['Gender'].map({'Female': 0, 'Male': 1})
    df['Customer Type'] = df['Customer Type'].map({'disloyal Customer': 0, 'Loyal Customer': 1})
    df['Type of Travel'] = df['Type of Travel'].map({'Personal Travel': 0, 'Business travel': 1})
    df['Class'] = df['Class'].map({'Eco': 0, 'Eco Plus': 1, 'Business': 2})
    if 'satisfaction' in df.columns:
        df['satisfaction'] = df['satisfaction'].map({'neutral or dissatisfied': 0, 'satisfied': 1})
    df.columns = df.columns.str.replace(' ', '_').str.replace('/', '_').str.replace('-', '_')
    return df


@st.cache_resource
def train_models(data_bytes):
    """Обучаем модель один раз, потом Streamlit берёт её из кэша."""
    df = prepare(pd.read_csv(io.BytesIO(data_bytes)))
    X = df.drop(columns='satisfaction')
    y = df['satisfaction']
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    median_delay = X_train['Arrival_Delay_in_Minutes'].median()
    X_train = X_train.fillna({'Arrival_Delay_in_Minutes': median_delay})
    X_val = X_val.fillna({'Arrival_Delay_in_Minutes': median_delay})

    model = LGBMClassifier(random_state=42, verbose=-1)
    model.fit(X_train, y_train)

    try:
        from sklearn.frozen import FrozenEstimator
        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method='sigmoid')
    except ImportError:
        calibrated = CalibratedClassifierCV(model, method='sigmoid', cv='prefit')
    calibrated.fit(X_val, y_val)

    explainer = shap.TreeExplainer(model)
    return model, calibrated, explainer, list(X.columns)


st.title('Будет ли пассажир доволен полётом?')
st.write('Введите данные пассажира слева. Модель (LightGBM) скажет вероятность того, что пассажир доволен, '
         'а диаграмма SHAP покажет, какие признаки повлияли на ответ.')

# данные для обучения
if os.path.exists('train.csv'):
    with open('train.csv', 'rb') as f:
        data_bytes = f.read()
else:
    uploaded = st.file_uploader('Файл train.csv не найден рядом с app.py. Загрузите его:', type='csv')
    if uploaded is None:
        st.stop()
    data_bytes = uploaded.getvalue()

with st.spinner('Обучаю модель (это нужно только при первом запуске)...'):
    model, calibrated, explainer, feature_names = train_models(data_bytes)

# форма с признаками пассажира
st.sidebar.header('Данные пассажира')
passenger = {
    'Gender': st.sidebar.selectbox('Пол (Gender)', ['Female', 'Male']),
    'Customer Type': st.sidebar.selectbox('Тип клиента (Customer Type)', ['Loyal Customer', 'disloyal Customer']),
    'Age': st.sidebar.slider('Возраст (Age)', 7, 85, 40),
    'Type of Travel': st.sidebar.selectbox('Цель поездки (Type of Travel)', ['Business travel', 'Personal Travel']),
    'Class': st.sidebar.selectbox('Класс (Class)', ['Business', 'Eco Plus', 'Eco']),
    'Flight Distance': st.sidebar.number_input('Дальность полёта (Flight Distance)', 31, 5000, 1000),
}
st.sidebar.subheader('Оценки услуг (0 — не оценивал, 1–5 — оценка)')
for col in RATING_COLS:
    passenger[col] = st.sidebar.slider(col, 0, 5, 3)
st.sidebar.subheader('Задержки, минуты')
passenger['Departure Delay in Minutes'] = st.sidebar.number_input('Задержка вылета', 0, 1600, 0)
passenger['Arrival Delay in Minutes'] = st.sidebar.number_input('Задержка прилёта', 0, 1600, 0)

row = prepare(pd.DataFrame([passenger]))[feature_names]

# предсказание
proba_raw = model.predict_proba(row)[0, 1]
proba_cal = calibrated.predict_proba(row)[0, 1]

st.subheader('Вероятность, что пассажир доволен')
col1, col2 = st.columns(2)
col1.metric('После калибровки', f'{proba_cal:.1%}')
col2.metric('До калибровки', f'{proba_raw:.1%}')
if proba_cal >= 0.5:
    st.success('Модель считает, что пассажир **доволен** (satisfied).')
else:
    st.error('Модель считает, что пассажир **недоволен или нейтрален** (neutral or dissatisfied).')

# объяснение SHAP для этого пассажира
st.subheader('Почему модель так решила (SHAP waterfall)')
st.write('Внизу E[f(X)] — среднее предсказание модели. Красные полоски толкают к «доволен», синие — к «недоволен». '
         'Наверху f(x) — итог для этого пассажира (в log-odds: больше 0 значит вероятность больше 50%).')
sv = explainer(row)
if len(sv.shape) == 3:
    sv = sv[:, :, 1]
plt.figure()
shap.plots.waterfall(sv[0], max_display=12, show=False)
st.pyplot(plt.gcf(), clear_figure=True)