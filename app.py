import streamlit as st
import pandas as pd
import numpy as np
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

@st.cache_resource
def load_model():
    with open('model.pickle', 'rb') as f:
        model = pickle.load(f)
    return model

@st.cache_data
def load_data():
    return pd.read_csv('cleaned_train_data.csv')

try:
    model = load_model()
    df_train = load_data()
except:
    st.error("Не удалось загрузить модель или данные")
    st.stop()

st.title("🚗 Предсказание стоимости автомобиля")
st.write("Приложение для предсказания цены автомобиля")

page = st.sidebar.selectbox("Выберите раздел", ["EDA", "Предсказание"])

if page == "EDA":
    st.header("Разведочный анализ данных")
    
    st.subheader("Распределение целевой переменной")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(df_train['selling_price'], kde=True, ax=ax, bins=50)
    ax.set_xlabel('Цена продажи')
    ax.set_ylabel('Частота')
    st.pyplot(fig)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Средняя", f"{df_train['selling_price'].mean():,.0f}")
    col2.metric("Медиана", f"{df_train['selling_price'].median():,.0f}")
    col3.metric("Мин", f"{df_train['selling_price'].min():,.0f}")
    col4.metric("Макс", f"{df_train['selling_price'].max():,.0f}")

    st.subheader("Зависимость цены от признаков")
    num_cols = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']
    selected = st.selectbox("Выберите признак", num_cols)
    
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    sns.scatterplot(x=selected, y='selling_price', data=df_train, alpha=0.5, ax=ax2)
    ax2.set_title(f'Цена vs {selected}')
    st.pyplot(fig2)

    st.subheader("Матрица корреляций")
    numeric_cols = df_train.select_dtypes(include=[np.number])
    fig3, ax3 = plt.subplots(figsize=(10, 8))
    sns.heatmap(numeric_cols.corr(), annot=True, fmt=".2f", cmap='coolwarm', ax=ax3)
    st.pyplot(fig3)
    
    st.subheader("Влияние категориальных признаков")
    cat_cols = ['fuel', 'seller_type', 'transmission', 'owner']
    selected_cat = st.selectbox("Выберите категориальный признак", cat_cols)
    
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    sns.boxplot(x=selected_cat, y='selling_price', data=df_train, ax=ax4)
    plt.xticks(rotation=45)
    st.pyplot(fig4)

elif page == "Предсказание":
    st.header("Предсказание цены")
    
    tab1, tab2 = st.tabs(["Ручной ввод", "CSV файл"])
    
    def get_cat_columns():
        df = load_data()
        if 'brand_top10' not in df.columns and 'name' in df.columns:
            df['brand'] = df['name'].str.split().str[0]
            top_brands = df['brand'].value_counts().head(10).index
            df['brand_top10'] = df['brand'].apply(lambda x: x if x in top_brands else 'Other')
        
        cat_features = ['fuel', 'seller_type', 'transmission', 'owner', 'brand_top10', 'seats']
        available = [f for f in cat_features if f in df.columns]
        if available:
            dummies = pd.get_dummies(df[available], drop_first=True)
            return dummies.columns.tolist()
        return []
    
    def preprocess(df):
        df = df.copy()
        
        if 'mileage' in df.columns and df['mileage'].dtype == 'object':
            df['mileage'] = df['mileage'].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)
        if 'engine' in df.columns and df['engine'].dtype == 'object':
            df['engine'] = df['engine'].astype(str).str.extract(r'(\d+)')[0].astype(float)
        if 'max_power' in df.columns and df['max_power'].dtype == 'object':
            df['max_power'] = df['max_power'].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)
        
        if 'name' in df.columns and 'brand_top10' not in df.columns:
            df['brand'] = df['name'].str.split().str[0]
            df_ref = load_data()
            if 'brand' not in df_ref.columns and 'name' in df_ref.columns:
                df_ref['brand'] = df_ref['name'].str.split().str[0]
            if 'brand' in df_ref.columns:
                top_brands = df_ref['brand'].value_counts().head(10).index
                df['brand_top10'] = df['brand'].apply(lambda x: x if x in top_brands else 'Other')
        
        cat_features = ['fuel', 'seller_type', 'transmission', 'owner', 'brand_top10', 'seats']
        available_cat = [f for f in cat_features if f in df.columns]
        
        if available_cat:
            X_cat = pd.get_dummies(df[available_cat], drop_first=True)
            train_cat_cols = get_cat_columns()
            
            if train_cat_cols:
                for col in train_cat_cols:
                    if col not in X_cat.columns:
                        X_cat[col] = 0
                X_cat = X_cat[train_cat_cols]
            
            num_features = ['year', 'km_driven', 'mileage', 'engine', 'max_power']
            available_num = [f for f in num_features if f in df.columns]
            if available_num:
                X_num = df[available_num]
                return pd.concat([X_num, X_cat], axis=1)
            return X_cat
        
        num_features = ['year', 'km_driven', 'mileage', 'engine', 'max_power']
        available_num = [f for f in num_features if f in df.columns]
        if available_num:
            return df[available_num]
        
        return df
    
    with tab1:
        st.subheader("Введите параметры")
        
        col1, col2 = st.columns(2)
        with col1:
            year = st.number_input("Год", 1990, 2024, 2015)
            km_driven = st.number_input("Пробег", 0, value=50000)
            mileage = st.number_input("Расход", 0.0, value=20.0, step=0.1)
            engine = st.number_input("Объем двигателя", 0, value=1200)
            max_power = st.number_input("Мощность", 0.0, value=80.0, step=0.1)
        
        with col2:
            df_ref = load_data()
            
            fuel = st.selectbox("Топливо", df_ref['fuel'].unique() if 'fuel' in df_ref.columns else ['Petrol', 'Diesel'])
            seller_type = st.selectbox("Тип продавца", df_ref['seller_type'].unique() if 'seller_type' in df_ref.columns else ['Individual', 'Dealer'])
            transmission = st.selectbox("Коробка", df_ref['transmission'].unique() if 'transmission' in df_ref.columns else ['Manual', 'Automatic'])
            owner = st.selectbox("Владелец", df_ref['owner'].unique() if 'owner' in df_ref.columns else ['First Owner', 'Second Owner'])
            seats = st.number_input("Места", 2, 14, 5)
            
            brand_method = st.radio("Бренд", ["По названию", "Из списка"])
            if brand_method == "По названию":
                car_name = st.text_input("Название", "Maruti Swift")
            else:
                if 'name' in df_ref.columns:
                    df_ref['brand'] = df_ref['name'].str.split().str[0]
                    top_brands = df_ref['brand'].value_counts().head(10).index.tolist()
                    top_brands.append('Other')
                else:
                    top_brands = ['Maruti', 'Hyundai', 'Mahindra', 'Tata', 'Honda', 'Other']
                brand_top10 = st.selectbox("Бренд", top_brands)
        
        if st.button("Предсказать"):
            try:
                data = {
                    'year': [year],
                    'km_driven': [km_driven],
                    'mileage': [mileage],
                    'engine': [engine],
                    'max_power': [max_power],
                    'seats': [seats],
                    'fuel': [fuel],
                    'seller_type': [seller_type],
                    'transmission': [transmission],
                    'owner': [owner]
                }
                
                if brand_method == "По названию":
                    data['name'] = [car_name]
                else:
                    data['brand_top10'] = [brand_top10]
                
                df_input = pd.DataFrame(data)
                X = preprocess(df_input)
                
                # Выравнивание с моделью
                if hasattr(model, 'feature_names_in_'):
                    X = X.reindex(columns=model.feature_names_in_, fill_value=0)
                
                pred = model.predict(X)[0]
                st.success(f"Предсказанная цена: {pred:,.2f}")
                
            except Exception as e:
                st.error(f"Ошибка: {e}")
    
    with tab2:
        st.subheader("Загрузите CSV")
        st.write("CSV должен содержать колонки: year, km_driven, mileage, engine, max_power, seats, fuel, seller_type, transmission, owner")
        
        uploaded = st.file_uploader("Выберите файл", type="csv")
        
        if uploaded:
            df_upload = pd.read_csv(uploaded)
            st.write("Первые строки:")
            st.dataframe(df_upload.head())
            
            required = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats', 
                       'fuel', 'seller_type', 'transmission', 'owner']
            missing = [c for c in required if c not in df_upload.columns]
            if missing:
                st.warning(f"Отсутствуют: {', '.join(missing)}")
            
            if st.button("Предсказать для всех"):
                try:
                    X = preprocess(df_upload)
                    
                    if hasattr(model, 'feature_names_in_'):
                        X = X.reindex(columns=model.feature_names_in_, fill_value=0)
                    
                    preds = model.predict(X)
                    df_upload['Predicted_Price'] = preds
                    
                    st.write("Результаты:")
                    st.dataframe(df_upload[['year', 'fuel', 'transmission', 'engine', 'max_power', 'Predicted_Price']].head(20))
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Средняя", f"{preds.mean():,.2f}")
                    col2.metric("Мин", f"{preds.min():,.2f}")
                    col3.metric("Макс", f"{preds.max():,.2f}")
                    
                    csv = df_upload.to_csv(index=False).encode('utf-8')
                    st.download_button("Скачать CSV", csv, "predictions.csv", "text/csv")
                    
                except Exception as e:
                    st.error(f"Ошибка: {e}")
    
    st.markdown("---")
    st.header("Веса модели")
    
    try:
        if hasattr(model, 'coef_'):
            coeffs = model.coef_
            if hasattr(model, 'feature_names_in_'):
                names = model.feature_names_in_
            else:
                names = [f"Feature {i}" for i in range(len(coeffs))]
        elif hasattr(model, 'named_steps'):
            for step_name, step in model.named_steps.items():
                if hasattr(step, 'coef_'):
                    coeffs = step.coef_
                    names = [f"Feature {i}" for i in range(len(coeffs))]
                    break
            else:
                coeffs = None
        else:
            coeffs = None
        
        if coeffs is not None:
            df_coeffs = pd.DataFrame({'Feature': names, 'Weight': coeffs})
            df_coeffs = df_coeffs.sort_values('Weight', ascending=False)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.barplot(x='Weight', y='Feature', data=df_coeffs.head(20), ax=ax)
            st.pyplot(fig)
        else:
            st.info("Не удалось получить веса модели")
    except:
        st.warning("Ошибка при визуализации весов")
