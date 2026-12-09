import pandas as pd
import streamlit as st

from prepare_data import CSV_PATH, PORTS, SEXES, encode_features
from train_model import train_model

st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢")


@st.cache_resource
def load_model(csv_modified_at):
    # CSV 更新時重新訓練，表單送出時則沿用已訓練的模型。
    return train_model()


st.title("🚢 鐵達尼號生存預測")
st.markdown("輸入乘客資料，由隨機森林模型估計生存機率。")

if not CSV_PATH.is_file():
    st.error("找不到清理後的資料。請先在專案資料夾執行 `py prepare_data.py`。")
    st.stop()

model, accuracy = load_model(CSV_PATH.stat().st_mtime_ns)

with st.form("passenger"):
    st.subheader("乘客資料")
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox("船艙等級", [1, 2, 3], index=2, format_func=lambda x: f"{x} 等艙")
        sex = st.selectbox("性別（資料集欄位）", list(SEXES), format_func=SEXES.get)
        age = st.number_input("年齡（歲）", min_value=0.0, max_value=120.0, value=30.0, step=0.1)
        fare = st.number_input("票價（英鎊）", min_value=0.0, value=15.0, step=0.01)
    with right:
        embarked = st.selectbox("登船港口", list(PORTS), format_func=PORTS.get)
        sibsp = st.number_input("同行兄弟姊妹及配偶人數", min_value=0, value=0)
        parch = st.number_input("同行父母及子女人數", min_value=0, value=0)
    submitted = st.form_submit_button("預測生存結果", type="primary")

if submitted:
    # 表單和 CSV 共用相同的特徵轉換，確保欄位定義與順序一致。
    passenger = pd.DataFrame([dict(
        pclass=pclass, sex=sex, age=age, fare=fare, embarked=embarked,
        sibsp=sibsp, parch=parch,
    )])
    features = encode_features(passenger)123
    survived = model.predict(features)[0] == 1
    survival_index = model.classes_.tolist().index(1)
    probability = float(model.predict_proba(features)[0, survival_index])
    with st.container(border=True):
        st.subheader("預測結果")
        outcome, score = st.columns(2)
        outcome.metric("預測類別", "生還" if survived else "未生還")
        score.metric("模型估計生存機率", f"{probability:.1%}")
        st.progress(probability)

with st.expander("資料與模型說明"):
    st.markdown(
        "資料來自 seaborn 的 Titanic 範例資料集。清理時移除所用欄位有缺值的紀錄，"
        "再將性別及登船港口轉為數值欄位並輸出 CSV。"
    )
    st.markdown(
        f"隨機森林使用 80% 的資料訓練，其餘 20% 用於評估。"
        f"本次測試集準確率為 **{accuracy:.1%}**。"
    )
    st.caption("生存機率是模型根據歷史樣本做出的估計，供資料科學教學使用。")
