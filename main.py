import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import platform
import os
import matplotlib.font_manager as fm

# =========================
# 한글 폰트 설정 (Windows / Mac / Linux)
# =========================
system_name = platform.system()
if system_name == "Windows":
    plt.rc('font', family='Malgun Gothic')   # 윈도우: 맑은 고딕
elif system_name == "Darwin":  # macOS
    plt.rc('font', family='AppleGothic')
else:  # Linux (예: Ubuntu, 서버 등)
    font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
    if not os.path.exists(font_path):
        print("⚠️ NanumGothic 폰트가 설치되지 않았습니다. 다음 명령어를 실행하세요:")
        print("sudo apt-get update && sudo apt-get install -y fonts-nanum")
    else:
        fontprop = fm.FontProperties(fname=font_path)
        plt.rc('font', family=fontprop.get_name())

plt.rc('axes', unicode_minus=False)  # 음수 부호 깨짐 방지

# =========================
# 데이터 불러오기
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv("equipment_anomaly_data.csv")
    return df

df = load_data()

# =========================
# 사이드바 설정
# =========================
st.sidebar.header("필터 옵션")

equipment_options = df["equipment"].unique()
selected_equipment = st.sidebar.multiselect("장비 선택", equipment_options, default=equipment_options)

location_options = df["location"].unique()
selected_location = st.sidebar.multiselect("위치 선택", location_options, default=location_options)

# 데이터 필터링
filtered_df = df[
    (df["equipment"].isin(selected_equipment)) &
    (df["location"].isin(selected_location))
]

# =========================
# 대시보드 제목
# =========================
st.title("장비 이상 탐지 대시보드")
st.markdown("필터를 활용해 데이터를 탐색하고, 요약 통계 및 시각화를 확인할 수 있습니다.")

# =========================
# 탭 구성
# =========================
tab1, tab2, tab3 = st.tabs(["📊 요약 통계", "📈 차트 분석", "🔍 조건 필터링"])

# =========================
# 1. 요약 통계 탭
# =========================
with tab1:
    st.subheader("데이터 요약 통계")
    st.write(filtered_df.describe())

    faulty_rate = filtered_df["faulty"].mean() * 100
    st.metric("이상 발생률 (%)", f"{faulty_rate:.2f}%")

# =========================
# 2. 차트 분석 탭
# =========================
with tab2:
    st.subheader("센서 데이터 분포 및 상관관계")

    selected_feature = st.selectbox("히스토그램 변수 선택", ["temperature", "pressure", "vibration", "humidity"])

    # faulty 기준 색상 구분 히스토그램
    fig, ax = plt.subplots()
    sns.histplot(
        data=filtered_df,
        x=selected_feature,
        hue="faulty",
        bins=30,
        palette={0: "blue", 1: "red"},
        ax=ax,
        element="step"
    )
    ax.set_title(f"{selected_feature} 분포 (0=정상, 1=이상)", fontsize=13)
    st.pyplot(fig)

    # Heatmap
    fig, ax = plt.subplots()
    sns.heatmap(filtered_df[["temperature", "pressure", "vibration", "humidity", "faulty"]].corr(),
                annot=True, cmap="coolwarm", ax=ax)
    ax.set_title("변수 간 상관관계 Heatmap", fontsize=13)
    st.pyplot(fig)

# =========================
# 3. 조건 필터링 탭
# =========================
with tab3:
    st.subheader("조건별 데이터 필터링")

    temp_range = st.slider("온도 범위 선택", float(df["temperature"].min()), float(df["temperature"].max()), 
                           (float(df["temperature"].min()), float(df["temperature"].max())))
    press_range = st.slider("압력 범위 선택", float(df["pressure"].min()), float(df["pressure"].max()), 
                            (float(df["pressure"].min()), float(df["pressure"].max())))
    vib_range = st.slider("진동 범위 선택", float(df["vibration"].min()), float(df["vibration"].max()), 
                          (float(df["vibration"].min()), float(df["vibration"].max())))

    cond_df = filtered_df[
        (filtered_df["temperature"].between(temp_range[0], temp_range[1])) &
        (filtered_df["pressure"].between(press_range[0], press_range[1])) &
        (filtered_df["vibration"].between(vib_range[0], vib_range[1]))
    ]

    st.write(f"필터링된 데이터 개수: {cond_df.shape[0]} 행")
    st.dataframe(cond_df.head(20))

    # 필터링 결과 히스토그램
    st.subheader("필터링 결과 히스토그램")
    selected_cond_feature = st.selectbox("히스토그램 변수 선택 (조건 필터링 적용)", ["temperature", "pressure", "vibration", "humidity"])

    fig, ax = plt.subplots()
    sns.histplot(
        data=cond_df,
        x=selected_cond_feature,
        hue="faulty",
        bins=30,
        palette={0: "blue", 1: "red"},
        ax=ax,
        element="step"
    )
    ax.set_title(f"{selected_cond_feature} 분포 (필터링 적용, 0=정상, 1=이상)", fontsize=13)
    st.pyplot(fig)

