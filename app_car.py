import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Car Evolution Dashboard", page_icon="🚗", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("automotive_evolution_clean.csv")

df = load_data()

st.title("🚗 Car Evolution Dashboard: From ICE to Electric Vehicles")
st.markdown("**Mini Project 2 : Data Visualization and Analytics** | จัดทำโดย นายปรัชญา วงษ์ภา (056860405042-3)")

# Sidebar Filters
st.sidebar.header("ตัวกรองข้อมูล (Filters)")
selected_decades = st.sidebar.multiselect(
    "เลือกทศวรรษ (Decade Era):",
    options=df["decade_era"].unique(),
    default=df["decade_era"].unique()
)
selected_bodies = st.sidebar.multiselect(
    "เลือกรูปทรงรถยนต์ (Body Type):",
    options=df["body_type"].unique(),
    default=df["body_type"].unique()
)

filtered_df = df[(df["decade_era"].isin(selected_decades)) & (df["body_type"].isin(selected_bodies))]

# KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("จำนวนรุ่นรถยนต์ที่ศึกษา", f"{len(filtered_df):,} รุ่น")
c2.metric("ยอดจำหน่ายรวมสะสม", f"{filtered_df['annual_sales_units'].sum()/1e6:.2f} ล้านคัน")
c3.metric("กำลังแรงม้าเฉลี่ยรวม", f"{filtered_df['horsepower_hp'].mean():.0f} HP")
c4.metric("การปล่อย CO2 เฉลี่ย", f"{filtered_df['emission_co2_g_km'].mean():.1f} กรัม/กม.")

st.divider()

# Row 1 Charts
col1, col2 = st.columns(2)
with col1:
    st.subheader("แนวโน้มกำลังแรงม้าและการลดลงของก๊าซ CO2 รายทศวรรษ")
    dec_grp = filtered_df.groupby("decade_era", as_index=False).agg({
        "horsepower_hp": "mean",
        "emission_co2_g_km": "mean"
    })
    fig1 = go.Figure()
    fig1.add_trace(go.Bar(x=dec_grp["decade_era"], y=dec_grp["horsepower_hp"],
                          name="Avg Horsepower (HP)", marker_color="#059669"))
    fig1.add_trace(go.Scatter(x=dec_grp["decade_era"], y=dec_grp["emission_co2_g_km"],
                              name="Avg CO2 (g/km)", yaxis="y2", mode="lines+markers",
                              line=dict(color="#D97706", width=3), marker=dict(size=9)))
    fig1.update_layout(
        yaxis=dict(title="Avg Horsepower (HP)"),
        yaxis2=dict(title="Avg CO2 Emission (g/km)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.12)
    )
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.subheader("สัดส่วนขุมพลังเครื่องยนต์ (Powertrain Share)")
    pt_counts = filtered_df["powertrain"].value_counts().reset_index()
    pt_counts.columns = ["powertrain", "count"]
    fig2 = px.pie(pt_counts, names="powertrain", values="count", hole=0.5,
                  color_discrete_sequence=["#059669", "#D97706", "#0284C7", "#64748B"])
    st.plotly_chart(fig2, use_container_width=True)

# Row 2 Charts
col3, col4 = st.columns(2)
with col3:
    st.subheader("ยอดจำหน่ายสะสมแยกตามรูปทรงรถยนต์ (Body Type Sales)")
    body_grp = filtered_df.groupby("body_type", as_index=False)["annual_sales_units"].sum().sort_values("annual_sales_units")
    fig3 = px.bar(body_grp, x="annual_sales_units", y="body_type", orientation="h",
                  color="body_type", color_discrete_sequence=["#6EE7B7", "#34D399", "#059669", "#D97706"])
    fig3.update_layout(showlegend=False, xaxis_title="Total Sales (Units)", yaxis_title="")
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.subheader("แบบจำลองจำแนกขุมพลังรถยนต์ (Random Forest)")
    X = df[["horsepower_hp", "emission_co2_g_km", "avg_range_km", "annual_sales_units"]]
    y = df["powertrain"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test)) * 100
    st.success(f"ความแม่นยำของแบบจำลอง (Test Accuracy): **{acc:.2f}%**")
    imp_df = pd.DataFrame({
        "Feature": ["Horsepower (HP)", "CO2 Emission (g/km)", "Avg Range (km)", "Annual Sales"],
        "Importance (%)": clf.feature_importances_ * 100
    }).sort_values("Importance (%)")
    fig4 = px.bar(imp_df, x="Importance (%)", y="Feature", orientation="h", color_discrete_sequence=["#D97706"])
    st.plotly_chart(fig4, use_container_width=True)
