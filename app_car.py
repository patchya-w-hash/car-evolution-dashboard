from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import streamlit as st

st.set_page_config(
    page_title="Car Evolution Dashboard: From ICE to Electric Vehicles",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

DECADE_ORDER = [
    "1. 1990s (ICE Era)",
    "2. 2000s (Modern ICE)",
    "3. 2010s (Hybrid Shift)",
    "4. 2020s (EV Era)",
]

POWERTRAIN_COLORS = {
    "Gasoline": "#64748B",
    "Diesel": "#D97706",
    "Hybrid (HEV)": "#0284C7",
    "Battery EV (BEV)": "#059669",
}

BODY_COLORS = {
    "SUV": "#059669",
    "Sedan": "#0284C7",
    "Pickup": "#D97706",
    "Hatchback": "#10B981",
}

DATA_PATH = Path(__file__).resolve().parent / "automotive_evolution_clean.csv"


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    """Load the cleaned automotive evolution dataset and enforce decade ordering."""
    df = pd.read_csv(path)
    df["decade_era"] = pd.Categorical(
        df["decade_era"], categories=DECADE_ORDER, ordered=True
    )
    return df


@st.cache_data
def train_powertrain_classifier(df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Train a RandomForestClassifier to classify powertrain and return test accuracy and feature importances."""
    feature_cols = [
        "horsepower_hp",
        "emission_co2_g_km",
        "avg_range_km",
        "annual_sales_units",
    ]
    feature_labels = {
        "horsepower_hp": "Horsepower (HP)",
        "emission_co2_g_km": "CO2 Emission (g/km)",
        "avg_range_km": "Avg Range (km)",
        "annual_sales_units": "Annual Sales (Units)",
    }

    X = df[feature_cols]
    y = df["powertrain"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    accuracy = float(accuracy_score(y_test, clf.predict(X_test)))

    importance_df = pd.DataFrame(
        {
            "Feature": [feature_labels[col] for col in feature_cols],
            "Importance (%)": clf.feature_importances_ * 100.0,
        }
    ).sort_values("Importance (%)", ascending=True)

    return accuracy, importance_df


def build_decade_combo_chart(df: pd.DataFrame) -> go.Figure:
    """Build dual-axis bar and line chart showing average horsepower and CO2 emissions by decade."""
    dec_grp = (
        df.groupby("decade_era", observed=True)
        .agg(
            avg_hp=("horsepower_hp", "mean"),
            avg_co2=("emission_co2_g_km", "mean"),
            model_count=("car_id", "count"),
        )
        .reset_index()
    )

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=dec_grp["decade_era"].astype(str),
            y=dec_grp["avg_hp"],
            name="Avg Horsepower (HP)",
            marker_color="#059669",
            opacity=0.88,
            customdata=dec_grp["model_count"],
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Avg Horsepower: %{y:.1f} HP<br>"
                "Models: %{customdata}<extra></extra>"
            ),
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=dec_grp["decade_era"].astype(str),
            y=dec_grp["avg_co2"],
            name="Avg CO2 Emission (g/km)",
            mode="lines+markers",
            line=dict(color="#D97706", width=3),
            marker=dict(size=9),
            hovertemplate="<b>%{x}</b><br>Avg CO2: %{y:.1f} g/km<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title="แนวโน้มกำลังแรงม้าและการลดลงของก๊าซ CO2 รายทศวรรษ",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(t=80, b=40, l=20, r=20),
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="Decade Era")
    fig.update_yaxes(title_text="Avg Horsepower (HP)", secondary_y=False)
    fig.update_yaxes(title_text="Avg CO2 Emission (g/km)", secondary_y=True)
    return fig


def build_powertrain_donut_chart(df: pd.DataFrame) -> go.Figure:
    """Build donut chart showing model share by powertrain."""
    pt_counts = (
        df.groupby("powertrain", as_index=False)
        .agg(
            count=("car_id", "count"),
            total_sales=("annual_sales_units", "sum"),
        )
    )

    fig = px.pie(
        pt_counts,
        names="powertrain",
        values="count",
        hole=0.52,
        color="powertrain",
        color_discrete_map=POWERTRAIN_COLORS,
        title="สัดส่วนขุมพลังเครื่องยนต์ (Powertrain Share)",
        custom_data=["total_sales"],
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Models: %{value} (%{percent})<br>"
            "Total Sales: %{customdata[0]:,.0f} units<extra></extra>"
        ),
    )
    fig.update_layout(
        margin=dict(t=60, b=20, l=20, r=20),
        annotations=[
            dict(
                text=f"{len(df):,}<br>รุ่น",
                x=0.5,
                y=0.5,
                font_size=16,
                showarrow=False,
            )
        ],
    )
    return fig


def build_body_sales_chart(df: pd.DataFrame) -> go.Figure:
    """Build horizontal bar chart of total annual sales by body_type."""
    body_grp = (
        df.groupby("body_type", as_index=False)
        .agg(
            total_sales=("annual_sales_units", "sum"),
            avg_sales=("annual_sales_units", "mean"),
            models=("car_id", "count"),
        )
        .sort_values("total_sales", ascending=True)
    )

    fig = px.bar(
        body_grp,
        x="total_sales",
        y="body_type",
        orientation="h",
        text="total_sales",
        color="body_type",
        color_discrete_map=BODY_COLORS,
        title="ยอดจำหน่ายสะสมแยกตามรูปทรงรถยนต์ (Body Type Sales)",
        custom_data=["avg_sales", "models"],
    )
    fig.update_traces(
        texttemplate="%{x:,.0f}",
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Total Sales: %{x:,.0f} units<br>"
            "Avg Sales/Model: %{customdata[0]:,.0f} units<br>"
            "Models: %{customdata[1]}<extra></extra>"
        ),
    )
    fig.update_layout(
        showlegend=False,
        xaxis_title="Total Annual Sales (Units)",
        yaxis_title="Body Type",
        xaxis=dict(range=[0, max(body_grp["total_sales"].max() * 1.22, 1)]),
        margin=dict(t=60, b=40, l=20, r=60),
    )
    return fig


def build_feature_importance_chart(
    accuracy: float, importance_df: pd.DataFrame
) -> go.Figure:
    """Build horizontal bar chart for Random Forest feature importance with accuracy."""
    fig = px.bar(
        importance_df,
        x="Importance (%)",
        y="Feature",
        orientation="h",
        text="Importance (%)",
        color="Importance (%)",
        color_continuous_scale="Oranges",
        title=f"Feature Importance (Random Forest Accuracy: {accuracy:.2%})",
    )
    fig.update_traces(
        texttemplate="%{x:.1f}%",
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.2f}%<extra></extra>",
    )
    fig.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Relative Importance (%)",
        yaxis_title="Feature",
        xaxis=dict(range=[0, max(importance_df["Importance (%)"].max() * 1.22, 10)]),
        margin=dict(t=60, b=40, l=20, r=40),
    )
    return fig


def main() -> None:
    df = load_data(DATA_PATH)
    rf_accuracy, importance_df = train_powertrain_classifier(df)

    # Header
    st.title("Car Evolution Dashboard: From ICE to Electric Vehicles")
    st.caption(
        "Mini Project 2 : Data Visualization and Analytics | จัดทำโดย นายปรัชญา วงษ์ภา (056860405042-3)"
    )

    # Sidebar Filters
    st.sidebar.header("ตัวกรองข้อมูล (Filters)")
    selected_decades = st.sidebar.multiselect(
        "เลือกทศวรรษ (Decade Era)",
        options=DECADE_ORDER,
        default=DECADE_ORDER,
        key="decade_filter",
    )
    all_bodies = sorted(df["body_type"].unique().tolist())
    selected_bodies = st.sidebar.multiselect(
        "เลือกรูปทรงรถยนต์ (Body Type)",
        options=all_bodies,
        default=all_bodies,
        key="body_filter",
    )

    st.sidebar.divider()
    st.sidebar.metric(
        "Random Forest Accuracy",
        f"{rf_accuracy:.2%}",
        border=True,
    )
    st.sidebar.caption(
        "ประเมินด้วย RandomForestClassifier (n_estimators=100, 80/20 stratified split จากข้อมูลทั้งหมด 600 รุ่น)"
    )

    filtered_df = df[
        df["decade_era"].isin(selected_decades)
        & df["body_type"].isin(selected_bodies)
    ].copy()

    if filtered_df.empty:
        st.warning(
            "ไม่พบข้อมูลตามเงื่อนไขที่เลือก กรุณาเลือกอย่างน้อย 1 ทศวรรษ และ 1 รูปทรงรถยนต์"
        )
        st.stop()

    # 4 KPI Cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    total_models = len(filtered_df)
    total_sales = int(filtered_df["annual_sales_units"].sum())
    avg_hp = float(filtered_df["horsepower_hp"].mean())
    avg_co2 = float(filtered_df["emission_co2_g_km"].mean())
    hp_diff = avg_hp - float(df["horsepower_hp"].mean())
    co2_diff = avg_co2 - float(df["emission_co2_g_km"].mean())

    with kpi1:
        st.metric(
            label="จำนวนรุ่นรถยนต์ที่ศึกษา",
            value=f"{total_models:,} รุ่น",
            delta=f"{total_models / len(df):.1%} ของชุดข้อมูล",
            delta_color="off",
            border=True,
        )
    with kpi2:
        st.metric(
            label="ยอดจำหน่ายรวมสะสม",
            value=f"{total_sales / 1e6:.2f} ล้านคัน",
            delta=f"เฉลี่ย {filtered_df['annual_sales_units'].mean():,.0f} คัน/รุ่น",
            delta_color="off",
            border=True,
        )
    with kpi3:
        st.metric(
            label="กำลังแรงม้าเฉลี่ยรวม",
            value=f"{avg_hp:.1f} HP",
            delta=f"{hp_diff:+.1f} HP เทียบค่าเฉลี่ยรวม",
            border=True,
        )
    with kpi4:
        st.metric(
            label="การปล่อย CO2 เฉลี่ย",
            value=f"{avg_co2:.1f} กรัม/กม.",
            delta=f"{co2_diff:+.1f} กรัม/กม. เทียบค่าเฉลี่ยรวม",
            delta_color="inverse",
            border=True,
        )

    st.divider()

    # 4 Charts (2 x 2 grid)
    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        with st.container(border=True):
            st.plotly_chart(
                build_decade_combo_chart(filtered_df),
                width="stretch",
                alt="Average horsepower increases while average CO2 emissions fall across decades from 1990s to 2020s",
            )

    with row1_col2:
        with st.container(border=True):
            st.plotly_chart(
                build_powertrain_donut_chart(filtered_df),
                width="stretch",
                alt="Share of studied car models distributed across Gasoline, Diesel, Hybrid (HEV), and Battery EV (BEV) powertrains",
            )

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        with st.container(border=True):
            st.plotly_chart(
                build_body_sales_chart(filtered_df),
                width="stretch",
                alt="Total annual vehicle sales compared across SUV, Sedan, Pickup, and Hatchback body types",
            )

    with row2_col2:
        with st.container(border=True):
            st.plotly_chart(
                build_feature_importance_chart(rf_accuracy, importance_df),
                width="stretch",
                alt="Random Forest feature importance ranking CO2 emission and horsepower as primary predictors of powertrain",
            )
            st.caption(
                f"แบบจำลอง RandomForestClassifier จำแนกประเภทขุมพลัง (powertrain) "
                f"ได้ความแม่นยำ **{rf_accuracy:.2%}** บนชุดทดสอบ (120 รุ่น)"
            )

    # Dataset Explorer
    explorer = st.expander(
        "ดูตารางข้อมูลดิบ (Dataset Explorer)",
        expanded=False,
        key="data_explorer",
        on_change="rerun",
    )
    if explorer.open:
        explorer.dataframe(
            filtered_df,
            width="stretch",
            hide_index=True,
            alt="Filtered automotive evolution dataset table",
        )


if __name__ == "__main__":
    main()
