from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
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

POWERTRAIN_ORDER = [
    "Gasoline",
    "Diesel",
    "Hybrid (HEV)",
    "Battery EV (BEV)",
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

FEATURE_COLS = [
    "horsepower_hp",
    "emission_co2_g_km",
    "avg_range_km",
    "annual_sales_units",
]

FEATURE_LABELS = {
    "horsepower_hp": "Horsepower (HP)",
    "emission_co2_g_km": "CO2 Emission (g/km)",
    "avg_range_km": "Avg Range (km)",
    "annual_sales_units": "Annual Sales (Units)",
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


@st.cache_resource
def train_powertrain_model(df: pd.DataFrame) -> dict:
    """Train RandomForestClassifier on powertrain and compute full evaluation metrics."""
    X = df[FEATURE_COLS]
    y = df["powertrain"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=POWERTRAIN_ORDER,
        output_dict=True,
        zero_division=0,
    )

    eval_rows = []
    for key in [*POWERTRAIN_ORDER, "macro avg", "weighted avg"]:
        if key in report_dict:
            metrics = report_dict[key]
            eval_rows.append(
                {
                    "Class / Summary": key,
                    "Precision": float(metrics["precision"]),
                    "Recall": float(metrics["recall"]),
                    "F1-Score": float(metrics["f1-score"]),
                    "Support": int(metrics["support"]),
                }
            )
    eval_df = pd.DataFrame(eval_rows)

    cm = confusion_matrix(y_test, y_pred, labels=POWERTRAIN_ORDER)
    cm_df = pd.DataFrame(cm, index=POWERTRAIN_ORDER, columns=POWERTRAIN_ORDER)

    importance_df = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS[col] for col in FEATURE_COLS],
            "Importance (%)": clf.feature_importances_ * 100.0,
        }
    ).sort_values("Importance (%)", ascending=True)

    return {
        "model": clf,
        "accuracy": accuracy,
        "macro_precision": float(report_dict["macro avg"]["precision"]),
        "macro_recall": float(report_dict["macro avg"]["recall"]),
        "macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "eval_df": eval_df,
        "cm_df": cm_df,
        "importance_df": importance_df,
        "test_size": len(y_test),
    }


def render_project_overview(df: pd.DataFrame) -> None:
    """Render project objectives, target stakeholders, and dataset overview cards."""
    col_obj, col_users, col_data = st.columns(3)

    with col_obj.container(border=True, height="stretch"):
        st.markdown("#### :material/flag: วัตถุประสงค์ (Project Objectives)")
        st.markdown(
            "- วิเคราะห์วิวัฒนาการอุตสาหกรรมยานยนต์ข้าม 4 ทศวรรษ (1990s–2020s) "
            "จากเครื่องยนต์สันดาป (ICE) สู่รถยนต์ไฟฟ้า (BEV)\n"
            "- เปรียบเทียบแนวโน้ม **กำลังแรงม้า (HP)**, **การปล่อยก๊าซ CO2**, "
            "**ระยะทางวิ่งเฉลี่ย** และ **ยอดจำหน่าย** ตามรูปทรงรถยนต์\n"
            "- พัฒนาและประเมินผลแบบจำลอง **Random Forest** เพื่อจำแนกประเภทขุมพลังรถยนต์"
        )

    with col_users.container(border=True, height="stretch"):
        st.markdown("#### :material/groups: กลุ่มผู้ใช้งานเป้าหมาย (Target Users)")
        st.markdown(
            "- **ผู้ผลิตรถยนต์**: วางแผนสายการผลิตและพัฒนาสมรรถนะขุมพลังสะอาด\n"
            "- **ผู้กำหนดนโยบายสิ่งแวดล้อม**: ติดตามการลด CO2 และออกแบบมาตรการส่งเสริม EV\n"
            "- **ผู้บริโภค**: เปรียบเทียบแรงม้า ระยะทางวิ่ง และความยั่งยืนก่อนตัดสินใจซื้อ\n"
            "- **ผู้ประกอบการโครงสร้างพื้นฐาน EV**: วางแผนขยายสถานีชาร์จตามการเติบโตของ BEV"
        )

    with col_data.container(border=True, height="stretch"):
        st.markdown("#### :material/database: แหล่งที่มาของชุดข้อมูล (Dataset Overview)")
        era_count = df["decade_era"].nunique()
        body_list = ", ".join(sorted(df["body_type"].unique().tolist()))
        st.markdown(
            f"- **ไฟล์ข้อมูล**: `automotive_evolution_clean.csv` (**{len(df):,} รุ่น**, {df.shape[1]} คอลัมน์)\n"
            f"- **ช่วงเวลา**: ครอบคลุม **{era_count} ทศวรรษ** (1990s Gasoline, 2000s Diesel, "
            "2010s Hybrid HEV, 2020s Battery EV)\n"
            f"- **รูปทรงรถยนต์**: {body_list} (ข้อมูลครบถ้วน 0 ค่าว่าง)"
        )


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


def build_confusion_matrix_chart(cm_df: pd.DataFrame) -> go.Figure:
    """Build a Plotly heatmap for the Random Forest confusion matrix."""
    fig = px.imshow(
        cm_df,
        text_auto=True,
        color_continuous_scale="Teal",
        labels=dict(x="Predicted Powertrain", y="Actual Powertrain", color="Count"),
        title="Confusion Matrix (Test Set: 120 Models)",
        aspect="auto",
    )
    fig.update_traces(
        hovertemplate=(
            "Actual: %{y}<br>"
            "Predicted: %{x}<br>"
            "Count: %{z}<extra></extra>"
        )
    )
    fig.update_layout(
        margin=dict(t=60, b=40, l=20, r=20),
        coloraxis_showscale=False,
    )
    fig.update_xaxes(side="bottom")
    return fig


def render_storytelling_section(df: pd.DataFrame) -> None:
    """Render data storytelling section with computed key findings and stakeholder recommendations."""
    era_stats = (
        df.groupby("decade_era", observed=True)
        .agg(
            avg_hp=("horsepower_hp", "mean"),
            avg_co2=("emission_co2_g_km", "mean"),
            avg_range=("avg_range_km", "mean"),
            avg_sales=("annual_sales_units", "mean"),
        )
    )
    top_body = (
        df.groupby("body_type")["annual_sales_units"]
        .sum()
        .sort_values(ascending=False)
    )
    hp_90s = float(era_stats.loc["1. 1990s (ICE Era)", "avg_hp"])
    hp_20s = float(era_stats.loc["4. 2020s (EV Era)", "avg_hp"])
    co2_90s = float(era_stats.loc["1. 1990s (ICE Era)", "avg_co2"])
    co2_10s = float(era_stats.loc["3. 2010s (Hybrid Shift)", "avg_co2"])
    co2_20s = float(era_stats.loc["4. 2020s (EV Era)", "avg_co2"])
    range_10s = float(era_stats.loc["3. 2010s (Hybrid Shift)", "avg_range"])
    range_20s = float(era_stats.loc["4. 2020s (EV Era)", "avg_range"])
    sales_20s = float(era_stats.loc["4. 2020s (EV Era)", "avg_sales"])
    hp_ratio = hp_20s / hp_90s if hp_90s > 0 else 0.0

    st.subheader(":material/auto_stories: การเล่าเรื่องด้วยข้อมูลและข้อเสนอแนะเชิงกลยุทธ์ (Data Storytelling)")
    col_find, col_rec = st.columns(2)

    with col_find.container(border=True, height="stretch"):
        st.markdown("#### :material/lightbulb: ข้อค้นพบที่สำคัญ (Key Findings)")
        st.markdown(
            f"- **แรงม้าพุ่งขึ้นสวนทาง CO2 ที่ลดลงสู่ศูนย์**: กำลังแรงม้าเฉลี่ยเพิ่มขึ้น **{hp_ratio:.2f} เท่า** "
            f"จาก **{hp_90s:.1f} HP** ในยุค 1990s (Gasoline) สู่ **{hp_20s:.1f} HP** ในยุค 2020s (Battery EV) "
            f"ขณะเดียวกันค่า CO2 เฉลี่ยลดลงต่อเนื่องจาก **{co2_90s:.1f} g/km** → **{co2_10s:.1f} g/km** "
            f"(Hybrid HEV) จนถึง **{co2_20s:.1f} g/km** ในยุค BEV\n"
            f"- **จุดเปลี่ยนผ่านสำคัญของขุมพลัง**: ยุค Hybrid (HEV) ทำระยะทางวิ่งเฉลี่ยสูงสุด (**{range_10s:.1f} km**) "
            f"ก่อนที่ยุค Battery EV จะก้าวขึ้นมาเป็นกลุ่มที่มียอดขายเฉลี่ยต่อรุ่นสูงที่สุดในประวัติศาสตร์ "
            f"(**{sales_20s:,.0f} คัน/รุ่น** ด้วยระยะทางวิ่งเฉลี่ย **{range_20s:.1f} km**)\n"
            f"- **ความนิยมตามรูปทรงรถยนต์**: **{top_body.index[0]}** ครองยอดจำหน่ายสะสมสูงสุด "
            f"(**{top_body.iloc[0] / 1e6:.2f} ล้านคัน**) ตามด้วย {top_body.index[1]}, {top_body.index[2]} และ {top_body.index[3]}"
        )

    with col_rec.container(border=True, height="stretch"):
        st.markdown("#### :material/trending_up: ข้อเสนอแนะเชิงกลยุทธ์ (Actionable Recommendations)")
        st.markdown(
            "- **ผู้ผลิตรถยนต์**: เร่งลงทุนแพลตฟอร์ม Battery EV ในกลุ่ม **SUV** และ **Sedan** ที่มียอดขายสูง "
            "พร้อมรักษาจุดเด่นด้านแรงม้าสูงและพัฒนาเทคโนโลยีแบตเตอรี่เพื่อเพิ่มระยะทางวิ่ง\n"
            "- **ผู้กำหนดนโยบายสิ่งแวดล้อม**: ใช้มาตรการภาษีคาร์บอนและเงินอุดหนุนเพื่อเร่งการเปลี่ยนผ่าน"
            "จากรถสันดาปยุคเก่า (1990s–2000s) ไปสู่ Hybrid และ BEV ที่ปล่อย CO2 เป็นศูนย์\n"
            "- **ผู้บริโภค**: เลือก **Battery EV** เพื่อสมรรถนะแรงม้าสูงสุดและค่าการปล่อย CO2 เป็นศูนย์ "
            "หรือเลือก **Hybrid (HEV)** หากต้องการระยะทางวิ่งต่อถังสูงสุดในพื้นที่ที่สถานีชาร์จยังไม่ครอบคลุม\n"
            "- **ผู้ประกอบการโครงสร้างพื้นฐาน EV**: ขยายสถานีชาร์จเร็ว (DC Fast Charger) บนเส้นทางระหว่างเมือง"
            "และเขตเมืองใหญ่เพื่อรองรับความต้องการรถ BEV ที่เติบโตสูงสุดในทศวรรษปัจจุบัน"
        )


def render_ml_evaluation_and_predictor(ml_bundle: dict) -> None:
    """Render Random Forest classification report, confusion matrix, and interactive predictor."""
    clf = ml_bundle["model"]

    st.subheader(":material/model_training: แบบจำลองจำแนกขุมพลังรถยนต์และการพยากรณ์ (Classification & Prediction)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{ml_bundle['accuracy']:.2%}", border=True)
    m2.metric("Macro Precision", f"{ml_bundle['macro_precision']:.2%}", border=True)
    m3.metric("Macro Recall", f"{ml_bundle['macro_recall']:.2%}", border=True)
    m4.metric("Macro F1-Score", f"{ml_bundle['macro_f1']:.2%}", border=True)

    col_cm, col_report = st.columns(2)
    with col_cm.container(border=True, height="stretch"):
        st.plotly_chart(
            build_confusion_matrix_chart(ml_bundle["cm_df"]),
            width="stretch",
            alt="Confusion matrix heatmap showing exact classification across Gasoline, Diesel, Hybrid (HEV), and Battery EV (BEV)",
        )

    with col_report.container(border=True, height="stretch"):
        st.markdown("#### ตารางประสิทธิภาพแบบจำลอง (Classification Report)")
        st.dataframe(
            ml_bundle["eval_df"],
            width="stretch",
            hide_index=True,
            column_config={
                "Class / Summary": st.column_config.TextColumn("Class / Summary"),
                "Precision": st.column_config.NumberColumn("Precision", format="percent"),
                "Recall": st.column_config.NumberColumn("Recall", format="percent"),
                "F1-Score": st.column_config.NumberColumn("F1-Score", format="percent"),
                "Support": st.column_config.NumberColumn("Support", format="%d"),
            },
            alt="Random Forest classification report with precision, recall, F1-score, and support per powertrain class",
        )
        st.caption(
            f"ประเมินจากชุดทดสอบ (Test Set) จำนวน {ml_bundle['test_size']} รุ่น "
            "(แบ่งแบบ Stratified 80/20 จากข้อมูลทั้งหมด 600 รุ่น)"
        )

    # Interactive Powertrain Predictor
    with st.container(border=True):
        st.markdown("#### :material/psychology: ทดลองทำนายประเภทขุมพลังรถยนต์ (Interactive Powertrain Predictor)")
        st.caption("ปรับค่าคุณลักษณะของรถยนต์ผ่าน Slider แล้วกดปุ่มทำนายเพื่อดูผลลัพธ์จากแบบจำลอง Random Forest")

        with st.form("prediction_form"):
            s_col1, s_col2 = st.columns(2)
            with s_col1:
                hp_val = st.slider(
                    "กำลังแรงม้า (horsepower_hp)",
                    min_value=50.0,
                    max_value=450.0,
                    value=210.0,
                    step=1.0,
                    key="pred_hp",
                )
                range_val = st.slider(
                    "ระยะทางวิ่งเฉลี่ย (avg_range_km)",
                    min_value=300.0,
                    max_value=850.0,
                    value=560.0,
                    step=5.0,
                    key="pred_range",
                )
            with s_col2:
                co2_val = st.slider(
                    "การปล่อยก๊าซ CO2 (emission_co2_g_km)",
                    min_value=0.0,
                    max_value=260.0,
                    value=105.0,
                    step=0.5,
                    key="pred_co2",
                )
                sales_val = st.slider(
                    "ยอดจำหน่ายต่อปี (annual_sales_units)",
                    min_value=10000,
                    max_value=110000,
                    value=55000,
                    step=500,
                    key="pred_sales",
                )

            submitted = st.form_submit_button(
                "ทำนายประเภทขุมพลังรถยนต์ (Predict Powertrain)",
                type="primary",
                icon=":material/bolt:",
                width="stretch",
            )

        if submitted or "last_prediction" not in st.session_state:
            input_df = pd.DataFrame(
                [
                    {
                        "horsepower_hp": hp_val,
                        "emission_co2_g_km": co2_val,
                        "avg_range_km": range_val,
                        "annual_sales_units": sales_val,
                    }
                ]
            )
            pred_class = str(clf.predict(input_df)[0])
            probs = clf.predict_proba(input_df)[0]
            prob_df = pd.DataFrame(
                {
                    "Powertrain": clf.classes_,
                    "Probability (%)": probs * 100.0,
                }
            ).sort_values("Probability (%)", ascending=True)
            st.session_state["last_prediction"] = {
                "pred_class": pred_class,
                "confidence": float(probs.max()),
                "prob_df": prob_df,
                "inputs": {
                    "hp": hp_val,
                    "co2": co2_val,
                    "range": range_val,
                    "sales": sales_val,
                },
            }

        pred_result = st.session_state["last_prediction"]
        res_col, prob_col = st.columns([1, 2])
        with res_col:
            st.success(
                f"ประเภทขุมพลังที่ทำนายได้: **{pred_result['pred_class']}**\n\n"
                f"ความมั่นใจของแบบจำลอง: **{pred_result['confidence']:.1%}**\n\n"
                f"ค่าที่ป้อน: {pred_result['inputs']['hp']:.0f} HP | "
                f"CO2 {pred_result['inputs']['co2']:.1f} g/km | "
                f"ระยะทาง {pred_result['inputs']['range']:.0f} km | "
                f"ยอดขาย {pred_result['inputs']['sales']:,} คัน",
                title="ผลการทำนาย (Predicted Powertrain)",
                icon=":material/check_circle:",
            )
        with prob_col:
            prob_fig = px.bar(
                pred_result["prob_df"],
                x="Probability (%)",
                y="Powertrain",
                orientation="h",
                text="Probability (%)",
                color="Powertrain",
                color_discrete_map=POWERTRAIN_COLORS,
                title="ความน่าจะเป็นรายประเภทขุมพลัง (Class Probabilities)",
            )
            prob_fig.update_traces(
                texttemplate="%{x:.1f}%",
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Probability: %{x:.1f}%<extra></extra>",
            )
            prob_fig.update_layout(
                showlegend=False,
                xaxis=dict(range=[0, 118]),
                xaxis_title="Probability (%)",
                yaxis_title="",
                height=250,
                margin=dict(t=45, b=20, l=10, r=40),
            )
            st.plotly_chart(
                prob_fig,
                width="stretch",
                alt="Horizontal bar chart showing predicted probability percentages across all four powertrain classes",
            )


def main() -> None:
    df = load_data(DATA_PATH)
    ml_bundle = train_powertrain_model(df)
    rf_accuracy = ml_bundle["accuracy"]
    importance_df = ml_bundle["importance_df"]

    # Header
    st.title("Car Evolution Dashboard: From ICE to Electric Vehicles")
    st.caption(
        "Mini Project 2 : Data Visualization and Analytics | จัดทำโดย นายปรัชญา วงษ์ภา (056860405042-3)"
    )

    # Project Overview (Objectives, Target Users, Dataset)
    render_project_overview(df)
    st.divider()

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

    st.divider()

    # Data Storytelling & Recommendations
    render_storytelling_section(df)

    st.divider()

    # ML Evaluation Metrics, Confusion Matrix, and Interactive Predictor
    render_ml_evaluation_and_predictor(ml_bundle)

    st.divider()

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
