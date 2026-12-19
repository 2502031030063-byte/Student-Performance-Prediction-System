import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean cards and typography
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 18px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data(path: str = "student_performance_dataset.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def assign_grade(score: float) -> str:
    if score >= 85:
        return "A"
    elif score >= 70:
        return "B"
    elif score >= 55:
        return "C"
    elif score >= 40:
        return "D"
    return "F"


@st.cache_resource
def train_models(df: pd.DataFrame):
    feature_cols = [
        "Study_Hours_Per_Week",
        "Attendance_Percentage",
        "Previous_Score",
        "Sleep_Hours_Per_Night",
        "Tutoring_Sessions_Per_Month",
        "Extracurricular_Activities",
        "Internet_Access",
        "Parental_Education",
    ]
    X = df[feature_cols]
    y = df["Final_Score"]

    numeric_features = [
        "Study_Hours_Per_Week",
        "Attendance_Percentage",
        "Previous_Score",
        "Sleep_Hours_Per_Night",
        "Tutoring_Sessions_Per_Month",
    ]
    categorical_features = [
        "Extracurricular_Activities",
        "Internet_Access",
        "Parental_Education",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, random_state=42),
    }

    trained_pipelines = {}
    metrics_rows = []
    predictions = {}

    for name, estimator in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

        trained_pipelines[name] = pipe
        predictions[name] = y_pred
        metrics_rows.append(
            {
                "Model": name,
                "R² Score": round(r2, 4),
                "MAE": round(mae, 2),
                "RMSE": round(rmse, 2),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values("R² Score", ascending=False)

    # Extract feature importances from Random Forest
    rf_pipe = trained_pipelines["Random Forest"]
    ohe_names = list(
        rf_pipe.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .get_feature_names_out(categorical_features)
    )
    all_feature_names = numeric_features + ohe_names
    importances = rf_pipe.named_steps["model"].feature_importances_
    importance_df = pd.DataFrame(
        {"Feature": all_feature_names, "Importance": importances}
    ).sort_values("Importance", ascending=False)

    return trained_pipelines, metrics_df, importance_df, X_test, y_test, predictions


def main():
    st.title("🎓 Student Performance Prediction System")
    st.caption(
        "Machine Learning application built with Python, Scikit-learn, Pandas, Plotly, and Streamlit."
    )

    df = load_data()
    trained_pipelines, metrics_df, importance_df, X_test, y_test, predictions = train_models(df)

    # Sidebar: Student Input Controls
    st.sidebar.header("📝 Student Profile Input")
    selected_model_name = st.sidebar.selectbox(
        "Select Prediction Model",
        options=list(trained_pipelines.keys()),
        index=1,
    )

    study_hours = st.sidebar.slider("Study Hours per Week", 1, 40, 18)
    attendance = st.sidebar.slider("Attendance Percentage (%)", 50, 100, 86)
    previous_score = st.sidebar.slider("Previous Exam Score", 35, 98, 76)
    sleep_hours = st.sidebar.slider("Sleep Hours per Night", 4.5, 9.5, 7.0, step=0.5)
    tutoring = st.sidebar.slider("Tutoring Sessions / Month", 0, 8, 2)
    extracurricular = st.sidebar.selectbox("Extracurricular Activities", ["Yes", "No"])
    internet_access = st.sidebar.selectbox("Home Internet Access", ["Yes", "No"])
    parental_edu = st.sidebar.selectbox(
        "Parental Education Level",
        ["High School", "Bachelor's", "Master's", "PhD"],
        index=1,
    )

    input_df = pd.DataFrame(
        [
            {
                "Study_Hours_Per_Week": study_hours,
                "Attendance_Percentage": attendance,
                "Previous_Score": previous_score,
                "Sleep_Hours_Per_Night": sleep_hours,
                "Tutoring_Sessions_Per_Month": tutoring,
                "Extracurricular_Activities": extracurricular,
                "Internet_Access": internet_access,
                "Parental_Education": parental_edu,
            }
        ]
    )

    # Top-level KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Students in Dataset", f"{len(df):,}")
    k2.metric("Average Final Score", f"{df['Final_Score'].mean():.1f} / 100")
    pass_rate = (df["Pass_Fail"] == "Pass").mean() * 100
    k3.metric("Overall Pass Rate", f"{pass_rate:.1f}%")
    best_model = metrics_df.iloc[0]
    k4.metric("Best Model R² Score", f"{best_model['R² Score']:.4f}", delta=best_model["Model"])

    tab_options = ["🎯 Predict Performance", "📊 Dataset & EDA", "🤖 Model Evaluation"]
    tab_keys = {"predict": 0, "eda": 1, "model": 2}
    default_tab = tab_keys.get(st.query_params.get("tab", "predict"), 0)
    active_tab = st.radio(
        "Navigation",
        options=tab_options,
        index=default_tab,
        horizontal=True,
        label_visibility="collapsed",
    )

    # ---------------- TAB 1: PREDICTION ----------------
    if active_tab == tab_options[0]:
        model_pipe = trained_pipelines[selected_model_name]
        predicted_score = float(np.clip(model_pipe.predict(input_df)[0], 0, 100))
        predicted_grade = assign_grade(predicted_score)
        status = "Pass" if predicted_score >= 50 else "Fail"

        st.subheader(f"Prediction Result ({selected_model_name})")
        col_left, col_right = st.columns([1.1, 1.2])

        with col_left:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=round(predicted_score, 1),
                    delta={"reference": previous_score, "increasing": {"color": "#16a34a"}},
                    title={"text": "Predicted Final Score (out of 100)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#2563eb"},
                        "steps": [
                            {"range": [0, 50], "color": "#fee2e2"},
                            {"range": [50, 75], "color": "#fef3c7"},
                            {"range": [75, 100], "color": "#dcfce7"},
                        ],
                        "threshold": {
                            "line": {"color": "#dc2626", "width": 3},
                            "thickness": 0.75,
                            "value": 50,
                        },
                    },
                )
            )
            fig_gauge.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_right:
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Score", f"{predicted_score:.1f}%")
            m2.metric("Expected Grade", predicted_grade)
            m3.metric("Result Status", status)

            st.markdown("#### Personalized Recommendations")
            tips = []
            if study_hours < 15:
                tips.append("Increase weekly study hours to at least 15–20 hours for stronger mastery.")
            if attendance < 80:
                tips.append("Improve class attendance above 85% to avoid missing core concepts.")
            if sleep_hours < 6.5:
                tips.append("Aim for 7–8 hours of sleep per night to improve memory retention.")
            if tutoring == 0 and predicted_score < 70:
                tips.append("Consider adding 2–3 monthly tutoring sessions to target weak topics.")
            if not tips:
                tips.append("Great academic habits! Maintain your current study schedule and attendance.")

            for tip in tips:
                st.info(tip)

            st.markdown("#### Input Summary")
            st.dataframe(input_df, use_container_width=True, hide_index=True)

    # ---------------- TAB 2: DATASET & EDA ----------------
    elif active_tab == tab_options[1]:
        st.subheader("Exploratory Data Analysis")
        c1, c2 = st.columns(2)

        with c1:
            fig_hist = px.histogram(
                df,
                x="Final_Score",
                nbins=25,
                color="Pass_Fail",
                title="Distribution of Final Exam Scores",
                color_discrete_map={"Pass": "#2563eb", "Fail": "#ef4444"},
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with c2:
            fig_scatter = px.scatter(
                df,
                x="Study_Hours_Per_Week",
                y="Final_Score",
                color="Performance_Grade",
                title="Study Hours vs Final Score by Grade",
                opacity=0.75,
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            fig_box = px.box(
                df,
                x="Parental_Education",
                y="Final_Score",
                color="Extracurricular_Activities",
                title="Final Score by Parental Education & Extracurriculars",
            )
            st.plotly_chart(fig_box, use_container_width=True)

        with c4:
            num_cols = [
                "Study_Hours_Per_Week",
                "Attendance_Percentage",
                "Previous_Score",
                "Sleep_Hours_Per_Night",
                "Tutoring_Sessions_Per_Month",
                "Final_Score",
            ]
            fig_corr, ax = plt.subplots(figsize=(6.5, 4.5))
            sns.heatmap(
                df[num_cols].corr(),
                annot=True,
                fmt=".2f",
                cmap="Blues",
                ax=ax,
            )
            ax.set_title("Feature Correlation Heatmap")
            st.pyplot(fig_corr)

        with st.expander("Preview Raw Dataset (First 20 Rows)"):
            st.dataframe(df.head(20), use_container_width=True, hide_index=True)

    # ---------------- TAB 3: MODEL EVALUATION ----------------
    elif active_tab == tab_options[2]:
        st.subheader("Model Comparison & Feature Importance")
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        mc1, mc2 = st.columns(2)
        with mc1:
            fig_imp = px.bar(
                importance_df.head(10).sort_values("Importance", ascending=True),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 10 Feature Importances (Random Forest)",
                color="Importance",
                color_continuous_scale="Blues",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        with mc2:
            eval_df = pd.DataFrame(
                {
                    "Actual Score": y_test.values,
                    "Predicted Score": predictions[selected_model_name],
                }
            )
            fig_avp = px.scatter(
                eval_df,
                x="Actual Score",
                y="Predicted Score",
                title=f"Actual vs Predicted Scores ({selected_model_name})",
                opacity=0.7,
            )
            fig_avp.add_shape(
                type="line",
                x0=0,
                y0=0,
                x1=100,
                y1=100,
                line=dict(color="red", dash="dash"),
            )
            st.plotly_chart(fig_avp, use_container_width=True)


if __name__ == "__main__":
    main()
