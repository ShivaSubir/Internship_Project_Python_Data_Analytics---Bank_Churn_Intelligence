import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Bank Churn Risk Intelligence", layout="wide")


def engineer_features(data):
    df_feat = data.copy()
    df_feat["BalanceSalaryRatio"] = df_feat["Balance"] / (df_feat["EstimatedSalary"] + 1e-5)
    df_feat["ProductDensity"] = df_feat["NumOfProducts"] / (df_feat["Tenure"] + 1)
    df_feat["EngagementProduct"] = df_feat["IsActiveMember"] * df_feat["NumOfProducts"]
    df_feat["TenureToAgeRatio"] = df_feat["Tenure"] / df_feat["Age"]
    df_feat["AgeTenureInteraction"] = df_feat["Age"] * df_feat["Tenure"]
    return df_feat


@st.cache_resource
def load_artifacts():
    df = pd.read_csv("Data/Churn_Data.csv")
    df_eng = engineer_features(df)
    drop_cols = [c for c in ["Year", "CustomerId", "Surname", "Exited"] if c in df_eng.columns]
    X = df_eng.drop(columns=drop_cols)
    y = df_eng["Exited"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cat_cols = ["Geography", "Gender"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                GradientBoostingClassifier(
                    n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    test_df = X_test.copy()
    test_df["Exited"] = y_test
    test_df["Churn_Prob"] = model.predict_proba(X_test)[:, 1]
    return model, test_df


model, test_df = load_artifacts()


st.title("Predictive Bank Customer Churn & Risk Scoring System")
st.markdown("Proactive retention intelligence powered by behavioral and relationship strength analytics")

st.sidebar.header("Risk Threshold Settings")
threshold = st.sidebar.slider("Binary Churn Flag Threshold", 0.10, 0.90, 0.50, 0.05)

tab1, tab2, tab3, tab4 = st.tabs((
    "Customer Risk Calculator",
    "What-If Scenario Simulator",
    "Portfolio Probability Distribution",
    "Explainability & Feature Drivers",
))
with tab1:
    st.subheader("Single Customer Churn Risk Assessment")
    col1, col2, col3 = st.columns(3)

    with col1:
        geography = st.selectbox("Geography", ("France", "Germany", "Spain"))
        gender = st.selectbox("Gender", ("Female", "Male"))
        age = st.number_input("Age", 18, 100, 42)
        tenure = st.slider("Tenure (Years with Bank)", 0, 10, 3)

    with col2:
        credit_score = st.number_input("Credit Score", 300, 850, 650)
        balance = st.number_input("Account Balance ($)", 0.0, 300000.0, 115000.0, step = 1000.0)
        salary = st.number_input("Estimated Annual Salary ($)", 0.0, 250000.0, 95000.0, step = 1000.0)

    with col3:
        num_products = st.selectbox("Number of Bank Products", (1, 2, 3, 4), index = 0)
        has_cr_card = st.selectbox("Has Credit Card?", (0, 1), index = 1, format_func = lambda x: "Yes" if x == 1 else "No")
        is_active = st.selectbox("Is Active Member?", (0, 1), index = 1, format_func = lambda x: "Yes" if x == 1 else "No")
    input_df = pd.DataFrame({
        "CreditScore": (credit_score,),
        "Geography": (geography,),
        "Gender": (gender,),
        "Age": (age,),
        "Tenure": (tenure,),
        "Balance": (balance,),
        "NumOfProducts": (num_products,),
        "HasCrCard": (has_cr_card,),
        "IsActiveMember": (is_active,),
        "EstimatedSalary": (salary,),
    })

    processed_input = engineer_features(input_df)
    prob = float(model.predict_proba(processed_input)[:, 1].item())
    flag = "High Churn Risk (Flagged)" if prob >= threshold else "Retained / Low Risk"

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Churn Probability Score", f"{prob:.1%}")
    m2.metric("Risk Classification", flag)
    m3.metric("Balance to Salary Ratio", f"{float(processed_input['BalanceSalaryRatio'].item()):.2f}")

with tab3:
    st.subheader("Portfolio Churn Risk Distribution (Validation Set)")
    fig, ax = plt.subplots(figsize = (10, 4))
    ax.hist(test_df[test_df["Exited"] == 0]["Churn_Prob"], bins = 30, alpha = 0.6, label = "Retained (0)", color = "#2b8cbe")
    ax.hist(test_df[test_df["Exited"] == 1]["Churn_Prob"], bins = 30, alpha = 0.6, label = "Churned (1)", color = "#e34a33")
    ax.axvline(threshold, color = "black", linestyle = "--", label = f"Threshold ({threshold:.2f})")
    ax.set_xlabel("Predicted Churn Probability")
    ax.set_ylabel("Customer Count")
    ax.legend()
    st.pyplot(fig)
with tab4:
    st.subheader("Global Churn Drivers (Model Feature Importance)")
    prep = model.named_steps["preprocessor"]
    clf = model.named_steps["classifier"]
    cat_features = prep.named_transformers_["cat"].get_feature_names_out(["Geography", "Gender"])
    num_features = [c for c in processed_input.columns if c not in ("Geography", "Gender")]
    all_features = list(num_features) + list(cat_features)

    imp_df = pd.DataFrame({"Feature": all_features, "Importance": clf.feature_importances_}).sort_values("Importance", ascending = True)
    fig2, ax2 = plt.subplots(figsize = (10, 5))
    ax2.barh(imp_df["Feature"], imp_df["Importance"], color = "#3182bd")
    ax2.set_title("Top Drivers of Customer Churn")
    st.pyplot(fig2)
