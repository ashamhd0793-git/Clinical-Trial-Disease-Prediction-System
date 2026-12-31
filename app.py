import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------
st.set_page_config(
    page_title="Clinical Trial Disease Prediction",
    page_icon="🧬",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------
# LOAD TRAINED MODEL
# ---------------------------------
@st.cache_resource
def load_models():
    model = joblib.load(os.path.join(BASE_DIR, "random_forest_ros.pkl"))
    vectorizer = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"))
    return model, vectorizer

rf_ros, tfidf = load_models()

# ---------------------------------
# LOAD CLEANED DATASET
# ---------------------------------
@st.cache_data
def load_data():
    file_path = os.path.join(BASE_DIR, "clinical_trials_cleaned.csv")
    if os.path.exists(file_path):
        df = pd.read_csv(
            file_path,
            usecols=[
                "source_condition_query",
                "brief_summary",
                "overall_status",
                "study_type",
                "sex",
                "minimum_age",
                "maximum_age",
                "processed_summary",
            ]
        )
        df["word_count"] = df["brief_summary"].fillna("").astype(str).str.split().str.len()
        df["processed_summary"] = df["processed_summary"].fillna("").astype(str)
        df = df.drop(columns=["brief_summary"])
        return df
    return None

data = load_data()

# ---------------------------------
# TITLE
# ---------------------------------
st.title("🧬 Clinical Trial Disease Prediction System")
st.write(
    "An NLP and Machine Learning application "
    "to predict disease categories from clinical trial summaries."
)
st.divider()

# ---------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select a Page",
    ["Disease Prediction", "EDA"]
)

# ---------------------------------
# PAGE 1: DISEASE PREDICTION
# ---------------------------------
if page == "Disease Prediction":
    st.header("Clinical Trial Summary Prediction")
    st.write("Enter a clinical trial summary below to predict its disease category.")

    clinical_summary = st.text_area(
        "Enter Clinical Trial Summary",
        placeholder="Example: This study evaluates a new treatment for patients with breast cancer...",
        height=200
    )

    if st.button("Predict Disease", type="primary"):
        if clinical_summary.strip() == "":
            st.warning("Please enter a clinical trial summary.")
        else:
            input_tfidf = tfidf.transform([clinical_summary])
            prediction = rf_ros.predict(input_tfidf)[0]
            probabilities = rf_ros.predict_proba(input_tfidf)[0]

            probability_df = pd.DataFrame({
                "Disease": rf_ros.classes_,
                "Probability": probabilities * 100
            }).sort_values(by="Probability", ascending=False)

            st.success("Prediction Completed!")

            col1, col2 = st.columns(2)
            col1.metric("Predicted Disease Category", str(prediction).title())
            col2.metric("Confidence", f"{probability_df.iloc[0]['Probability']:.2f}%")

            fig = px.bar(
                probability_df,
                x="Probability",
                y="Disease",
                orientation="h",
                color="Probability",
                title="Disease Prediction Probabilities",
                text=probability_df["Probability"].round(2)
            )
            fig.update_layout(
                yaxis={"categoryorder": "total ascending"},
                xaxis_title="Probability (%)",
                yaxis_title="Disease Category"
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Prediction Breakdown")
            st.dataframe(
                probability_df.round(2),
                use_container_width=True,
                hide_index=True
            )

# ---------------------------------
# PAGE 2: EDA
# ---------------------------------
else:
    st.header("Exploratory Data Analysis (EDA)")

    if data is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Clinical Trials", f"{len(data):,}")
        c2.metric("Disease Categories", data["source_condition_query"].nunique())
        c3.metric("Trial Statuses", data["overall_status"].nunique())
        c4.metric("Avg Summary Words", f"{data['word_count'].mean():.1f}")

        # 1. Disease Category Distribution
        st.subheader("Disease Category Distribution")
        disease_counts = data["source_condition_query"].value_counts().reset_index()
        disease_counts.columns = ["Disease", "Count"]

        left, right = st.columns(2)
        with left:
            fig_bar = px.bar(
                disease_counts,
                x="Count",
                y="Disease",
                orientation="h",
                color="Disease",
                title="Clinical Trial Distribution by Disease"
            )
            fig_bar.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)

        with right:
            fig_pie = px.pie(
                disease_counts,
                names="Disease",
                values="Count",
                hole=0.4,
                title="Share of Disease Categories"
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        # 2. Age Distributions (from EDA.ipynb)
        st.subheader("Participant Age Distributions")
        sns.set_theme(style="whitegrid")
        age_left, age_right = st.columns(2)
        for col, target_ui in zip(["minimum_age", "maximum_age"], [age_left, age_right]):
            with target_ui:
                fig_age, ax_age = plt.subplots(figsize=(7, 4))
                sns.histplot(
                    data=data,
                    x=col,
                    bins=30,
                    kde=True,
                    ax=ax_age
                )
                ax_age.set_title(f"Distribution of {col}")
                ax_age.set_xlabel(col.replace("_", " ").title())
                fig_age.tight_layout()
                st.pyplot(fig_age)
                plt.close(fig_age)

        # 3. Brief Summary Word Count Distribution (from EDA.ipynb)
        st.subheader("Distribution of Brief Summary Word Count")
        fig_wc, ax_wc = plt.subplots(figsize=(10, 4.5))
        sns.histplot(
            data=data,
            x="word_count",
            bins=50,
            kde=True,
            ax=ax_wc
        )
        ax_wc.set_title("Distribution of Brief Summary Word Count")
        ax_wc.set_xlabel("Number of Words")
        ax_wc.set_ylabel("Frequency")
        fig_wc.tight_layout()
        st.pyplot(fig_wc)
        plt.close(fig_wc)
        st.info(
            "The distribution of Brief Summary word counts is positively skewed. "
            "Most clinical trial summaries contain primarily between 20 and 100 words, "
            "with a small tail extending to roughly 800 words."
        )

        # 4. Medical Condition vs Study Type (from EDA.ipynb)
        st.subheader("Medical Condition vs Study Type")
        study_condition = pd.crosstab(data["source_condition_query"], data["study_type"])
        fig_study, ax_study = plt.subplots(figsize=(11, 5))
        study_condition.plot(kind="bar", stacked=True, ax=ax_study)
        ax_study.set_title("Medical Condition vs Study Type")
        ax_study.set_xlabel("Medical Condition")
        ax_study.set_ylabel("Number of Clinical Trials")
        ax_study.tick_params(axis="x", rotation=45)
        ax_study.legend(title="Study Type")
        fig_study.tight_layout()
        st.pyplot(fig_study)
        plt.close(fig_study)

        with st.expander("View Medical Condition vs Study Type Table"):
            st.dataframe(study_condition, use_container_width=True)

        # 5. Top 20 Most Common Words (from EDA.ipynb)
        st.subheader("Top 20 Most Common Words")
        selected_disease = st.selectbox(
            "Filter Keywords by Disease",
            ["All Diseases"] + sorted(data["source_condition_query"].unique().tolist()),
            format_func=lambda x: x.title()
        )
        if selected_disease == "All Diseases":
            keyword_series = data["processed_summary"]
            kw_title = "Top 20 Most Common Words (All Diseases)"
        else:
            keyword_series = data.loc[
                data["source_condition_query"] == selected_disease, "processed_summary"
            ]
            kw_title = f"Top 20 Most Common Words ({selected_disease.title()})"

        cv = CountVectorizer(max_features=20)
        word_matrix = cv.fit_transform(keyword_series)
        top_words = pd.Series(
            word_matrix.sum(axis=0).A1,
            index=cv.get_feature_names_out()
        ).sort_values(ascending=False)

        fig_kw, ax_kw = plt.subplots(figsize=(9, 5.5))
        top_words.plot(kind="barh", color="teal", ax=ax_kw)
        ax_kw.invert_yaxis()
        ax_kw.set_title(kw_title)
        ax_kw.set_xlabel("Frequency")
        fig_kw.tight_layout()
        st.pyplot(fig_kw)
        plt.close(fig_kw)

        # 6. Clinical Trial Status Analysis & Heatmap
        st.subheader("Clinical Trial Status Analysis")
        status_counts = data["overall_status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Count"]

        fig_status = px.bar(
            status_counts,
            x="Status",
            y="Count",
            color="Status",
            title="Clinical Trial Status Distribution"
        )
        st.plotly_chart(fig_status, use_container_width=True)

        st.subheader("Disease vs Clinical Trial Status")
        cross_table = pd.crosstab(data["source_condition_query"], data["overall_status"])
        fig_heat = px.imshow(
            cross_table,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            title="Disease Category vs Trial Status"
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        st.subheader("Dataset Preview")
        st.dataframe(data.head(10), use_container_width=True, hide_index=True)

    else:
        st.warning("Dataset not found. Make sure `clinical_trials_cleaned.csv` is in the same folder as `app.py`.")
