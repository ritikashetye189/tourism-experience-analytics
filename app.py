import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
# Page configuration
st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)
# Project folder path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load saved machine learning models
rating_model = joblib.load(
    os.path.join(BASE_DIR, "best_rating_prediction_model.pkl")
)

classification_model = joblib.load(
    os.path.join(BASE_DIR, "visit_mode_classification_model.pkl")
)

# Load recommendation system
recommendation_data = joblib.load(
    os.path.join(BASE_DIR, "tourism_recommendation_system.pkl")
)

attraction_recommend_df = recommendation_data['attraction_data']
tfidf = recommendation_data['tfidf_vectorizer']
cosine_sim = recommendation_data['cosine_similarity']

# Load master dataset
master_df = pd.read_csv(
    os.path.join(BASE_DIR, "master_tourism_dataset.csv")
)

st.markdown("""
<div style="
    background-color: #E2F3E9;
    color: #123D2A;
    padding: 18px;
    border-radius: 10px;
    font-weight: bold;
">
    All models and datasets loaded successfully!
</div>
""", unsafe_allow_html=True)

# Custom Styling


st.markdown("""
<style>
.stApp {
    background-color: #F5F7FA;
    color: #1B263B;
}

h1, h2, h3, h4 {
    color: #163A5F !important;
}

/* General text */
p, label, span, li {
    color: #263445;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #DCE8F2;
}
[data-testid="stSidebar"] * {
    color: #163A5F !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 15px;
    border-radius: 10px;
}
[data-testid="stMetricValue"],
[data-testid="stMetricLabel"] {
    color: #163A5F !important;
}

/* Input boxes */
.stSelectbox div[data-baseweb="select"],
.stTextInput input,
.stNumberInput input {
    background-color: #FFFFFF !important;
    color: #163A5F !important;
}

/* Data tables */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
}

/* Buttons */
.stButton button {
    background-color: #163A5F;
    color: #FFFFFF !important;
}
.stButton button p {
    color: #FFFFFF !important;
}

/* Make success and information messages readable */
[data-testid="stAlert"] {
    background-color: #E2F3E9 !important;
}

[data-testid="stAlert"] * {
    color: #123D2A !important;
}

/* Make button text readable */
.stButton button,
.stButton button p,
.stButton button span {
    color: #FFFFFF !important;
}

/* Improve dropdown readability */
[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
}

[data-baseweb="select"] * {
    color: #163A5F !important;
}

/* Improve text inside dark feature cards */
.stMarkdown div[style*="background-color"] {
    color: #FFFFFF !important;
}

/* Light prediction result boxes */
[data-testid="stAlert"] {
    background-color: #E2F3E9 !important;
    border: 1px solid #A8D5B8 !important;
}

[data-testid="stAlert"] p {
    color: #123D2A !important;
    font-weight: bold !important;
}
</style>
""", unsafe_allow_html=True)


# Main heading
st.title("🌍 Tourism Experience Analytics")

st.subheader(
    "Classification, Prediction and Recommendation System"
)

st.write(
    "Welcome to the Tourism Experience Analytics application. "
    "Explore tourism insights, predict attraction ratings, "
    "classify visitor preferences, and discover attractions."
)

# Sidebar Navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Section",
    [
        "Home",
        "Data Overview",
        "Rating Prediction",
        "Visit Mode Classification",
        "Attraction Recommendation"
    ]
)

if page == "Home":

    # Home Page Highlights
    st.divider()
    st.subheader("Explore Our Project Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div style="background-color:#E3EDF5; padding:18px;
                    border-radius:10px; color:#163A5F;">
            <h4 style="color:#163A5F !important;">⭐ Rating Prediction</h4>
        </div>
        """, unsafe_allow_html=True)
        st.write("Predict tourism attraction ratings using Machine Learning.")

    with col2:
        st.markdown("""
        <div style="background-color:#E3EDF5; padding:18px;
                    border-radius:10px; color:#163A5F;">
            <h4 style="color:#163A5F !important;">👥 Visit Mode Classification</h4>
        </div>
        """, unsafe_allow_html=True)
        st.write("Predict visitor categories such as Family, Couples and Friends.")

    with col3:
        st.markdown("""
        <div style="background-color:#E3EDF5; padding:18px;
                    border-radius:10px; color:#163A5F;">
            <h4 style="color:#163A5F !important;">🏝️ Attraction Recommendation</h4>
        </div>
        """, unsafe_allow_html=True)
        st.write("Discover popular attractions based on ratings and categories.")
    st.divider()
    st.subheader("Project Dataset Information")

    st.write("• Total Records: 52,930")
    st.write("• Total Users: 33,530")
    st.write("• Total Attractions: 30")
    st.write("• Locations: Bali, Malang and Yogyakarta, Indonesia")

# Data Overview Page
if page == "Data Overview":

    st.header("📊 Tourism Data Overview")

    # Key Performance Indicators
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Transactions", f"{len(master_df):,}")
    col2.metric("Total Users", f"{master_df['UserId'].nunique():,}")
    col3.metric("Total Attractions", f"{master_df['AttractionId'].nunique():,}")
    col4.metric("Average Rating", f"{master_df['Rating'].mean():.2f} / 5")

    st.subheader("📍 Attraction Visits by Location")

    city_visits = (
        master_df.groupby("AttractionCity")
        .size()
        .reset_index(name="Total Visits")
    )

    st.bar_chart(
        city_visits.set_index("AttractionCity")
    )

    st.subheader("📋 Tourism Dataset Preview")

    st.dataframe(master_df.head(20), use_container_width=True)

# Rating Prediction Page
if page == "Rating Prediction":

    st.header("⭐ Attraction Rating Prediction")

    st.write("Enter visitor and attraction details to predict an attraction rating.")

    visit_year = st.selectbox("Visit Year", sorted(master_df["VisitYear"].dropna().unique()))

    visit_month = st.selectbox("Visit Month", list(range(1, 13)))

    visit_quarter = ((visit_month - 1) // 3) + 1

    season = (
        "Winter" if visit_month in [12, 1, 2]
        else "Spring" if visit_month in [3, 4, 5]
        else "Summer" if visit_month in [6, 7, 8]
        else "Autumn"
    )

    visit_mode = st.selectbox(
        "Visit Mode",
        sorted(master_df["VisitModeName"].dropna().unique())
    )

    attraction_type = st.selectbox(
        "Attraction Type",
        sorted(master_df["AttractionType"].dropna().unique())
    )

    country = st.selectbox(
        "Country",
        sorted(master_df["Country"].dropna().unique())
    )

    continent = st.selectbox(
        "Continent",
        sorted(master_df["Continent"].dropna().unique())
    )

    if st.button("Predict Rating"):

        input_data = pd.DataFrame(0, index=[0], columns=rating_model.feature_names_in_)

        input_data["VisitYear"] = visit_year
        input_data["VisitMonth"] = visit_month
        input_data["VisitQuarter"] = visit_quarter

        categorical_values = {
            "VisitSeason": season,
            "VisitModeName": visit_mode,
            "AttractionType": attraction_type,
            "Country": country,
            "Continent": continent
        }

        for column, value in categorical_values.items():
            encoded_column = f"{column}_{value}"

            if encoded_column in input_data.columns:
                input_data[encoded_column] = 1

        prediction = rating_model.predict(input_data)[0]

        prediction = max(1, min(5, prediction))

       st.markdown(
    
    st.markdown(
    f"""
    <div style="
        background-color: #E2F3E9;
        color: #123D2A;
        padding: 18px;
        border-radius: 10px;
        font-weight: bold;
    ">
        Predicted Attraction Rating: {prediction:.2f} / 5
    </div>
    """,
    unsafe_allow_html=True
)


# Visit Mode Classification Page
if page == "Visit Mode Classification":

    st.header("👥 Visit Mode Classification")

    st.write("Predict the likely visitor category based on travel details.")

    visit_year = st.selectbox(
        "Visit Year",
        sorted(master_df["VisitYear"].dropna().unique()),
        key="class_year"
    )

    visit_month = st.selectbox(
        "Visit Month",
        list(range(1, 13)),
        key="class_month"
    )

    visit_quarter = ((visit_month - 1) // 3) + 1

    season = (
        "Winter" if visit_month in [12, 1, 2]
        else "Spring" if visit_month in [3, 4, 5]
        else "Summer" if visit_month in [6, 7, 8]
        else "Autumn"
    )

    rating = st.slider(
        "Expected Rating",
        min_value=1.0,
        max_value=5.0,
        value=4.0,
        step=0.1
    )

    attraction_type = st.selectbox(
        "Attraction Type",
        sorted(master_df["AttractionType"].dropna().unique()),
        key="class_type"
    )

    country = st.selectbox(
        "Country",
        sorted(master_df["Country"].dropna().unique()),
        key="class_country"
    )

    continent = st.selectbox(
        "Continent",
        sorted(master_df["Continent"].dropna().unique()),
        key="class_continent"
    )

    if st.button("Predict Visit Mode"):

        input_data = pd.DataFrame(
            0,
            index=[0],
            columns=classification_model.feature_names_in_
        )

        input_data["VisitYear"] = visit_year
        input_data["VisitMonth"] = visit_month
        input_data["VisitQuarter"] = visit_quarter
        input_data["Rating"] = rating

        categorical_values = {
            "VisitSeason": season,
            "AttractionType": attraction_type,
            "Country": country,
            "Continent": continent
        }

        for column, value in categorical_values.items():

            encoded_column = f"{column}_{value}"

            if encoded_column in input_data.columns:
                input_data[encoded_column] = 1

        prediction = classification_model.predict(input_data)[0]

        st.success(f"Predicted Visit Mode: {prediction}")

# Attraction Recommendation Page
if page == "Attraction Recommendation":

    st.header("🏝️ Attraction Recommendation")

    st.write(
        "Select an attraction to discover other recommended "
        "tourism destinations."
    )

    attraction_list = sorted(
        attraction_recommend_df["Attraction"].unique()
    )

    selected_attraction = st.selectbox(
        "Choose an Attraction",
        attraction_list
    )

    top_n = st.slider(
        "Number of Recommendations",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Recommend Attractions"):

        selected = attraction_recommend_df[
            attraction_recommend_df["Attraction"]
            == selected_attraction
        ].iloc[0]

        selected_id = selected["AttractionId"]
        selected_type = selected["AttractionType"]

        candidates = attraction_recommend_df[
            attraction_recommend_df["AttractionId"]
            != selected_id
        ].copy()

        candidates["SameType"] = (
            candidates["AttractionType"] == selected_type
        ).astype(int)

        recommendations = candidates.sort_values(
            by=["SameType", "AverageRating", "TotalVisits"],
            ascending=[False, False, False]
        ).head(top_n)

        st.subheader("Recommended Attractions")

        st.dataframe(
            recommendations[
                [
                    "Attraction",
                    "AttractionType",
                    "AttractionCity",
                    "AverageRating",
                    "TotalVisits"
                ]
            ].reset_index(drop=True),
            use_container_width=True
        )


# Project Footer
st.divider()
st.markdown(
    "<center>🌍 <b>Tourism Experience Analytics</b> | "
    "Classification, Prediction and Recommendation System</center>",
    unsafe_allow_html=True
)
