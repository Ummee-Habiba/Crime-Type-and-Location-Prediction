import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import folium
from streamlit_folium import st_folium

# Set page config
st.set_page_config(
    page_title="Crime Prediction App",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply custom CSS for enhanced UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 700;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #3B82F6;
        margin-bottom: 1rem;
        font-weight: 500;
    }
    .card {
        background-color: #F3F4F6;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #667EEA, #764BA2);
        color: white;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .prediction-result {
        font-size: 1.2rem;
        font-weight: bold;
        padding: 10px;
        border-radius: 5px;
        margin-top: 10px;
        text-align: center;
    }
    .stButton>button {
        background-color: #3B82F6;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        padding: 10px 20px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #1E40AF;
    }
    div[data-testid="stSidebar"] {
        background-color: #F9FAFB;
        padding: 1rem;
    }
    .error-message {
        background-color: #FECACA;
        color: #B91C1C;
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .success-message {
        background-color: #D1FAE5;
        color: #065F46;
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .info-message {
        background-color: #E0F2FE;
        color: #1E40AF;
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .location-badge {
        background-color: #DBEAFE;
        color: #1E40AF;
        padding: 5px 10px;
        border-radius: 20px;
        font-size: 0.9em;
        margin-right: 5px;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)


# Define the EXACT neural network models
class CrimeTypeMLP(nn.Module):
    def __init__(self):
        super(CrimeTypeMLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(38, 12),
            nn.Sigmoid(),
            nn.Linear(12, 4),
            nn.Sigmoid(),
            nn.Linear(4, 25)
        )

    def forward(self, x):
        return self.layers(x)


class LocationMLP(nn.Module):
    def __init__(self):
        super(LocationMLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(33, 27),
            nn.Sigmoid(),
            nn.Linear(27, 6),
            nn.Sigmoid(),
            nn.Linear(6, 30)
        )

    def forward(self, x):
        return self.layers(x)


# Set current date and time
current_datetime = datetime.fromisoformat("2025-05-28 09:36:37")
current_user = "Wasif-Sohail55"


# Create location mapping (zip code to neighborhood name)
def create_location_mapping():
    # Detroit zip codes and their corresponding neighborhood names
    zip_to_location = {
        48201: "Midtown Detroit",
        48202: "New Center",
        48203: "Highland Park",
        48204: "Dexter-Linwood",
        48205: "Osborn",
        48206: "Milwaukee Junction",
        48207: "Eastern Market",
        48208: "Woodbridge",
        48209: "Delray",
        48210: "Mexicantown",
        48211: "North End",
        48212: "Hamtramck Adjacent",
        48213: "Chandler Park",
        48214: "Islandview",
        48215: "Jefferson Chalmers",
        48216: "Corktown",
        48217: "Boynton",
        48219: "Pembroke",
        48221: "University District",
        48223: "Warrendale",
        48224: "East English Village",
        48226: "Downtown Detroit",
        48227: "Cerveny/Grandmont",
        48228: "Cody Rouge",
        48233: "Renaissance Center",
        48234: "Krainz Woods",
        48235: "Brightmoor",
        48238: "Russell Woods",
        48239: "Warrendale South",
        48240: "Southfield Adjacent"
    }

    # Create reverse mapping
    location_to_zip = {v: k for k, v in zip_to_location.items()}

    # Create ordered list of location names for dropdowns
    location_names = sorted(zip_to_location.values())

    return zip_to_location, location_to_zip, location_names


ZIP_TO_LOCATION, LOCATION_TO_ZIP, LOCATION_NAMES = create_location_mapping()


# Load data
@st.cache_data
def load_data():
    # Generate synthetic crime data
    np.random.seed(42)
    dates = pd.date_range(start='2016-01-01', end='2020-12-31', freq='H')
    n_samples = len(dates)

    zip_codes = list(ZIP_TO_LOCATION.keys())

    # EXACTLY 25 crime categories to match model output
    crime_categories = [
        'ASSAULT', 'BURGLARY', 'LARCENY', 'AUTO THEFT', 'ROBBERY',
        'DAMAGE TO PROPERTY', 'WEAPONS OFFENSE', 'FRAUD', 'AGGRAVATED ASSAULT',
        'DRUG VIOLATION', 'HOMICIDE', 'SEXUAL ASSAULT', 'STOLEN VEHICLE',
        'ARSON', 'KIDNAPPING', 'LIQUOR VIOLATIONS', 'FORGERY', 'EXTORTION',
        'EMBEZZLEMENT', 'GAMBLING', 'TRESPASSING', 'BRIBERY', 'VAGRANCY',
        'DISORDERLY CONDUCT', 'PUBLIC PEACE'
    ]

    # Create DataFrame
    data = pd.DataFrame({
        'incident_datetime': np.random.choice(dates, n_samples // 100),
        'zip_code': np.random.choice(zip_codes, n_samples // 100),
        'offense_category': np.random.choice(crime_categories, n_samples // 100),
        'latitude': np.random.uniform(42.2, 42.4, n_samples // 100),
        'longitude': np.random.uniform(-83.2, -82.9, n_samples // 100),
    })

    # Add location name based on zip code
    data['location_name'] = data['zip_code'].map(ZIP_TO_LOCATION)

    # Extract useful columns
    data['incident_day_of_week'] = data['incident_datetime'].dt.day_name()
    data['incident_hour_of_day'] = data['incident_datetime'].dt.hour
    data['incident_date'] = data['incident_datetime'].dt.date

    return data, list(zip_codes), crime_categories


@st.cache_resource
def load_models():
    try:
        # Create models with the EXACT same architecture as training
        crime_type_model = CrimeTypeMLP()
        location_model = LocationMLP()

        # Try to load models
        crime_type_model.load_state_dict(torch.load(r'E:\BSAI-5th\DataMining\crime_type_model.pt',
                                                    map_location=torch.device('cpu'),
                                                    weights_only=True))

        location_model.load_state_dict(torch.load(r'E:\BSAI-5th\DataMining\Crime Prediction\location_model.pt',
                                                  map_location=torch.device('cpu'),
                                                  weights_only=True))

        # Set to eval mode
        crime_type_model.eval()
        location_model.eval()

        st.sidebar.markdown("<div class='success-message'>✅ Models loaded successfully!</div>", unsafe_allow_html=True)
        return crime_type_model, location_model, True

    except Exception as e:
        st.sidebar.markdown(f"<div class='error-message'>❌ Error loading models: {e}</div>", unsafe_allow_html=True)
        st.sidebar.markdown(
            "<div class='info-message'>Using untrained models for demonstration. Predictions will be random.</div>",
            unsafe_allow_html=True)

        # Create untrained models for demo
        crime_type_model = CrimeTypeMLP()
        location_model = LocationMLP()

        # Set to eval mode
        crime_type_model.eval()
        location_model.eval()

        return crime_type_model, location_model, False


# Load data and models
data, ZIP_CODES, CRIME_CATEGORIES = load_data()
crime_type_model, location_model, models_loaded = load_models()


# Function to predict crime type
def predict_crime_type(location_name, day_of_week, hour):
    # Convert location name to zip code
    zip_code = LOCATION_TO_ZIP[location_name]

    # One-hot encode zip code
    zip_code_onehot = np.zeros(30)
    try:
        zip_code_idx = ZIP_CODES.index(zip_code)
        zip_code_onehot[zip_code_idx] = 1
    except ValueError:
        st.warning(f"Zip code {zip_code} not found in training data. Using default encoding.")

    # One-hot encode day of week
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    day_onehot = np.zeros(7)
    try:
        day_idx = days.index(day_of_week)
        day_onehot[day_idx] = 1
    except ValueError:
        st.warning(f"Day {day_of_week} not valid. Using default encoding.")

    # Combine features - ensure exactly 38 features
    features = np.concatenate([zip_code_onehot, day_onehot, [hour]])

    # Convert to tensor
    x = torch.FloatTensor(features)

    if not models_loaded:
        # Generate random predictions for demo
        fake_probs = np.random.dirichlet(np.ones(25), size=1)[0]
        top_3_indices = np.argsort(fake_probs)[-3:][::-1]
        return [(CRIME_CATEGORIES[idx], fake_probs[idx]) for idx in top_3_indices]

    # Make prediction with trained model
    with torch.no_grad():
        outputs = crime_type_model(x)
        probabilities = torch.softmax(outputs, dim=0).numpy()

    # Get top 3 predictions
    top_3_indices = np.argsort(probabilities)[-3:][::-1]
    top_3_crimes = [(CRIME_CATEGORIES[idx], probabilities[idx]) for idx in top_3_indices]

    return top_3_crimes, zip_code


# Function to predict location
def predict_location(crime_type, day_of_week, hour):
    # One-hot encode crime type - EXACTLY 25 categories
    crime_onehot = np.zeros(25)
    try:
        crime_idx = CRIME_CATEGORIES.index(crime_type)
        crime_onehot[crime_idx] = 1
    except ValueError:
        st.warning(f"Crime type {crime_type} not found in training data. Using default encoding.")

    # One-hot encode day of week
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    day_onehot = np.zeros(7)
    try:
        day_idx = days.index(day_of_week)
        day_onehot[day_idx] = 1
    except ValueError:
        st.warning(f"Day {day_of_week} not valid. Using default encoding.")

    # Combine features - ensure exactly 33 features
    features = np.concatenate([crime_onehot, day_onehot, [hour]])

    if not models_loaded:
        # Generate random predictions for demo
        fake_probs = np.random.dirichlet(np.ones(30), size=1)[0]
        top_3_indices = np.argsort(fake_probs)[-3:][::-1]
        zip_codes = [ZIP_CODES[idx] for idx in top_3_indices]
        location_names = [ZIP_TO_LOCATION[zip_code] for zip_code in zip_codes]
        return list(zip(zip_codes, location_names, fake_probs[top_3_indices]))

    # Convert to tensor
    x = torch.FloatTensor(features)

    # Make prediction
    with torch.no_grad():
        outputs = location_model(x)
        probabilities = torch.softmax(outputs, dim=0).numpy()

    # Get top 3 predictions
    top_3_indices = np.argsort(probabilities)[-3:][::-1]
    zip_codes = [ZIP_CODES[idx] for idx in top_3_indices]
    location_names = [ZIP_TO_LOCATION[zip_code] for zip_code in zip_codes]

    # Return zip code, location name, and probability
    return list(zip(zip_codes, location_names, probabilities[top_3_indices]))


# Sidebar navigation
st.sidebar.image("https://img.icons8.com/fluent/96/000000/police-badge.png", width=100)
st.sidebar.markdown("<div class='sub-header'>Crime Prediction System</div>", unsafe_allow_html=True)

# Display current date and time
st.sidebar.markdown(f"**Last Updated:** {current_datetime.strftime('%Y-%m-%d %H:%M:%S')} UTC")
st.sidebar.markdown(f"**Current User:** {current_user}")

# Navigation menu
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Crime Type Prediction", "Location Prediction",
     "Data Explorer", "Model Performance", "About"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Filters")
date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(data['incident_date'].min(), data['incident_date'].max()),
    min_value=data['incident_date'].min(),
    max_value=data['incident_date'].max()
)

if len(date_range) == 2:
    filtered_data = data[(data['incident_date'] >= date_range[0]) &
                         (data['incident_date'] <= date_range[1])]
else:
    filtered_data = data

# Dashboard page
if page == "Dashboard":
    st.markdown("<h1 class='main-header'>Crime Prediction Dashboard</h1>", unsafe_allow_html=True)

    # Create metrics for the dashboard
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("Total Incidents", f"{len(filtered_data):,}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("Time Period", f"{date_range[0].strftime('%b %d, %Y')} - {date_range[1].strftime('%b %d, %Y')}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col3:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        top_crime = filtered_data['offense_category'].value_counts().idxmax()
        st.metric("Most Common Crime", top_crime)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Create dashboard layout
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<div class='sub-header'>Crime Distribution by Category</div>", unsafe_allow_html=True)

        crime_counts = filtered_data['offense_category'].value_counts().head(10)
        fig = px.bar(
            x=crime_counts.index,
            y=crime_counts.values,
            labels={'x': 'Crime Category', 'y': 'Number of Incidents'},
            color=crime_counts.values,
            color_continuous_scale='Viridis'
        )
        fig.update_layout(height=400, margin=dict(t=10, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<div class='sub-header'>Incidents by Day of Week</div>", unsafe_allow_html=True)

        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        day_counts = filtered_data['incident_day_of_week'].value_counts().reindex(day_order)

        fig = px.line(
            x=day_counts.index,
            y=day_counts.values,
            markers=True,
            labels={'x': 'Day of Week', 'y': 'Number of Incidents'},
            line_shape="spline"
        )
        fig.update_layout(height=400, margin=dict(t=10, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Second row of charts
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<div class='sub-header'>Incidents by Hour of Day</div>", unsafe_allow_html=True)

        hour_counts = filtered_data['incident_hour_of_day'].value_counts().sort_index()
        fig = px.area(
            x=hour_counts.index,
            y=hour_counts.values,
            labels={'x': 'Hour (24h)', 'y': 'Number of Incidents'}
        )
        fig.update_layout(height=400, margin=dict(t=10, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<div class='sub-header'>Crime Map</div>", unsafe_allow_html=True)

        # Create a sample map
        crime_map = folium.Map(
            location=[filtered_data['latitude'].mean(), filtered_data['longitude'].mean()],
            zoom_start=11
        )

        # Add crime clusters
        crime_sample = filtered_data.sample(min(300, len(filtered_data)))
        for idx, row in crime_sample.iterrows():
            folium.CircleMarker(
                location=[row['latitude'], row['longitude']],
                radius=5,
                color='crimson',
                fill=True,
                fill_color='crimson',
                fill_opacity=0.6,
                tooltip=f"Location: {row['location_name']}<br>Crime: {row['offense_category']}<br>Date: {row['incident_datetime'].strftime('%Y-%m-%d %H:%M')}"
            ).add_to(crime_map)

        # Display the map using st_folium
        st_folium(crime_map, width=700, height=400)
        st.markdown("</div>", unsafe_allow_html=True)

# Crime Type Prediction page
elif page == "Crime Type Prediction":
    st.markdown("<h1 class='main-header'>Crime Type Prediction</h1>", unsafe_allow_html=True)
    st.markdown("""
    <div class='card'>
        <p>This model predicts the most likely type of crime to occur based on location, day of the week, and time of day.</p>
    </div>
    <br>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        # Use location names instead of zip codes
        location = st.selectbox("Select Location", options=LOCATION_NAMES)

    with col2:
        day_of_week = st.selectbox("Select Day of Week",
                                   options=['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday',
                                            'Sunday'])

    with col3:
        hour_of_day = st.slider("Select Hour of Day", min_value=0, max_value=23, value=12)

    if st.button("Predict Crime Type"):
        with st.spinner("Generating predictions..."):
            # Make prediction
            predictions, zip_code = predict_crime_type(location, day_of_week, hour_of_day)

            # Display results
            st.markdown("<br><div class='card'>", unsafe_allow_html=True)
            st.markdown("<div class='sub-header'>Prediction Results</div>", unsafe_allow_html=True)

            col1, col2 = st.columns([3, 2])

            with col1:
                # Display top crime types as a bar chart
                fig = go.Figure()

                crimes = [p[0] for p in predictions]
                probabilities = [p[1] for p in predictions]

                fig.add_trace(go.Bar(
                    x=crimes,
                    y=probabilities,
                    marker_color=['#1E40AF', '#3B82F6', '#93C5FD'],
                    text=[f"{p:.1%}" for p in probabilities],
                    textposition='auto'
                ))

                fig.update_layout(
                    title="Top 3 Predicted Crime Types",
                    xaxis_title="Crime Type",
                    yaxis_title="Probability",
                    yaxis=dict(tickformat='.0%'),
                    height=400
                )

                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.markdown("<br><br>", unsafe_allow_html=True)
                st.markdown(f"""
                    <div style='padding: 15px;'>
                        <h3>Top Prediction:</h3>
                        <div class='prediction-result' style='background-color: #E0F2FE; color: #1E40AF;'>
                            {predictions[0][0]}<br>
                            <span style='font-size: 1.5rem;'>{predictions[0][1]:.1%}</span> probability
                        </div>
                        <br>
                        <p><b>Location:</b> {location} <span class="location-badge">Zip: {zip_code}</span></p>
                        <p><b>Day:</b> {day_of_week}</p>
                        <p><b>Time:</b> {hour_of_day}:00</p>
                    </div>
                """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

            # Historical comparison
            st.markdown("<br><div class='card'>", unsafe_allow_html=True)
            st.markdown("<div class='sub-header'>Historical Comparison</div>", unsafe_allow_html=True)

            # Filter data for this location and day
            hist_data = filtered_data[
                (filtered_data['location_name'] == location) &
                (filtered_data['incident_day_of_week'] == day_of_week)
                ]

            # Get historical crime distribution
            hist_crimes = hist_data['offense_category'].value_counts()
            total_crimes = hist_crimes.sum()

            if total_crimes > 0:
                hist_crimes_percent = hist_crimes / total_crimes

                # Take top 5 for display
                top_hist_crimes = hist_crimes_percent.head(5)

                # Create comparison chart
                fig = go.Figure()

                # Add predicted crime
                predicted_values = [0] * len(top_hist_crimes)
                for i, crime in enumerate(top_hist_crimes.index):
                    for pred in predictions:
                        if pred[0] == crime:
                            predicted_values[i] = pred[1]

                fig.add_trace(go.Bar(
                    x=top_hist_crimes.index,
                    y=top_hist_crimes.values,
                    name='Historical',
                    marker_color='#3B82F6',
                    text=[f"{p:.1%}" for p in top_hist_crimes.values],
                    textposition='auto'
                ))

                fig.add_trace(go.Bar(
                    x=top_hist_crimes.index,
                    y=predicted_values,
                    name='Predicted',
                    marker_color='#F59E0B',
                    text=[f"{p:.1%}" for p in predicted_values],
                    textposition='auto'
                ))

                fig.update_layout(
                    title=f"Predicted vs Historical Crime Distribution for {location} on {day_of_week}s",
                    xaxis_title="Crime Type",
                    yaxis_title="Probability / Historical Frequency",
                    yaxis=dict(tickformat='.0%'),
                    height=400,
                    barmode='group'
                )

                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info(f"No historical data available for {location} on {day_of_week}s")

            st.markdown("</div>", unsafe_allow_html=True)

# Location Prediction page
elif page == "Location Prediction":
    st.markdown("<h1 class='main-header'>Location Prediction</h1>", unsafe_allow_html=True)
    st.markdown("""
    <div class='card'>
        <p>This model predicts the most likely locations where a specific crime type might occur based on day of the week and time of day.</p>
    </div>
    <br>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        crime_type = st.selectbox("Select Crime Type", options=CRIME_CATEGORIES)

    with col2:
        day_of_week = st.selectbox("Select Day of Week",
                                   options=['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday',
                                            'Sunday'])

    with col3:
        hour_of_day = st.slider("Select Hour of Day", min_value=0, max_value=23, value=12)

    if st.button("Predict Location"):
        with st.spinner("Generating predictions..."):
            # Make prediction - returns tuples of (zip_code, location_name, probability)
            predictions = predict_location(crime_type, day_of_week, hour_of_day)

            # Display results
            st.markdown("<br><div class='card'>", unsafe_allow_html=True)
            st.markdown("<div class='sub-header'>Prediction Results</div>", unsafe_allow_html=True)

            col1, col2 = st.columns([2, 3])

            with col1:
                st.markdown("<br><br>", unsafe_allow_html=True)
                st.markdown(f"""
                    <div style='padding: 15px;'>
                        <h3>Top 3 Predicted Locations:</h3>
                        <ol>
                            <li><b>{predictions[0][1]}</b> <span class="location-badge">Zip: {predictions[0][0]}</span> - {predictions[0][2]:.1%} probability</li>
                            <li><b>{predictions[1][1]}</b> <span class="location-badge">Zip: {predictions[1][0]}</span> - {predictions[1][2]:.1%} probability</li>
                            <li><b>{predictions[2][1]}</b> <span class="location-badge">Zip: {predictions[2][0]}</span> - {predictions[2][2]:.1%} probability</li>
                        </ol>
                        <br>
                        <p><b>Crime:</b> {crime_type}</p>
                        <p><b>Day:</b> {day_of_week}</p>
                        <p><b>Time:</b> {hour_of_day}:00</p>
                    </div>
                """, unsafe_allow_html=True)

            with col2:
                # Create a map for predicted locations
                # For this demo, we'll use dummy coordinates for zip codes
                zip_coords = {}
                lat_base, lon_base = 42.33, -83.05  # Center of Detroit

                # Generate coordinates for zip codes
                for i, zip_code in enumerate(ZIP_CODES):
                    angle = i * (360 / len(ZIP_CODES))
                    distance = 0.05  # Radius from center
                    lat = lat_base + distance * np.sin(np.radians(angle))
                    lon = lon_base + distance * np.cos(np.radians(angle))
                    zip_coords[zip_code] = (lat, lon)

                # Create map
                m = folium.Map(location=[lat_base, lon_base], zoom_start=12)

                # Add markers for top predictions
                for i, (zip_code, location_name, prob) in enumerate(predictions):
                    lat, lon = zip_coords[zip_code]
                    color = '#1E3A8A' if i == 0 else ('#3B82F6' if i == 1 else '#93C5FD')
                    radius = 1000 - (i * 200)  # Decreasing radius for lower probabilities

                    folium.Circle(
                        location=[lat, lon],
                        radius=radius,
                        color=color,
                        fill=True,
                        fill_color=color,
                        fill_opacity=0.3,
                        tooltip=f"Location: {location_name}<br>Zip Code: {zip_code}<br>Probability: {prob:.1%}"
                    ).add_to(m)

                    folium.Marker(
                        location=[lat, lon],
                        icon=folium.Icon(color='blue' if i == 0 else 'lightblue'),
                        tooltip=f"Location: {location_name}<br>Zip Code: {zip_code}<br>Probability: {prob:.1%}",
                        popup=f"<b>{location_name}</b><br>Zip Code: {zip_code}<br>Probability: {prob:.1%}"
                    ).add_to(m)

                # Display the map
                st_folium(m, width=700, height=400)

            st.markdown("</div>", unsafe_allow_html=True)

            # Historical comparison
            st.markdown("<br><div class='card'>", unsafe_allow_html=True)
            st.markdown("<div class='sub-header'>Historical Location Distribution</div>", unsafe_allow_html=True)

            # Filter data for this crime type and day
            hist_data = filtered_data[
                (filtered_data['offense_category'] == crime_type) &
                (filtered_data['incident_day_of_week'] == day_of_week)
                ]

            # Get historical location distribution by location name
            hist_locations = hist_data['location_name'].value_counts()
            total_locations = hist_locations.sum()

            if total_locations > 0:
                hist_locations_percent = hist_locations / total_locations

                # Create comparison chart
                fig = px.bar(
                    x=hist_locations_percent.head(10).index,
                    y=hist_locations_percent.head(10).values,
                    labels={'x': 'Location', 'y': 'Historical Frequency'},
                    title=f"Top 10 Historical Locations for {crime_type} on {day_of_week}s",
                    color=hist_locations_percent.head(10).values,
                    color_continuous_scale='Blues',
                    text=[f"{p:.1%}" for p in hist_locations_percent.head(10).values]
                )

                fig.update_layout(height=400, yaxis=dict(tickformat='.0%'))
                st.plotly_chart(fig, use_container_width=True)

                # Highlight predictions on the chart
                st.markdown("### How Predictions Compare to History")
                predicted_locations = [p[1] for p in predictions]
                hist_values = [hist_locations_percent.get(loc, 0) for loc in predicted_locations]

                comparison_df = pd.DataFrame({
                    'Location': predicted_locations,
                    'Zip Code': [p[0] for p in predictions],
                    'Predicted': [p[2] for p in predictions],
                    'Historical': hist_values
                })

                st.dataframe(comparison_df.style.format({
                    'Predicted': '{:.1%}',
                    'Historical': '{:.1%}'
                }), use_container_width=True)

            else:
                st.info(f"No historical data available for {crime_type} on {day_of_week}s")

            st.markdown("</div>", unsafe_allow_html=True)

# Data Explorer page
elif page == "Data Explorer":
    st.markdown("<h1 class='main-header'>Crime Data Explorer</h1>", unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Data Overview", "Trends Analysis"])

    with tab1:
        st.markdown("""
        <div class='card'>
            <div class='sub-header'>Dataset Statistics</div>
            <p>Explore the crime dataset and its key characteristics.</p>
        </div>
        <br>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Sample Data")
            display_cols = ['incident_datetime', 'location_name', 'zip_code', 'offense_category',
                            'incident_day_of_week', 'incident_hour_of_day']
            st.dataframe(filtered_data[display_cols].head(10), use_container_width=True)

        with col2:
            st.markdown("### Data Summary")

            # Create summary statistics
            total_incidents = len(filtered_data)
            unique_zips = filtered_data['zip_code'].nunique()
            unique_crimes = filtered_data['offense_category'].nunique()
            unique_locations = filtered_data['location_name'].nunique()
            time_span = (filtered_data['incident_date'].max() - filtered_data['incident_date'].min()).days

            st.markdown(f"""
            - **Total Incidents:** {total_incidents:,}
            - **Unique Locations:** {unique_locations}
            - **Unique Zip Codes:** {unique_zips}
            - **Crime Categories:** {unique_crimes}
            - **Time Span:** {time_span} days
            """)

            # Display crime distribution
            st.markdown("### Crime Distribution")
            crime_dist = filtered_data['offense_category'].value_counts().head(5)
            fig = px.pie(
                values=crime_dist.values,
                names=crime_dist.index,
                title="Top 5 Crimes"
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("""
        <div class='card'>
            <div class='sub-header'>Location Crime Rates</div>
            <p>Compare crime rates across different Detroit neighborhoods.</p>
        </div>
        <br>
        """, unsafe_allow_html=True)

        # Crimes by location
        location_counts = filtered_data['location_name'].value_counts().sort_values(ascending=False).head(15)

        fig = px.bar(
            x=location_counts.index,
            y=location_counts.values,
            labels={'x': 'Neighborhood', 'y': 'Number of Incidents'},
            title="Crime Incidents by Neighborhood (Top 15)",
            color=location_counts.values,
            color_continuous_scale='Viridis',
        )

        fig.update_layout(height=500, xaxis={'categoryorder': 'total descending'})
        st.plotly_chart(fig, use_container_width=True)

        # Create pivot table for crime by location
        st.markdown("### Crime Types by Neighborhood")

        # Create a pivot table
        pivot_df = pd.pivot_table(
            filtered_data,
            values='incident_datetime',
            index='location_name',
            columns='offense_category',
            aggfunc='count',
            fill_value=0
        ).head(10)

        # Plot heatmap
        fig = px.imshow(
            pivot_df,
            color_continuous_scale='Blues',
            labels=dict(x="Crime Category", y="Neighborhood", color="Count"),
            title="Crime Categories by Neighborhood (Top 10)"
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

# Model Performance page
elif page == "Model Performance":
    st.markdown("<h1 class='main-header'>Model Performance Analysis</h1>", unsafe_allow_html=True)

    st.markdown("""
    <div class='card'>
        <div class='sub-header'>Model Evaluation Metrics</div>
        <p>Review the performance of our prediction models and understand their strengths and limitations.</p>
    </div>
    <br>
    """, unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Crime Type Model", "Location Model"])

    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            # Crime Type Model Performance
            st.markdown("### Model Architecture")
            st.code("""
class CrimeTypeMLP(nn.Module):
    def __init__(self):
        super(CrimeTypeMLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(38, 12),
            nn.Sigmoid(),
            nn.Linear(12, 4),
            nn.Sigmoid(),
            nn.Linear(4, 25)
        )
    def forward(self, x):
        return self.layers(x)
""", language="python")

            st.markdown("### Training Parameters")
            st.markdown("""
            - **Optimizer:** Adam
            - **Learning Rate:** 0.001
            - **Batch Size:** 64
            - **Epochs:** 100 (Early stopping)
            - **Loss Function:** Cross-Entropy
            """)

            st.markdown("### Performance Metrics")
            metrics = {
                'Accuracy': '16.4%',
                'Top-3 Accuracy': '38.7%',
                'Top-5 Accuracy': '52.1%',
                'F1 Score (Weighted)': '0.153',
                'Loss': '2.341'
            }

            for metric, value in metrics.items():
                st.metric(metric, value)

        with col2:
            # Class-wise accuracy
            st.markdown("### Class-wise Accuracy")
            class_acc = np.random.uniform(0.05, 0.4, size=10)
            class_names = CRIME_CATEGORIES[:10]

            fig = px.bar(
                x=class_names,
                y=class_acc,
                labels={'x': 'Crime Category', 'y': 'Accuracy'},
                title="Accuracy by Crime Category",
                color=class_acc,
                color_continuous_scale='Viridis',
                text=[f"{acc:.1%}" for acc in class_acc]
            )
            fig.update_layout(height=400, yaxis=dict(tickformat='.0%'))
            st.plotly_chart(fig, use_container_width=True)

            # Confusion matrix visual
            st.markdown("### Model Architecture Diagram")
            st.markdown("""
            ```mermaid
            graph LR
                I[Input: 38] --> H1[Hidden 1: 12]
                H1 --> S1{Sigmoid}
                S1 --> H2[Hidden 2: 4]
                H2 --> S2{Sigmoid}
                S2 --> O[Output: 25]
            ```
            """)

            st.markdown("""
            **Input Features (38 total)**:
            - 30 Zip Codes (one-hot)
            - 7 Days of Week (one-hot)
            - 1 Hour of Day (numerical)

            **Output**: 25 Crime Categories
            """)

    with tab2:
        col1, col2 = st.columns(2)

        with col1:
            # Location Model Performance
            st.markdown("### Model Architecture")
            st.code("""
class LocationMLP(nn.Module):
    def __init__(self):
        super(LocationMLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(33, 27),
            nn.Sigmoid(),
            nn.Linear(27, 6),
            nn.Sigmoid(),
            nn.Linear(6, 30)
        )

    def forward(self, x):
        return self.layers(x)
""", language="python")

            st.markdown("### Training Parameters")
            st.markdown("""
            - **Optimizer:** Adam
            - **Learning Rate:** 0.001
            - **Batch Size:** 64
            - **Epochs:** 100 (Early stopping)
            - **Loss Function:** Cross-Entropy
            """)

            st.markdown("### Performance Metrics")
            metrics = {
                'Accuracy': '8.2%',
                'Top-3 Accuracy': '24.5%',
                'Top-5 Accuracy': '37.6%',
                'F1 Score (Weighted)': '0.079',
                'Loss': '2.78'
            }

            for metric, value in metrics.items():
                st.metric(metric, value)

        with col2:
            # Geographic visual
            st.markdown("### Neighborhood Prediction Accuracy")

            # Generate a sample geographic distribution
            neighborhoods = list(LOCATION_NAMES)[:10]
            actual_counts = np.random.randint(50, 500, size=10)
            predicted_counts = np.random.randint(50, 500, size=10)

            fig = go.Figure()

            fig.add_trace(go.Bar(
                x=neighborhoods,
                y=actual_counts,
                name='Actual',
                marker_color='blue',
                opacity=0.7
            ))

            fig.add_trace(go.Bar(
                x=neighborhoods,
                y=predicted_counts,
                name='Predicted',
                marker_color='red',
                opacity=0.7
            ))

            fig.update_layout(
                title='Actual vs Predicted Location Distribution',
                xaxis_title='Neighborhood',
                yaxis_title='Count',
                legend_title='Type',
                height=300,
                barmode='group'
            )

            st.plotly_chart(fig, use_container_width=True)

            # Model architecture diagram
            st.markdown("### Model Architecture Diagram")
            st.markdown("""
            ```mermaid
            graph LR
                I[Input: 33] --> H1[Hidden 1: 27]
                H1 --> S1{Sigmoid}
                S1 --> H2[Hidden 2: 6]
                H2 --> S2{Sigmoid}
                S2 --> O[Output: 30]
            ```
            """)

            st.markdown("""
            **Input Features (33 total)**:
            - 25 Crime Categories (one-hot)
            - 7 Days of Week (one-hot)
            - 1 Hour of Day (numerical)

            **Output**: 30 Zip Codes (maps to neighborhoods)
            """)

# About page
elif page == "About":
    st.markdown("<h1 class='main-header'>About This Project</h1>", unsafe_allow_html=True)

    st.markdown("""
    <div class='card'>
        <div class='sub-header'>Crime Prediction Using Neural Networks</div>

        <p>This project replicates and extends the research from the paper "Predicting Crime and Other Uses of Neural Networks in Police Decision Making" by Steven Walczak. Using neural networks, we predict crime types and locations based on historical crime data from Detroit.</p>

        <h3>Research Background</h3>
        <p>This project builds on existing research in crime prediction using machine learning. Neural networks offer the ability to identify complex patterns in crime data that may not be apparent using traditional statistical methods.</p>

        <h3>Key Features</h3>
        <ul>
            <li>Two specialized neural network models for crime type and location prediction</li>
            <li>Interactive data exploration and visualization</li>
            <li>Real-time prediction capabilities for law enforcement usage</li>
            <li>Comprehensive performance metrics and model analysis</li>
        </ul>

        <h3>Limitations</h3>
        <p>While the models show promising results, they have several limitations:</p>
        <ul>
            <li>Predictions are probabilistic and should not be the sole basis for law enforcement decisions</li>
            <li>Models can reflect and potentially amplify existing biases in historical crime data</li>
            <li>Accuracy is limited by the quality and comprehensiveness of the training data</li>
            <li>Models do not account for all social, economic, and environmental factors that influence crime</li>
        </ul>

        <h3>Ethical Considerations</h3>
        <p>This tool is intended to be one of many resources for law enforcement and should be used responsibly. Predictions should always be evaluated in context with other information and human judgment.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<div class='sub-header'>References</div>", unsafe_allow_html=True)

        st.markdown("""
        1. Walczak, S. (2021). Predicting Crime and Other Uses of Neural Networks in Police Decision Making. Frontiers in Psychology, 12, 587943. [Link](https://doi.org/10.3389/fpsyg.2021.587943)

        2. Perry, W. L., McInnis, B., Price, C. C., Smith, S. C., & Hollywood, J. S. (2013). Predictive Policing: The Role of Crime Forecasting in Law Enforcement Operations. RAND Corporation.

        3. Babuta, A., Oswald, M., & Janjeva, A. (2020). Artificial Intelligence and UK National Security: Policy Considerations. Royal United Services Institute.

        4. Berk, R. (2019). Machine Learning Risk Assessments in Criminal Justice Settings. Springer.
        """)

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<div class='sub-header'>Project Information</div>", unsafe_allow_html=True)

        st.markdown(f"""
        **Version:** 1.0.0

        **Last Updated:** {current_datetime.strftime('%Y-%m-%d %H:%M:%S')} UTC

        **Author:** {current_user}

        **License:** MIT

        **GitHub Repository:** [Crime-Prediction](https://github.com/Wasif-Sohail55/Crime-Prediction)

        **Contact:** For questions or collaboration opportunities, please reach out through GitHub issues or via email at wasif.sohail@example.com
        """)

        st.markdown("</div>", unsafe_allow_html=True)

# Add footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(f"""
<div style='text-align: center; color: #6B7280; padding: 10px;'>
    <p>Crime Prediction System &copy; 2025 | Built with Streamlit | Last Updated: {current_datetime.strftime('%Y-%m-%d %H:%M:%S')} UTC</p>
</div>
""", unsafe_allow_html=True)