import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Set page configurations
st.set_page_config(page_title="Shopper Spectrum AI", page_icon="🛒", layout="wide")

st.title("🛒 Shopper Spectrum: Customer Insights & Recommendation Engine")
st.markdown("---")

import os
import urllib.request
import ssl

# --- CONFIGURATIONS FOR DEPLOYMENT ---
GITHUB_USERNAME = "adityaa008001-code"  # Cleaned up the space to a hyphen
REPO_NAME = "shopper-spectrum-analytics"
RELEASE_TAG = "v1.0"
BASE_URL = f"https://github.com/{GITHUB_USERNAME}/{REPO_NAME}/releases/download/{RELEASE_TAG}/"

@st.cache_data
def load_data():
    files = [
        'rfm_data.pkl', 
        'item_similarity.pkl', 
        'cleaned_sales_data.pkl', 
        'monthly_sales_data.pkl', 
        'product_prices_data.pkl',
        'scaler.pkl',
        'kmeans_model.pkl'
    ]
    
    loaded_artifacts = {}
    ssl_context = ssl._create_unverified_context()
    
    for file in files:
        if os.path.exists(file):
            # Local setup loading
            if file.endswith('.pkl') and file not in ['scaler.pkl', 'kmeans_model.pkl']:
                df = pd.read_pickle(file)
                float_cols = df.select_dtypes(include=['float64']).columns
                df[float_cols] = df[float_cols].astype('float32')
                loaded_artifacts[file] = df
            else:
                with open(file, 'rb') as f:
                    loaded_artifacts[file] = pickle.load(f)
        else:
            # Cloud environment setup download
            file_url = BASE_URL + file
            with urllib.request.urlopen(file_url, context=ssl_context) as response:
                if file.endswith('.pkl') and file not in ['scaler.pkl', 'kmeans_model.pkl']:
                    df = pd.read_pickle(response)
                    float_cols = df.select_dtypes(include=['float64']).columns
                    df[float_cols] = df[float_cols].astype('float32')
                    loaded_artifacts[file] = df
                else:
                    loaded_artifacts[file] = pickle.loads(response.read())

    # Unpacking variables with names that perfectly match your dashboard tabs
    rfm_data = loaded_artifacts['rfm_data.pkl']
    item_sim = loaded_artifacts['item_similarity.pkl']
    sales_data = loaded_artifacts['cleaned_sales_data.pkl']
    time_data = loaded_artifacts['monthly_sales_data.pkl']
    price_data = loaded_artifacts['product_prices_data.pkl']
    scaler = loaded_artifacts['scaler.pkl']
    model = loaded_artifacts['kmeans_model.pkl']
        
    return rfm_data, item_sim, sales_data, time_data, price_data, scaler, model

try:
    rfm, item_sim, sales_df, time_df, price_df, scaler, kmeans = load_data()
except Exception as e:
    st.error(f"Error loading application data pipeline artifacts: {e}")
    st.stop()

# Create layout layout tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Product Recommendation", 
    "👥 Customer Segmentation", 
    "📅 Monthly Demand Analysis",
    "💰 Regional Price Matrix"
])

# ================= TAB 1: PRODUCT RECOMMENDATIONS & GEO INSIGHTS =================
with tab1:
    st.header("Find Similar Products & Global Demand")
    st.write("Select a product description below to discover recommendations and geographical breakdowns.")
    
    all_products = item_sim.index.tolist()
    product_input = st.selectbox("Type or select a product description:", all_products, key="prod_select_tab1")
    
    if st.button("Analyze Product", key="rec_btn"):
        col_left, col_right = st.columns(2)
        
        with col_left:
            if product_input in item_sim.index:
                sim_scores = item_sim[product_input].sort_values(ascending=False)
                top_5 = sim_scores.iloc[1:6]
                
                rec_df = pd.DataFrame({
                    'Recommended Product': top_5.index,
                    'Similarity Confidence Match': [f"{v*100:.1f}%" for v in top_5.values]
                })
                
                st.success("### 🎯 Top 5 Product Matches:")
                st.dataframe(rec_df, use_container_width=True)
            else:
                st.warning("Product not recognized.")
                
        with col_right:
            st.info("### 🌍 Global Quantity Ordered per Country:")
            product_sales = sales_df[sales_df['Description'] == product_input]
            if not product_sales.empty:
                geo_breakdown = product_sales.groupby('Country')['Quantity'].sum().reset_index()
                geo_breakdown = geo_breakdown.sort_values(by='Quantity', ascending=False).reset_index(drop=True)
                st.dataframe(geo_breakdown.style.format({'Quantity': '{:,}'}), use_container_width=True)
            else:
                st.write("No geographic distribution data found for this specific item.")

# ================= TAB 2: CUSTOMER CLUSTERING =================
with tab2:
    st.header("Real-Time Behavioral Segmentation")
    st.write("Input a single customer's performance parameters to predict their cluster classification.")
    
    c1, c2, c3 = st.columns(3)
    with c1:
        recency_input = st.number_input("Recency (Days since last checkout):", min_value=0, value=30)
    with c2:
        frequency_input = st.number_input("Frequency (Total distinct orders placed):", min_value=1, value=5)
    with c3:
        monetary_input = st.number_input("Monetary Value (Total money spent £):", min_value=0.1, value=250.0)
        
    if st.button("Predict Segment", key="seg_btn"):
        raw_inputs = np.array([[recency_input, frequency_input, monetary_input]])
        log_inputs = np.log1p(raw_inputs)
        scaled_inputs = scaler.transform(log_inputs)
        
        predicted_idx = kmeans.predict(scaled_inputs)[0]
        
        cluster_mapping = {0: 'At-Risk', 1: 'High-Value', 2: 'Occasional', 3: 'Regular'}
        segment = cluster_mapping.get(predicted_idx, "Unknown")
        
        color_map = {'High-Value': 'green', 'Regular': 'blue', 'Occasional': 'orange', 'At-Risk': 'red'}
        chosen_color = color_map.get(segment, 'grey')
        
        st.markdown(f"### Predicted Group Assignment: :{chosen_color}[**{segment}**]")

# ================= TAB 3: MONTHLY DEMAND ANALYSIS =================
with tab3:
    st.header("📅 Time-Series Analytics: Monthly Sales Trends")
    st.write("Uncover temporal demand insights across seasons, months, and specific inventories.")
    
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.subheader("🏆 Highest-Selling Products in a Month")
        available_months = sorted(time_df['Month'].unique())
        selected_month = st.selectbox("Choose a Month for Evaluation:", available_months)
        
        month_filtered = time_df[time_df['Month'] == selected_month]
        top_selling_month = month_filtered.groupby('Description')['Quantity'].sum().reset_index()
        top_selling_month = top_selling_month.sort_values(by='Quantity', ascending=False).head(10).reset_index(drop=True)
        st.dataframe(top_selling_month.style.format({'Quantity': '{:,}'}), use_container_width=True)
        
    with col_t2:
        st.subheader("📈 Monthly Quantity Timeline for a Product")
        all_products_t3 = sorted(time_df['Description'].unique())
        selected_product_t3 = st.selectbox("Select Target Product:", all_products_t3, key="prod_select_tab3")
        
        product_filtered = time_df[time_df['Description'] == selected_product_t3]
        product_timeline = product_filtered.groupby('Month')['Quantity'].sum().reset_index()
        product_timeline = product_timeline.sort_values(by='Month').reset_index(drop=True)
        
        if not product_timeline.empty:
            st.dataframe(product_timeline.style.format({'Quantity': '{:,}'}), use_container_width=True)
            st.bar_chart(data=product_timeline.set_index('Month'))
        else:
            st.write("No sales data recorded for this item over time.")

# ================= TAB 4: NEW REGIONAL PRICE MATRIX =================
with tab4:
    st.header("💰 Geographical Pricing Insights")
    st.write("Examine how individual product unit values fluctuate across different international market territories.")
    
    all_products_t4 = sorted(price_df['Description'].unique())
    selected_product_t4 = st.selectbox("Select a Product to Inspect Pricing:", all_products_t4, key="prod_select_tab4")
    
    # Filter prices for the selected product
    product_prices = price_df[price_df['Description'] == selected_product_t4]
    
    if not product_prices.empty:
        # Group by Country and calculate the average Unit Price (handles tiny variations gracefully)
        regional_prices = product_prices.groupby('Country')['UnitPrice'].mean().reset_index()
        regional_prices = regional_prices.sort_values(by='UnitPrice', ascending=False).reset_index(drop=True)
        
        # Format columns nicely
        regional_prices.columns = ['Market Territory (Country)', 'Average Unit Price (£)']
        
        col_matrix1, col_matrix2 = st.columns([1, 1])
        
        with col_matrix1:
            st.markdown("### 📋 International Price Breakdown Table")
            st.dataframe(
                regional_prices.style.format({'Average Unit Price (£)': '£ {:.2f}'}),
                use_container_width=True
            )
            
        with col_matrix2:
            st.markdown("### 📊 Pricing Variance Chart")
            # Create a simple interactive bar chart comparing pricing differences directly
            st.bar_chart(data=regional_prices.set_index('Market Territory (Country)'))
    else:
        st.write("No cross-border transactional pricing recorded for this inventory item.")