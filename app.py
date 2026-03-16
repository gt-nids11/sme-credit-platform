import streamlit as st
import pandas as pd
import numpy as np
import json
import hashlib
from datetime import datetime, timedelta
from faker import Faker
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
import shap
import plotly.express as px
import matplotlib.pyplot as plt

# Streamlit Page Configuration
st.set_page_config(page_title="SME Credit Assessment", layout="wide")

# --- 1. Data Layer ---
@st.cache_data
def generate_synthetic_data(num_records=50):
    """
    Generate a sample dataset of SMEs.
    Includes business_id, monthly_revenue (12-month array), txn_count, 
    avg_payment_delay_days, gst_filed (bool), supplier_payments_ontime_pct.
    """
    fake = Faker()
    np.random.seed(42)  # For reproducibility
    Faker.seed(42)
    
    data = []
    for _ in range(num_records):
        # 12-month array of revenues between 10k and 100k
        monthly_revenue = np.random.uniform(10000, 100000, 12)
        txn_count = np.random.randint(50, 500)
        avg_payment_delay_days = np.random.uniform(0, 60)
        gst_filed = np.random.choice([True, False], p=[0.8, 0.2])
        supplier_payments_ontime_pct = np.random.uniform(40, 100)
        
        data.append({
            'business_id': fake.company(),
            'monthly_revenue': json.dumps(monthly_revenue.tolist()),  # Store as string for easy CSV compat
            'txn_count': txn_count,
            'avg_payment_delay_days': avg_payment_delay_days,
            'gst_filed': gst_filed,
            'supplier_payments_ontime_pct': supplier_payments_ontime_pct
        })
        
    return pd.DataFrame(data)

# --- 2. Feature Engineering ---
def engineer_features(df):
    """
    Derives key features from raw SME data:
    - revenue_stability (std dev)
    - revenue_trend (slope)
    - txn_frequency_score
    - payment_delay_score (inverted 0–100)
    - gst_compliance_score
    """
    df = df.copy()
    
    # Safely parse monthly revenue list
    def parse_revenue(rev):
        if isinstance(rev, str):
            try:
                return json.loads(rev)
            except:
                return [0]*12
        return rev

    df['monthly_revenue_arr'] = df['monthly_revenue'].apply(parse_revenue)
    
    # Derived Feature: Revenue Stability (Standard Deviation)
    df['revenue_stability'] = df['monthly_revenue_arr'].apply(np.std)
    
    # Derived Feature: Revenue Trend (Slope over 12 months)
    def calc_trend(rev):
        x = np.arange(len(rev))
        if len(rev) > 1:
            slope, _ = np.polyfit(x, rev, 1)
            return slope
        return 0
        
    df['revenue_trend'] = df['monthly_revenue_arr'].apply(calc_trend)
    df['mean_revenue'] = df['monthly_revenue_arr'].apply(np.mean)
    
    # Derived Feature: Transaction Frequency Score (scaled to 0-100)
    max_txn = df['txn_count'].max() if df['txn_count'].max() > 0 else 1
    df['txn_frequency_score'] = (df['txn_count'] / max_txn) * 100
    
    # Derived Feature: Payment Delay Score (inverted scale 0-100)
    # Assumes 90 days delay is the max bad score (score 0), 0 delay is perfect (score 100)
    df['payment_delay_score'] = np.clip(100 - (df['avg_payment_delay_days'] * (100 / 90)), 0, 100)
    
    # Derived Feature: GST Compliance Score (binary mapping 0/100)
    df['gst_compliance_score'] = df['gst_filed'].astype(int) * 100
    
    # Fill any NaNs just in case
    df.fillna(0, inplace=True)
    return df

# --- 3. Credit Scoring model ---
@st.cache_resource
def train_and_score(df):
    """
    Uses a Random Forest conceptual model to generate a credit score (0-100).
    Uses SHAP to determine the top 3 influencing factors for each score.
    """
    features = [
        'revenue_stability', 
        'revenue_trend', 
        'txn_frequency_score', 
        'payment_delay_score', 
        'gst_compliance_score',
        'supplier_payments_ontime_pct',
        'mean_revenue'
    ]
    X = df[features]
    
    # Synthetic Target Generation (Ground truth to train the RF model)
    np.random.seed(42)
    y_raw = (
        (df['revenue_trend'] > 0).astype(int) * 20 + 
        df['txn_frequency_score'] * 0.2 + 
        df['payment_delay_score'] * 0.3 + 
        df['gst_compliance_score'] * 0.15 + 
        df['supplier_payments_ontime_pct'] * 0.15 -
        (df['revenue_stability'] / df['mean_revenue']) * 10 
        + np.random.normal(0, 5, len(df))
    )
    # Scale from 0 to 100
    y = np.clip((y_raw - y_raw.min()) / (y_raw.max() - y_raw.min()) * 100, 0, 100)
    
    # Train Random Forest Regressor
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Predict to get operational credit scores
    df['credit_score'] = model.predict(X)
    
    # SHAP explainer for interpretability
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    # Identify top 3 features for each SME
    top_factors = []
    for i in range(len(df)):
        instance_shap = np.abs(shap_values[i])
        top_indices = np.argsort(instance_shap)[-3:][::-1]
        top_features = [features[idx] for idx in top_indices]
        top_factors.append(top_features)
        
    df['top_3_factors'] = top_factors
    
    return df, explainer, shap_values, X, features

# --- 4. AI Cluster Formation ---
def get_clusters(df):
    """
    Runs K-Means clustering (k=3) on the scores to group SMEs into Risk Tiers.
    Determines collective loan eligibility based on the risk tier.
    """
    kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
    scores = df['credit_score'].values.reshape(-1, 1)
    df['cluster_label'] = kmeans.fit_predict(scores)
    
    cluster_centers = kmeans.cluster_centers_.flatten()
    sorted_idx = np.argsort(cluster_centers)
    
    # Map lowest cluster center to High Risk, highest to Low Risk
    risk_mapping = {
        sorted_idx[0]: 'High Risk',
        sorted_idx[1]: 'Medium Risk',
        sorted_idx[2]: 'Low Risk'
    }
    
    # Loan policy mapping based on cluster
    eligibility_mapping = {
        'High Risk': 'Rejected',
        'Medium Risk': 'Review',
        'Low Risk': 'Approved'
    }
    
    df['risk_cluster'] = df['cluster_label'].map(risk_mapping)
    df['loan_eligibility'] = df['risk_cluster'].map(eligibility_mapping)
    
    return df

# --- 5. Mock Blockchain Ledger ---
def generate_blockchain_ledger(df):
    """
    Generates a mock blockchain ledger showing loan approvals 
    with a timestamp and record hash.
    """
    approved_smes = df[df['loan_eligibility'] == 'Approved'].copy()
    
    ledger = []
    base_time = datetime.now() - timedelta(days=5)
    
    for idx, row in approved_smes.iterrows():
        # Randomize approval times loosely over the past 5 days
        record_time = base_time + timedelta(hours=np.random.randint(1, 100))
        record_str = f"{row['business_id']}-{row['credit_score']}-{record_time.isoformat()}"
        record_hash = hashlib.sha256(record_str.encode()).hexdigest()
        
        ledger.append({
            'Timestamp': record_time.strftime("%Y-%m-%d %H:%M:%S"),
            'SME Name': row['business_id'],
            'Credit Score': round(row['credit_score'], 1),
            'Status': 'Loan Approved',
            'Record Hash': record_hash
        })
        
    return pd.DataFrame(ledger).sort_values('Timestamp', ascending=False)

# --- Main App & Dashboard ---
def main():
    st.title("🏦 AI-Powered SME Credit Assessment Platform")
    st.markdown("A complete platform for data ingestion, feature engineering, AI score computation, and risk clustering.")
    
    # Sidebar for Data Upload
    st.sidebar.header("📁 Data Ingestion")
    data_source = st.sidebar.radio("Choose Data Source", ["Generated Sample Data", "Upload CSV"])
    
    raw_df = None
    if data_source == "Generated Sample Data":
        raw_df = generate_synthetic_data(50)
        st.sidebar.success("Loaded 50 synthetic SME records.")
    else:
        uploaded_file = st.sidebar.file_uploader("Upload SME CSV", type=['csv'])
        if uploaded_file is not None:
            raw_df = pd.read_csv(uploaded_file)
            st.sidebar.success(f"Loaded {len(raw_df)} records from CSV.")
        else:
            st.sidebar.info("Please upload a CSV file or use synthetic data.")
            
    if raw_df is not None:
        # Pipeline Execution
        df_eng = engineer_features(raw_df)
        df_scored, explainer, shap_values, X_features, feature_names = train_and_score(df_eng)
        df_clustered = get_clusters(df_scored)
        
        # Dashboard: Top Level Portfolio Metrics
        st.header("📊 Portfolio Overview")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total SMEs Analyzed", len(df_clustered))
        col2.metric("Low Risk (Approved)", len(df_clustered[df_clustered['risk_cluster'] == 'Low Risk']))
        col3.metric("Medium Risk (Review)", len(df_clustered[df_clustered['risk_cluster'] == 'Medium Risk']))
        col4.metric("High Risk (Rejected)", len(df_clustered[df_clustered['risk_cluster'] == 'High Risk']))
        
        st.markdown("---")
        
        # Dashboard: Main Visualizations
        col_plot1, col_plot2 = st.columns(2)
        
        with col_plot1:
            st.subheader("Risk Clusters Distribution")
            # Plotly scatter plot of AI Cluster Formations
            fig_scatter = px.scatter(
                df_clustered, 
                x='credit_score', 
                y='mean_revenue', 
                color='risk_cluster',
                color_discrete_map={
                    'High Risk': '#ff4b4b',
                    'Medium Risk': '#ffa421',
                    'Low Risk': '#00c04b'
                },
                hover_data=['business_id', 'loan_eligibility'],
                title="SME Distribution by Risk Profile and Credit Score",
                labels={'credit_score': 'AI Credit Score', 'mean_revenue': 'Avg Monthly Revenue ($)'}
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
            
        with col_plot2:
            st.subheader("Global Feature Importance (SHAP)")
            # Standard SHAP bar summary plot mapped inside matplotlib
            fig, ax = plt.subplots(figsize=(8, 5))
            shap.summary_plot(shap_values, X_features, plot_type="bar", show=False, color="#1f77b4")
            st.pyplot(fig)
            
        st.markdown("---")
        
        # Dashboard: Individual SME Profile Drilldown
        st.header("🔍 Individual SME Credit Profiles")
        selected_sme = st.selectbox("Select SME to view detailed scorecard:", df_clustered['business_id'].tolist())
        
        sme_data = df_clustered[df_clustered['business_id'] == selected_sme].iloc[0]
        
        # Individual Scorecard Layout
        score_col1, score_col2, score_col3 = st.columns([1, 1, 2])
        
        with score_col1:
            # Credit score card per SME
            score = sme_data['credit_score']
            st.metric(label="Credit Score", value=f"{score:.1f}/100")
            
        with score_col2:
            # Cluster assignment badge
            risk = sme_data['risk_cluster']
            color = "#00c04b" if risk == "Low Risk" else "#ffa421" if risk == "Medium Risk" else "#ff4b4b"
            st.markdown(f"**Risk Profile Badge**<br><span style='color:{color}; font-size:24px; font-weight:bold;'>{risk}</span>", unsafe_allow_html=True)
            
        with score_col3:
            # Loan eligibility output
            eligibility = sme_data['loan_eligibility']
            bg_color = "#d4edda" if eligibility == "Approved" else "#fff3cd" if eligibility == "Review" else "#f8d7da"
            text_color = "#155724" if eligibility == "Approved" else "#856404" if eligibility == "Review" else "#721c24"
            st.markdown(f"""
            <div style="background-color: {bg_color}; color: {text_color}; padding: 15px; border-radius: 5px; text-align: center; border: 1px solid {text_color}40;">
                <h4 style="margin:0; padding:0;">Loan Eligibility Result</h4>
                <h2 style="margin:5px 0 0 0; padding:0;">{eligibility.upper()}</h2>
            </div>
            """, unsafe_allow_html=True)
            
        st.write("")
        st.write("#### Top 3 Influencing Factors")
        st.write("Based on SHAP modeling, these specific factors had the highest impact on this SME's credit score:")
        for i, factor in enumerate(sme_data['top_3_factors']):
            factor_display = factor.title().replace('_', ' ')
            value = sme_data[factor]
            st.markdown(f"**{i+1}. {factor_display}**: `{value:.2f}`")
            
        st.markdown("---")
        
        # Dashboard: Blockchain Sub-ledger Mapping
        st.header("🔗 Immutable Sub-ledger (Mock)")
        st.markdown("Simulated blockchain node table showing all officially approved loans structurally mapped to an immutable hash state.")
        ledger_df = generate_blockchain_ledger(df_clustered)
        if len(ledger_df) > 0:
            st.dataframe(ledger_df, use_container_width=True, hide_index=True)
        else:
            st.info("No approved loans are currently confirmed to record on the ledger.")

if __name__ == "__main__":
    main()
