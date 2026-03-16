import pandas as pd
import numpy as np
import networkx as nx
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import shap
import warnings
import uuid

# Ignore warnings for clean pipeline logs
warnings.filterwarnings('ignore')

# ML Assessment Simulation Logic
# Step 2: Feature Engineering (Pandas / NumPy)
def engineer_features_vectorized(data: dict) -> pd.DataFrame:
    df = pd.DataFrame([data])
    
    # Derivations running on Pandas and Numpy scale
    revenue_arr = np.array(df['monthly_revenues'].iloc[0])
    
    df['revenue_stability'] = np.std(revenue_arr)
    df['revenue_trend'] = np.polyfit(np.arange(len(revenue_arr)), revenue_arr, 1)[0] if len(revenue_arr) > 1 else 0
    df['mean_revenue'] = np.mean(revenue_arr)
    
    df['txn_frequency_score'] = min(df['txn_count'].values[0] / 500, 1) * 100
    df['payment_delay_score'] = max(100 - (df['avg_payment_delay_days'].values[0] * (100 / 90)), 0)
    df['gst_compliance_score'] = df['gst_filed'].astype(int) * 100
    
    # Fill Nans (Apache Spark logic scaled down)
    df.fillna(0, inplace=True)
    return df

# Step 3: XGBoost ML Assessment + SHAP Explanation
def ml_credit_assessment(df: pd.DataFrame):
    features = [
        'revenue_stability', 'revenue_trend', 'txn_frequency_score', 
        'payment_delay_score', 'gst_compliance_score', 'supplier_payments_ontime_pct',
        'mean_revenue'
    ]
    X = df[features]
    
    # Train mock XGBoost Regressor (or lightgbm)
    X_synthetic = pd.DataFrame(np.random.rand(100, 7) * 100, columns=features)
    y_synthetic = np.random.rand(100) * 100
    
    model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=50)
    model.fit(X_synthetic, y_synthetic)
    
    # Assessment
    credit_score = float(model.predict(X)[0])
    
    # SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    top_indices = np.argsort(np.abs(shap_values[0]))[-3:][::-1]
    top_factors = [(features[idx], float(shap_values[0][idx])) for idx in top_indices]
    
    return min(max(credit_score, 0), 100), top_factors

# Step 4: AI Cluster Formation & Knowledge Graph (NetworkX/Neo4j concept)
def calculate_graph_cluster(business_id: str, credit_score: float):
    # Simulated NetworkX mapping - supplier-customer networks
    G = nx.Graph()
    G.add_edge(business_id, "Supplier_A", weight=0.8)
    G.add_edge(business_id, "Vendor_B", weight=0.5)
    
    # Simulated Scikit-learn K-Means across graph relationships
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    mock_population = np.random.rand(50, 1) * 100
    kmeans.fit(mock_population)
    
    cluster_label = int(kmeans.predict([[credit_score]])[0])
    risk_tiers = {0: "High Risk", 1: "Medium Risk", 2: "Low Risk"}
    
    return risk_tiers.get(cluster_label, "Unknown")


# Step 5: Hyperledger/Solidity Ledger Record
def mock_ledger_transaction(business_id, risk_tier, score):
    # This represents the Ethereum Smart Contract execution logic
    status = "Rejected" if risk_tier == "High Risk" else "Review" if risk_tier == "Medium Risk" else "Approved"
    tx_hash = str(uuid.uuid4().hex)
    return status, tx_hash


def run_end_to_end_assessment(data_dict: dict):
    # Step 2: FE
    engineered_df = engineer_features_vectorized(data_dict)
    
    # Step 3: ML + XAI
    score, top_factors = ml_credit_assessment(engineered_df)
    
    # Step 4: AI Clustering over DB
    risk_tier = calculate_graph_cluster(data_dict['business_id'], score)
    
    # Step 5: Blockchain Smart Contract State changes
    loan_status, tx_hash = mock_ledger_transaction(data_dict['business_id'], risk_tier, score)
    
    return {
        "business_id": data_dict['business_id'],
        "credit_score": round(score, 2),
        "risk_tier": risk_tier,
        "loan_status": loan_status,
        "blockchain_tx_hash": tx_hash,
        "shap_explanations": top_factors
    }
