# === Enhanced Telecom Churn Dashboard (SVM-only) with Improved XAI Explanations ===
# Save as enhanced_svm_dashboard_final.py then run:
#   streamlit run enhanced_svm_dashboard_final.py

import os
import json
import pickle
from typing import Optional, Dict, List, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    precision_recall_curve
)


# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Enhanced Churn Dashboard – SVM", page_icon="📊", layout="wide")

# Custom CSS for better styling
st.markdown("""
<style>
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-box {
        background-color: #d1f2eb;
        border: 1px solid #a7e6d7;
        border-radius: 0.375rem;
        padding: 0.75rem;
        margin: 1rem 0;
    }
    .plot-section {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border: 1px solid #dee2e6;
    }
    .ai-explanation {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .ai-explanation h3 {
        color: white;
        margin: 0;
        text-align: center;
    }
    .ai-content {
        background-color: #f8f9fa;
        border: 2px solid #667eea;
        border-top: none;
        border-radius: 0 0 10px 10px;
        padding: 1.5rem;
        font-size: 0.95em;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Enhanced XAI Explanation Functions
# -----------------------------
def explain_shap_summary(shap_values, feature_names, top_n=5):
    """Generate enhanced natural language explanation for SHAP summary plot"""
    
    # Calculate mean absolute SHAP values for feature importance
    if isinstance(shap_values, list):
        mean_abs_shap = np.mean(np.abs(shap_values[0]), axis=0)
    else:
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': mean_abs_shap
    }).sort_values('importance', ascending=False)
    
    top_features = feature_importance.head(top_n)
    
    # Create feature categories for better insights
    payment_features = [f for f in top_features['feature'] if 'payment' in f.lower()]
    contract_features = [f for f in top_features['feature'] if 'contract' in f.lower()]
    service_features = [f for f in top_features['feature'] if any(s in f.lower() for s in ['tech', 'security', 'backup', 'streaming'])]
    
    explanation = f"""
### 🎯 **Global Model Insights - Top {top_n} Churn Drivers**

**Feature Ranking by Business Impact:**
"""
    
    for i, (_, row) in enumerate(top_features.iterrows(), 1):
        feature = row['feature']
        importance = row['importance']
        # Clean up feature name
        clean_name = feature.replace('_', ' ').replace('(automatic)', '').title()
        
        # Add business context
        if 'payment' in feature.lower():
            context = "💳 Payment Behavior"
        elif 'contract' in feature.lower():
            context = "📝 Contract Terms"
        elif any(s in feature.lower() for s in ['tech', 'security', 'backup']):
            context = "🛡️ Service Add-ons"
        elif 'dependents' in feature.lower():
            context = "👨‍👩‍👧‍👦 Customer Profile"
        else:
            context = "📊 Customer Attribute"
        
        explanation += f"\n• **#{i}** {clean_name} ⟨ {context} ⟩ Impact: {importance:.3f}"
    
    if len(top_features) >= 2:
        ratio = top_features.iloc[0]['importance'] / top_features.iloc[1]['importance']
        top_feature_clean = top_features.iloc[0]['feature'].replace('_', ' ').title()
        explanation += f"""

---
### 📊 **Key Statistical Insights**

• **Dominant Factor:** {top_feature_clean} is **{ratio:.1f}x** more influential than the second-ranked feature

• **Feature Distribution:** {len(payment_features)} payment-related • {len(contract_features)} contract-related • {len(service_features)} service-related features in top {top_n}

• **Model Behavior:** These features collectively drive the majority of churn predictions
"""
    
    explanation += f"""

---
### 💡 **Strategic Business Recommendations**

**🎯Immediate Actions (Next 30 Days):**

• Set up automated alerts for customers showing risk patterns in top 3 features

• Create targeted retention campaigns for high-risk feature combinations

• Review pricing strategy for payment methods showing high churn correlation


**🎯Medium-term Strategy (3-6 Months):**

• A/B test interventions specifically targeting the #1 factor: {top_features.iloc[0]['feature'].replace('_', ' ').title()}

• Develop customer journey improvements around contract and payment experiences

• Implement predictive scoring based on these key features


**🎯Long-term Optimization (6+ Months):**

• Product development focused on reducing friction in top churn drivers

• Competitive analysis of how industry handles these risk factors

• Customer feedback programs targeting these specific pain points
"""
    
    return explanation

def explain_shap_waterfall(shap_values, feature_values, feature_names, base_value, prediction):
    """Generate enhanced explanation for SHAP waterfall plot"""
    
    # Get feature contributions
    contributions = pd.DataFrame({
        'feature': feature_names,
        'shap_value': shap_values,
        'feature_value': feature_values
    })
    
    # Sort by absolute contribution
    contributions['abs_shap'] = abs(contributions['shap_value'])
    contributions = contributions.sort_values('abs_shap', ascending=False)
    
    # Separate positive and negative contributions
    positive_contrib = contributions[contributions['shap_value'] > 0].head(3)
    negative_contrib = contributions[contributions['shap_value'] < 0].head(3)
    
    # Risk assessment
    risk_level = "🚨 HIGH" if prediction > 0.7 else "⚠️ MEDIUM" if prediction > 0.3 else "✅ LOW"
    confidence = "Very High" if prediction > 0.8 or prediction < 0.2 else "High" if prediction > 0.6 or prediction < 0.4 else "Moderate"
    
    explanation = f"""
### 🎯 **Individual Customer Risk Profile**

• **Risk Level:** {risk_level}

---
### 📈 **Risk Factors (Pushing Toward Churn)**
"""
    
    if len(positive_contrib) > 0:
        for i, (_, row) in enumerate(positive_contrib.iterrows(), 1):
            feature_clean = row['feature'].replace('_', ' ').title()
            value_display = f"{row['feature_value']:.2f}" if isinstance(row['feature_value'], (int, float)) and row['feature_value'] != int(row['feature_value']) else f"{int(row['feature_value'])}"
            
            # Add interpretation based on feature type
            interpretation = ""
            if 'payment' in row['feature'].lower() and 'credit' in row['feature'].lower():
                interpretation = " ➤ Credit card payments often indicate convenience-seeking customers who may easily switch"
            elif 'contract' in row['feature'].lower() and 'one year' in row['feature'].lower():
                interpretation = " ➤ Short-term contracts provide less commitment barrier"
            elif 'dependents' in row['feature'].lower() and row['feature_value'] == 0:
                interpretation = " ➤ Single customers have fewer switching barriers"
            
            explanation += f"\n• **{feature_clean}:** +{row['shap_value']:.3f} impact (Value: {value_display}){interpretation}\n"
    else:
        explanation += "\n• ✅ **No significant risk factors identified** - This is unusual and suggests strong customer loyalty\n"
    
    explanation += "\n### 📉 **Protective Factors (Supporting Retention)**\n"
    
    if len(negative_contrib) > 0:
        for i, (_, row) in enumerate(negative_contrib.iterrows(), 1):
            feature_clean = row['feature'].replace('_', ' ').title()
            value_display = f"{row['feature_value']:.2f}" if isinstance(row['feature_value'], (int, float)) and row['feature_value'] != int(row['feature_value']) else f"{int(row['feature_value'])}"
            
            # Add interpretation
            interpretation = ""
            if 'dependents' in row['feature'].lower() and row['feature_value'] > 0:
                interpretation = " ➤ Family customers have higher switching costs"
            elif 'tenure' in row['feature'].lower():
                interpretation = " ➤ Long-term customers show established loyalty"
            elif 'electronic' in row['feature'].lower():
                interpretation = " ➤ Digital payment preferences suggest tech-savvy, engaged customers"
            
            explanation += f"\n• **{feature_clean}:** {row['shap_value']:.3f} impact (Value: {value_display}){interpretation}\n"
    else:
        explanation += "\n• ⚠️ **Limited protective factors** - Customer lacks strong retention anchors\n"
    
    # Personalized action plan
    explanation += f"""
---
### 🎯 **Recommended Actions for This Customer**
"""
    
    if prediction > 0.7:
        explanation += f"""
**🚨 URGENT - Execute Within 24-48 Hours:**

• **Personal outreach:** Senior customer success manager contact

• **Retention offer:** Customized based on top risk factor ({positive_contrib.iloc[0]['feature'].replace('_', ' ').title() if len(positive_contrib) > 0 else 'payment preferences'})

• **Issue resolution:** Proactively address potential service problems

• **Executive escalation:** Flag for management review

**📞 Conversation Script:**
"We've noticed some changes in your account and want to ensure you're getting maximum value from our services..."
"""
    elif prediction > 0.3:
        explanation += f"""
**⚠️ PROACTIVE - Execute Within 1-2 Weeks:**

• **Check-in survey:** "How satisfied are you with your current plan?"

• **Usage analysis:** Review patterns for optimization opportunities

• **Targeted offers:** Test retention incentives

• **Relationship building:** Assign dedicated customer success contact

**🎯 Focus Area:** {positive_contrib.iloc[0]['feature'].replace('_', ' ').title() if len(positive_contrib) > 0 else 'Customer engagement'}
"""
    else:
        explanation += f"""
**✅ MAINTAIN - Standard Engagement:**

• **Upselling opportunity:** Customer shows loyalty indicators

• **Referral potential:** Satisfied customers are great advocates

• **Service enhancement:** Continue delivering excellent experience

• **Loyalty rewards:** Consider exclusive offers for long-term customers

**💡 Leverage:** {negative_contrib.iloc[0]['feature'].replace('_', ' ').title() if len(negative_contrib) > 0 else 'Customer satisfaction'}
"""
    
    return explanation

def explain_lime_plot(lime_explanation, prediction_proba, threshold=0.5):
    """Generate enhanced explanation for LIME local explanation"""
    
    # Extract feature contributions from LIME
    explanation_list = lime_explanation.as_list(label=1)  # For churn class
    
    # Sort by absolute contribution
    explanation_list.sort(key=lambda x: abs(x[1]), reverse=True)
    
    churn_factors = [(feat, score) for feat, score in explanation_list if score > 0]
    retention_factors = [(feat, score) for feat, score in explanation_list if score < 0]
    
    explanation = f"""
### 🔍 **LIME Local Analysis - Customer-Specific Insights**

• **Individual Assessment:** {'🔴 WILL CHURN' if prediction_proba >= threshold else '🟢 WILL STAY'}

• **Analysis Method:** Local neighborhood interpretation around this specific customer

---
### 🔴 **Churn-Driving Factors (Local Impact)**
"""
    
    if churn_factors:
        for i, (feature, score) in enumerate(churn_factors[:3], 1):
            # Clean and contextualize feature descriptions
            feature_clean = feature.replace('<=', '≤').replace('>', '>').replace('=', ' = ')
            explanation += f"\n• {feature_clean} ⟨ Local Impact: +{score:.3f} toward churn ⟩"
            
            # Add business context
            if 'contract' in feature.lower():
                explanation += "\n  📝 Contract terms significantly influence this customer's retention\n"
            elif 'payment' in feature.lower():
                explanation += "\n  💳 Payment method creates friction in customer experience\n"
            elif 'tenure' in feature.lower():
                explanation += "\n  📅 Customer lifecycle stage affects loyalty patterns\n"
            else:
                explanation += "\n"
    else:
        explanation += "\n• ✅ **No significant local churn drivers identified**\n"
    
    explanation += "\n### 🟢 **Retention-Supporting Factors (Local Impact)**\n"
    
    if retention_factors:
        for i, (feature, score) in enumerate(retention_factors[:3], 1):
            feature_clean = feature.replace('<=', '≤').replace('>', '>').replace('=', ' = ')
            explanation += f"\n• {feature_clean} ⟨ Local Impact: {score:.3f} toward retention ⟩"
            
            if 'dependents' in feature.lower():
                explanation += "\n  👨‍👩‍👧‍👦 Family status creates natural retention barriers\n"
            elif 'tenure' in feature.lower():
                explanation += "\n  🏆 Established relationship builds switching costs\n"
            elif 'electronic' in feature.lower():
                explanation += "\n  💻 Digital engagement indicates active customer relationship\n"
            else:
                explanation += "\n"
    else:
        explanation += "\n• ⚠️ **Limited retention anchors in local analysis**\n"
    
    explanation += f"""

---
### 🎯 **Next Steps for This Customer:**

1. **Validate locally:** Confirm these factors through direct customer feedback

2. **Test interventions:** A/B test targeted approaches based on local insights

3. **Monitor changes:** Track how local factors evolve over time

4. **Scale learnings:** Apply successful local strategies to similar customer segments
"""
    
    return explanation

def create_shap_dependence_plot(shap_values, X, feature1, feature2=None):
    """Create SHAP dependence plot for feature interactions"""
    
    if isinstance(shap_values, list):
        shap_vals = shap_values[0]
    else:
        shap_vals = shap_values
    
    # Ensure dimensions match - use only the rows that have SHAP values
    n_shap_rows = shap_vals.shape[0]
    X_subset = X.iloc[:n_shap_rows]
    
    # Find feature indices
    feature1_idx = X.columns.get_loc(feature1) if feature1 in X.columns else 0
    feature2_idx = X.columns.get_loc(feature2) if feature2 and feature2 in X.columns else None
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    try:
        import shap
        if feature2_idx is not None:
            shap.dependence_plot(
                feature1_idx, 
                shap_vals, 
                X_subset.values, 
                feature_names=X.columns.tolist(),
                interaction_index=feature2_idx,
                ax=ax,
                show=False
            )
            title = f"SHAP Dependence: {feature1} vs {feature2}"
        else:
            shap.dependence_plot(
                feature1_idx, 
                shap_vals, 
                X_subset.values, 
                feature_names=X.columns.tolist(),
                ax=ax,
                show=False
            )
            title = f"SHAP Dependence: {feature1}"
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        return fig
    except Exception as e:
        st.error(f"Error creating dependence plot: {str(e)}")
        return None

def display_ai_explanation(explanation_text, title="AI Analysis"):
    """Display explanation with enhanced formatting"""
    
    st.markdown(f"""
    <div style='
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px 10px 0 0;
        margin-top: 1rem;
    '>
        <h3 style='color: white; margin: 0; text-align: center;'>🤖 {title}</h3>
    </div>
    <div style='
        background-color: #f8f9fa;
        border: 2px solid #667eea;
        border-top: none;
        border-radius: 0 0 10px 10px;
        padding: 1.5rem;
        font-size: 0.95em;
        line-height: 1.6;
    '>
    """, unsafe_allow_html=True)
    
    st.markdown(explanation_text)
    
    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# Paths (relative to project root)
# -----------------------------
DEFAULT_MODEL_DIRS = [
    "./models/svm",          # your current structure
    "./artifacts",           # optional fallback
    "."                      # last resort
]

# -----------------------------
# Debugging Functions
# -----------------------------
def find_optimal_threshold(y_true, y_probs):
    """Find threshold that balances precision and recall"""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
    
    return optimal_threshold, f1_scores[optimal_idx]

def check_feature_coverage(uploaded_df, expected_features):
    """Check which important features are missing and which have mostly zeros"""
    missing = [f for f in expected_features if f not in uploaded_df.columns]
    present = [f for f in expected_features if f in uploaded_df.columns]
    
    zeros_count = {}
    for feat in present[:20]:
        if feat in uploaded_df.columns:
            zeros_count[feat] = (uploaded_df[feat] == 0).sum() / len(uploaded_df)
    
    return missing, zeros_count, present

def diagnose_predictions(probs, threshold=0.5):
    """Generate diagnostic information about prediction distribution"""
    diagnostic_info = {
        'mean': np.mean(probs),
        'std': np.std(probs),
        'min': np.min(probs),
        'max': np.max(probs),
        'median': np.median(probs),
        'pct_above_threshold': (probs >= threshold).mean(),
        'q25': np.percentile(probs, 25),
        'q75': np.percentile(probs, 75)
    }
    
    issues = []
    if diagnostic_info['std'] < 0.05:
        issues.append("⚠️ Very low variance - model might be outputting similar probabilities for all samples")
    if diagnostic_info['mean'] > 0.8:
        issues.append("🚨 Mean probability very high - model is biased toward predicting churn")
    if diagnostic_info['mean'] < 0.2:
        issues.append("🚨 Mean probability very low - model is biased toward predicting retention")
    if diagnostic_info['pct_above_threshold'] > 0.9:
        issues.append(f"⚠️ {diagnostic_info['pct_above_threshold']*100:.1f}% predicted as churners - threshold may be too low")
    
    return diagnostic_info, issues


# -----------------------------
# Utilities
# -----------------------------
@st.cache_resource(show_spinner=False)
def _load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)

@st.cache_resource(show_spinner=False)
def load_svm_artifacts(dir_hint: Optional[str] = None):
    """Return (model, scaler, feature_list, threshold, used_dir, is_pipeline)."""
    candidates = [dir_hint] + DEFAULT_MODEL_DIRS if dir_hint else DEFAULT_MODEL_DIRS
    model = scaler = None
    features: Optional[List[str]] = None
    threshold = 0.5
    used = None
    is_pipeline = False

    for d in candidates:
        if not d or not os.path.isdir(d):
            continue
        m = os.path.join(d, "svm_model.pkl")
        s = os.path.join(d, "scaler.pkl")
        f1 = os.path.join(d, "feature_names.pkl")
        f2 = os.path.join(d, "feature_list.json")
        t = os.path.join(d, "svm_threshold.txt")

        if os.path.exists(m):
            model = _load_pickle(m)
            # Check if model is a pipeline
            if hasattr(model, 'named_steps'):
                is_pipeline = True
                
        if os.path.exists(s):
            scaler = _load_pickle(s)
        if os.path.exists(f1):
            features = _load_pickle(f1)
            if isinstance(features, dict) and "feature_names" in features:
                features = features["feature_names"]
        elif os.path.exists(f2):
            with open(f2, "r", encoding="utf-8") as fh:
                features = json.load(fh)

        if os.path.exists(t):
            try:
                with open(t, "r", encoding="utf-8") as fh:
                    threshold = float(fh.read().strip())
            except Exception:
                pass

        if model is not None or scaler is not None or features is not None:
            used = d
            break

    return model, scaler, features, threshold, used, is_pipeline

def ensure_feature_order(df: pd.DataFrame, feature_list: Optional[List[str]]) -> pd.DataFrame:
    """Add any missing feature columns (fill with 0) and order to match training."""
    if feature_list:
        for col in feature_list:
            if col not in df.columns:
                df[col] = 0
        df = df[feature_list]
    return df

def safe_predict_proba_fixed(model, X: np.ndarray, is_pipeline: bool = False) -> Tuple[np.ndarray, str]:
    """Fixed version with better SVM and Pipeline handling"""
    
    # For pipeline models, directly use predict_proba
    if is_pipeline:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)
            if probs.ndim == 2 and probs.shape[1] == 2:
                return probs[:, 1], "pipeline.predict_proba"
        
        # Fallback for pipelines without predict_proba
        if hasattr(model, "decision_function"):
            decisions = model.decision_function(X)
            probs = 1 / (1 + np.exp(-decisions))
            return np.asarray(probs).ravel(), "pipeline.decision_function→sigmoid"
    
    # For standalone models
    else:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)
            if probs.ndim == 2 and probs.shape[1] == 2:
                return probs[:, 1], "predict_proba"
        
        if hasattr(model, "decision_function"):
            decisions = model.decision_function(X)
            
            if decisions.min() > -10 and decisions.max() < 10:
                probs = 1 / (1 + np.exp(-decisions))
            else:
                decisions_norm = (decisions - decisions.mean()) / (decisions.std() + 1e-10)
                probs = 1 / (1 + np.exp(-decisions_norm))
            
            return np.asarray(probs).ravel(), "decision_function→calibrated"
    
    # Fallback
    return model.predict(X).astype(float), "predict (fallback)"

def kpi_card(title: str, value, suffix: str = ""):
    st.markdown(f"**{title}**")
    st.markdown(f"<h2 style='margin-top:-10px'>{value}{suffix}</h2>", unsafe_allow_html=True)

def create_gauge_chart(value: float, title: str) -> go.Figure:
    """Create a professional gauge chart"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': title},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 30], 'color': "lightgray"},
                {'range': [30, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    fig.update_layout(height=300)
    return fig

def kpi_card(title: str, value, suffix: str = ""):
    st.markdown(f"**{title}**")
    st.markdown(f"<h2 style='margin-top:-10px'>{value}{suffix}</h2>", unsafe_allow_html=True)

def detect_scaled(series: pd.Series) -> bool:
    """Heuristic: looks standardized if mean≈0, std≈1 and values mostly within ±4."""
    if series.empty:
        return False
    s = series.dropna().astype(float)
    if s.abs().max() < 0.0001:  # all zeros
        return False
    mu, sd = float(s.mean()), float(s.std(ddof=0))
    within = (s.between(-4, 4)).mean() if sd > 0 else 0
    return abs(mu) < 0.5 and 0.5 < sd < 1.5 and within > 0.95

def split_onehot_families(features: List[str]) -> Dict[str, List[str]]:
    """
    Group one-hot columns by their base name before the first underscore.
    Example: "Contract_Month-to-month" -> base "Contract".
    """
    families: Dict[str, List[str]] = {}
    for c in features:
        if "_" in c:
            base = c.split("_", 1)[0]
            families.setdefault(base, []).append(c)
    # Keep deterministic order
    for k in families:
        families[k] = sorted(families[k])
    return families

def infer_numerics(features: List[str]) -> List[str]:
    keys = ["tenure", "charge", "monthly", "total", "gb", "download", "age", "dependents", "referral", "service count"]
    return [c for c in features if any(k in c.lower() for k in keys) and "_" not in c]

def filter_features(feats: List[str], use_reduced: bool, skip_engineered: bool) -> List[str]:
    f = list(feats)
    if skip_engineered:
        f = [c for c in f if not any(tok in c.lower() for tok in ["group_", "bin_", "bucket", "band_"])]
    if use_reduced:
        keep_keys = [
            "tenure", "monthly charge", "total charge", "contract", "internet",
            "payment", "paperless", "tech support", "online security", "online backup",
            "device protection", "streaming tv", "streaming movies", "service count"
        ]
        f = [c for c in f if any(k in c.lower() for k in keep_keys)]
    return f

def create_gauge_chart(value: float, title: str) -> go.Figure:
    """Create a professional gauge chart"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': title},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 30], 'color': "lightgray"},
                {'range': [30, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    fig.update_layout(height=300)
    return fig

def get_column_type(series: pd.Series) -> str:
    """Determine if a column is numeric, categorical, or binary"""
    series_clean = pd.to_numeric(series, errors='coerce').dropna()
    unique_values = series_clean.nunique()
    
    if unique_values <= 2:
        return "binary"
    elif unique_values <= 10 or series.dtype == 'object':
        return "categorical"
    else:
        return "numeric"

def create_custom_plot(df: pd.DataFrame, plot_type: str, x_col: str = None, y_col: str = None, 
                      color_col: str = None, facet_col: str = None, title: str = ""):
    """Create custom plots based on user selection"""
    
    try:
        # Create a copy for processing
        df_plot = df.copy()
        
        # Improve churn column labels for better legends
        if color_col and color_col.lower() in ['churn', 'churn value', 'target']:
            df_plot[color_col] = df_plot[color_col].map({0: 'Retained', 1: 'Churned'})
            color_discrete_map = {'Retained': '#2E8B57', 'Churned': '#DC143C'}
        else:
            color_discrete_map = None
        
        if plot_type == "Histogram":
            if x_col:
                fig = px.histogram(df_plot, x=x_col, color=color_col, facet_col=facet_col, 
                                 title=title or f"Distribution of {x_col}",
                                 color_discrete_map=color_discrete_map)
        
        elif plot_type == "Box Plot":
            if x_col and y_col:
                fig = px.box(df_plot, x=x_col, y=y_col, color=color_col, facet_col=facet_col,
                           title=title or f"{y_col} by {x_col}",
                           color_discrete_map=color_discrete_map)
            elif y_col:
                fig = px.box(df_plot, y=y_col, color=color_col, facet_col=facet_col,
                           title=title or f"Distribution of {y_col}",
                           color_discrete_map=color_discrete_map)
        
        elif plot_type == "Scatter Plot":
            if x_col and y_col:
                fig = px.scatter(df_plot, x=x_col, y=y_col, color=color_col, facet_col=facet_col,
                               title=title or f"{y_col} vs {x_col}",
                               color_discrete_map=color_discrete_map)
        
        elif plot_type == "Bar Chart":
            if x_col and y_col:
                # Aggregate data if both x and y are specified
                agg_df = df_plot.groupby(x_col)[y_col].mean().reset_index()
                fig = px.bar(agg_df, x=x_col, y=y_col, 
                           title=title or f"Average {y_col} by {x_col}")
            elif x_col:
                if color_col:
                    # Stacked bar chart when color is specified
                    fig = px.histogram(df_plot, x=x_col, color=color_col, facet_col=facet_col,
                                     title=title or f"Count of {x_col}",
                                     color_discrete_map=color_discrete_map)
                else:
                    value_counts = df_plot[x_col].value_counts().reset_index()
                    value_counts.columns = [x_col, 'count']
                    fig = px.bar(value_counts, x=x_col, y='count',
                               title=title or f"Count of {x_col}")
        
        elif plot_type == "Line Chart":
            if x_col and y_col:
                if color_col:
                    # Group by color column for multiple lines
                    fig = px.line(df_plot, x=x_col, y=y_col, color=color_col, facet_col=facet_col,
                                title=title or f"{y_col} over {x_col}",
                                color_discrete_map=color_discrete_map)
                else:
                    # Aggregate data for single line
                    agg_df = df_plot.groupby(x_col)[y_col].mean().reset_index()
                    fig = px.line(agg_df, x=x_col, y=y_col,
                                title=title or f"Average {y_col} over {x_col}")
        
        elif plot_type == "Violin Plot":
            if x_col and y_col:
                fig = px.violin(df_plot, x=x_col, y=y_col, color=color_col, facet_col=facet_col,
                              title=title or f"{y_col} by {x_col}",
                              color_discrete_map=color_discrete_map)
            elif y_col:
                fig = px.violin(df_plot, y=y_col, color=color_col, facet_col=facet_col,
                              title=title or f"Distribution of {y_col}",
                              color_discrete_map=color_discrete_map)
        
        elif plot_type == "Heatmap":
            # Select numeric columns for correlation heatmap
            numeric_cols = df_plot.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) >= 2:
                corr_matrix = df_plot[numeric_cols].corr()
                fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                              title=title or "Correlation Heatmap",
                              color_continuous_scale='RdBu_r')
        
        elif plot_type == "Pie Chart":
            if x_col:
                # Handle churn column labeling for pie charts
                if x_col.lower() in ['churn', 'churn value', 'target']:
                    value_counts = df_plot[x_col].map({0: 'Retained', 1: 'Churned'}).value_counts()
                    fig = px.pie(values=value_counts.values, names=value_counts.index,
                               title=title or f"Distribution of {x_col}",
                               color=value_counts.index,
                               color_discrete_map={'Retained': '#2E8B57', 'Churned': '#DC143C'})
                else:
                    value_counts = df_plot[x_col].value_counts()
                    fig = px.pie(values=value_counts.values, names=value_counts.index,
                               title=title or f"Distribution of {x_col}")
        
        else:
            fig = None
        
        # Enhance plot appearance
        if fig:
            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(size=12),
                title=dict(font=dict(size=16, color='#333333')),
                xaxis=dict(title=dict(font=dict(size=14))),
                yaxis=dict(title=dict(font=dict(size=14)))
            )
        
        return fig
    
    except Exception as e:
        st.error(f"Error creating plot: {str(e)}")
        return None

# -----------------------------
# Sidebar – Artifact loader (read-only)
# -----------------------------
with st.sidebar:
    st.header("⚙️ SVM Artifacts")
    hint = st.text_input("Artifacts folder", value="./models/svm", help="Where svm_model.pkl, scaler.pkl, feature_names.pkl live")
    model, scaler, feature_list, threshold_file_val, used_dir, is_pipeline = load_svm_artifacts(hint)

    st.markdown("**Decision threshold**")
    threshold = st.number_input(
        "Probability cut‑off for class=1 (Churn)",
        value=float(threshold_file_val), min_value=0.0, max_value=1.0, step=0.01,
        help="Loaded from svm_threshold.txt if available; you can override here."
    )

    st.caption("Loaded from: {}".format(used_dir if used_dir else "—"))
    
    # Status display
    if used_dir:
        st.success("✅ Artifacts loaded successfully")
        if is_pipeline:
            st.info("📦 Pipeline model detected - scaling handled internally")
    else:
        st.error("❌ No artifacts found")
    
    st.write({
        "model": type(model).__name__ if model else None,
        "scaler": type(scaler).__name__ if scaler else None,
        "n_features": len(feature_list) if feature_list else None,
        "threshold": threshold,
        "is_pipeline": is_pipeline
    })
    
    # Debug options
    st.markdown("---")
    st.markdown("**🔧 Debug Options**")
    show_debug = st.checkbox("Show diagnostic info", value=True)


# -----------------------------
# Tabs
# -----------------------------
TAB_OVERVIEW, TAB_DASH, TAB_PRED, TAB_EVAL, TAB_EXPLAIN = st.tabs([
    "Overview", "Data Analytics", "Churn Prediction", "Model Performance", "Explainability"
])

# -----------------------------
# Overview
# -----------------------------
with TAB_OVERVIEW:
    st.title("Enhanced Telecom Churn – SVM Dashboard ")
    
    # KPI cards
    c1, c2, c3, c4 = st.columns(4)
    with c1: 
        artifacts_count = sum(x is not None for x in [model, scaler, feature_list])
        kpi_card("Artifacts Present", f"{artifacts_count}/3")
    with c2: 
        kpi_card("Model Status", "Ready" if model else "Missing")
    with c3: 
        kpi_card("Scaler Status", "Ready" if scaler else "Missing")
    with c4: 
        kpi_card("Features", len(feature_list) if feature_list else 0)
    
    
    # Quick start guide
    with st.expander("🚀 Quick Start Guide", expanded=True):
        st.markdown("""
        ### Getting Started:
        1. **Check Sidebar**: Ensure all SVM artifacts are loaded
        2. **Upload Data**: Go to 'Data Analytics' tab to explore your dataset
        3. **Make Predictions**: Use 'Churn Prediction' tab for single or batch predictions
        4. **Evaluate Performance**: Check 'Model Performance' for detailed metrics
        5. **Understand Model**: Use 'Explainability' for SHAP and LIME analysis with enhanced AI explanations
        
        ### Requirements:
        - CSV format datasets
        - Target column named 'Churn', 'Churn Value', or 'target' for evaluation
        - Feature names matching your training data
        
        ### Enhanced AI-Powered Explanations
        - Get detailed automated explanations for SHAP and LIME plots
        - Business-focused insights with strategic recommendations
        - Customer-specific action plans with timelines
        - Conversation scripts for customer service teams
        - SHAP dependence plots for feature interactions
        """)
    
    if model and feature_list:
        st.subheader("Model Information")
        col1, col2 = st.columns(2)
        
        with col1:
            st.info(f"**Model Type:** {type(model).__name__}")
            st.info(f"**Total Features:** {len(feature_list)}")
            st.info(f"**Current Threshold:** {threshold:.3f}")
        
        with col2:
            # Feature breakdown
            numeric_features = len([f for f in feature_list if any(k in f.lower() for k in ["tenure", "charge", "monthly", "total"]) and "_" not in f])
            categorical_features = len([f for f in feature_list if "_" in f])
            
            st.info(f"**Numeric Features:** {numeric_features}")
            st.info(f"**Categorical Features:** {categorical_features}")
            st.info(f"**Scaler Type:** {type(scaler).__name__ if scaler else 'None'}")

# -----------------------------
# Enhanced Data Analytics with Interactive Plotting
# -----------------------------
with TAB_DASH:
    st.header("📊 Data Understanding & Analytics")
    csv = st.file_uploader("Upload dataset (CSV)", type=["csv"], key="eda")
    
    if csv is not None:
        df = pd.read_csv(csv)
        
        # Data validation
        missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
        if missing_pct > 30:
            st.error(f"⚠️ High missing data: {missing_pct:.1f}%")
        elif missing_pct > 10:
            st.warning(f"⚠️ Moderate missing data: {missing_pct:.1f}%")
        else:
            st.success("✅ Data quality looks good")
        
        st.dataframe(df.head(), width="stretch")

        churn_col = next((c for c in df.columns if c.lower() in ["churn value", "churn", "target"]), None)
        tenure_col = next((c for c in df.columns if "tenure" in c.lower()), None)
        charge_col = next((c for c in df.columns if "monthly" in c.lower() and "charge" in c.lower()), None)

        # Enhanced KPIs
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            kpi_card("Total Customers", f"{len(df):,}")
        with k2:
            kpi_card("Features", len(df.columns))
        if tenure_col:
            with k3:
                avg_tenure = round(pd.to_numeric(df[tenure_col], errors="coerce").dropna().mean(), 1)
                kpi_card("Avg Tenure", avg_tenure, " months")
        if charge_col:
            with k4:
                avg_charge = round(pd.to_numeric(df[charge_col], errors="coerce").dropna().mean(), 2)
                kpi_card("Avg Monthly Charges", f"${avg_charge}")
                if detect_scaled(pd.to_numeric(df[charge_col], errors="coerce")):
                    st.caption("⚠️ Values appear standardized")
        if churn_col:
            with k5:
                churn_series = pd.to_numeric(df[churn_col], errors="coerce")
                if churn_series.max() <= 1:
                    churn_rate = churn_series.mean() * 100
                else:
                    churn_rate = (df[churn_col] == 1).mean() * 100
                kpi_card("Churn Rate", f"{churn_rate:.1f}%")

        st.markdown("---")
        
        # Default visualizations
        if churn_col:
            st.subheader("📈 Default Churn Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Churn distribution pie chart
                churn_counts = df[churn_col].value_counts()
                fig_pie = px.pie(values=churn_counts.values, names=['Retained', 'Churned'],
                               title="Customer Churn Distribution",
                               color_discrete_map={'Retained': '#2E8B57', 'Churned': '#DC143C'})
                st.plotly_chart(fig_pie, width='stretch')
            
            with col2:
                # Churn by tenure
                if tenure_col:
                    fig_tenure = px.histogram(df, x=tenure_col, color=df[churn_col].astype(str), 
                                            nbins=30, title="Tenure Distribution by Churn",
                                            color_discrete_map={'0': '#2E8B57', '1': '#DC143C'})
                    st.plotly_chart(fig_tenure, width='stretch')
            
            # Monthly charges analysis
            if charge_col:
                fig_charges = px.box(df, x=df[churn_col].astype(str), y=charge_col, 
                                   title="Monthly Charges vs Churn",
                                   color=df[churn_col].astype(str),
                                   color_discrete_map={'0': '#2E8B57', '1': '#DC143C'})
                st.plotly_chart(fig_charges, width='stretch')

        # Custom Interactive Plotting Section
        st.markdown("---")
        st.markdown('<div class="plot-section">', unsafe_allow_html=True)
        st.subheader("🎨 Custom Plot Generator")
        st.markdown("Create your own visualizations by selecting plot type and features from your dataset.")
        
        # Plot configuration section
        plot_config_col, plot_display_col = st.columns([1, 2])
        
        with plot_config_col:
            st.markdown("**📋 Plot Configuration**")
            
            # Plot type selection
            plot_types = [
                "Histogram", "Box Plot", "Scatter Plot", "Bar Chart", 
                "Line Chart", "Violin Plot", "Heatmap", "Pie Chart"
            ]
            selected_plot = st.selectbox("Select Plot Type", plot_types, key="plot_type")
            
            # Get numeric and categorical columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
            all_cols = df.columns.tolist()
            
            # Dynamic feature selection based on plot type
            x_col = None
            y_col = None
            color_col = None
            facet_col = None
            
            if selected_plot in ["Histogram", "Pie Chart"]:
                x_col = st.selectbox("Select X-axis feature", ["None"] + all_cols, key="x_axis")
                x_col = None if x_col == "None" else x_col
                
            elif selected_plot == "Bar Chart":
                x_col = st.selectbox("Select X-axis (categorical)", all_cols, key="x_axis_bar")
                y_col = st.selectbox("Select Y-axis (optional - for aggregated values)", ["None"] + numeric_cols, key="y_axis_bar")
                y_col = None if y_col == "None" else y_col
                
            elif selected_plot in ["Box Plot", "Violin Plot"]:
                x_col = st.selectbox("Select X-axis (categorical)", ["None"] + categorical_cols + ([churn_col] if churn_col and churn_col not in categorical_cols else []), key="x_axis_cat")
                x_col = None if x_col == "None" else x_col
                y_col = st.selectbox("Select Y-axis (numeric)", numeric_cols, key="y_axis_num")
                
            elif selected_plot in ["Scatter Plot", "Line Chart"]:
                x_col = st.selectbox("Select X-axis", numeric_cols, key="x_axis_scatter")
                y_col = st.selectbox("Select Y-axis", numeric_cols, key="y_axis_scatter")
                
            elif selected_plot == "Heatmap":
                st.info("Heatmap will show correlation between all numeric features")
            
            # Enhanced color and facet options
            if selected_plot != "Heatmap":
                # Expand color options
                color_options = ["None"] + categorical_cols
                
                # Add churn column if available
                if churn_col and churn_col not in categorical_cols:
                    color_options.append(churn_col)
                
                color_col = st.selectbox("Color by (optional)", color_options, key="color_by", 
                                       help="Choose a categorical column to color your plot. Churn column provides business insights!")
                color_col = None if color_col == "None" else color_col
                
                # Enhanced facet options
                facet_options = ["None"] + [col for col in categorical_cols if df[col].nunique() <= 6]
                facet_col = st.selectbox("Facet by (optional)", facet_options, key="facet_by",
                                       help="Create separate subplots for each category.")
                facet_col = None if facet_col == "None" else facet_col
                
                if facet_col:
                    unique_vals = df[facet_col].nunique()
                    st.info(f"This will create {unique_vals} separate subplots for each {facet_col} category")
            
            # Custom title
            custom_title = st.text_input("Custom Title (optional)", key="custom_title", 
                                       placeholder="Enter a descriptive title for your plot")
            
            # Generate plot button
            generate_plot = st.button("🎯 Generate Plot", type="primary")
        
        with plot_display_col:
            st.markdown("**📊 Generated Visualization**")
            
            if generate_plot:
                with st.spinner("Creating visualization..."):
                    fig = create_custom_plot(
                        df=df, 
                        plot_type=selected_plot,
                        x_col=x_col,
                        y_col=y_col,
                        color_col=color_col,
                        facet_col=facet_col,
                        title=custom_title
                    )
                    
                    if fig:
                        st.plotly_chart(fig, width='stretch')
                        
                        # Show plot insights
                        with st.expander("📈 Quick Insights", expanded=True):
                            insights = []
                            
                            if selected_plot == "Histogram" and x_col:
                                if x_col in numeric_cols:
                                    mean_val = df[x_col].mean()
                                    median_val = df[x_col].median()
                                    insights.append(f"**{x_col}** - Mean: {mean_val:.2f}, Median: {median_val:.2f}")
                                else:
                                    mode_val = df[x_col].mode().iloc[0] if not df[x_col].mode().empty else "N/A"
                                    insights.append(f"**{x_col}** - Most common value: {mode_val}")
                            
                            elif selected_plot in ["Box Plot", "Violin Plot"] and y_col:
                                if color_col:
                                    for cat in df[color_col].unique():
                                        subset_mean = df[df[color_col] == cat][y_col].mean()
                                        insights.append(f"**{y_col}** for {color_col}={cat}: Mean = {subset_mean:.2f}")
                                else:
                                    mean_val = df[y_col].mean()
                                    insights.append(f"**{y_col}** - Overall mean: {mean_val:.2f}")
                            
                            elif selected_plot == "Scatter Plot" and x_col and y_col:
                                correlation = df[[x_col, y_col]].corr().iloc[0, 1]
                                insights.append(f"Correlation between **{x_col}** and **{y_col}**: {correlation:.3f}")
                            
                            if insights:
                                for insight in insights:
                                    st.markdown(f"• {insight}")
                            else:
                                st.markdown("• Generated plot successfully!")
                    else:
                        st.error("Could not generate the selected plot. Please check your feature selections.")
            else:
                st.info("Configure your plot settings and click 'Generate Plot' to create a visualization.")
        
        st.markdown('</div>', unsafe_allow_html=True)

        # Store data for other tabs
        st.session_state.processed_data = df
        st.session_state.churn_column = churn_col
        
    else:
        st.info("Upload a CSV to view analytics.")


# -----------------------------
# Enhanced Churn Prediction
# -----------------------------
with TAB_PRED:
    st.header("🔮 Churn Prediction")
    if not (model and scaler and feature_list):
        st.warning("Load model, scaler and features (see sidebar) to enable predictions.")
    else:
        prediction_mode = st.radio("Choose prediction mode:", 
                                 ["Single Customer", "Batch Processing"], 
                                 horizontal=True)
        
        if prediction_mode == "Single Customer":
            st.subheader("Single Customer Prediction")
            
            st.caption("Configure inputs for one customer prediction")
            col1, col2 = st.columns(2)
            with col1:
                use_reduced = st.checkbox("Use reduced input set (top drivers)", value=True)
                skip_engineered = st.checkbox("Omit engineered group/bin features", value=True)
            with col2:
                data_already_scaled = st.checkbox("Input values are already scaled", value=False)

            # Feature processing
            all_feats = feature_list or []
            active_features = filter_features(all_feats, use_reduced, skip_engineered)
            families = split_onehot_families(active_features)
            numeric_feats = [c for c in infer_numerics(active_features) if "_" not in c]

            st.info(f"Using {len(active_features)} out of {len(feature_list)} features")

            # Input collection
            inputs: Dict[str, float] = {}
            
            # Categorical inputs (one-hot families)
            if families:
                with st.expander("Categorical Features", expanded=True):
                    for base, cols in families.items():
                        if not any(col in active_features for col in cols) or len(cols) < 2:
                            continue
                        options = [c.split(base + "_", 1)[1] for c in cols]
                        choice = st.selectbox(base.replace("_", " ").title(), options, key=f"fam_{base}")
                        for c in cols:
                            inputs[c] = 1.0 if c.endswith(choice) else 0.0

            # Numeric and binary inputs
            st.subheader("Feature Values")
            left, right = st.columns(2)
            remaining = [c for c in active_features if c not in inputs]
            
            for i, feat in enumerate(remaining):
                if "_" in feat and feat.split("_", 1)[0] in families:
                    continue
                col = left if i % 2 == 0 else right
                with col:
                    if feat in numeric_feats:
                        inputs[feat] = float(st.number_input(feat.replace("_", " ").title(), 
                                                           value=0.0, key=f"num_{feat}"))
                    else:
                        inputs[feat] = 1.0 if st.selectbox(feat.replace("_", " ").title(), 
                                                         ["No", "Yes"], key=f"bin_{feat}") == "Yes" else 0.0

            if st.button("🎯 Predict Churn Risk", type="primary"):
                # Prepare prediction
                row = pd.Series(0.0, index=feature_list, dtype="float64")
                for k, v in inputs.items():
                    if k in row.index:
                        row[k] = v
                
                X = row.to_frame().T
                X_arr = X.values if data_already_scaled else scaler.transform(X.values)

                probs, method = safe_predict_proba_fixed(model, X_arr, is_pipeline)
                prob = float(np.clip(probs[0], 0, 1))
                pred = int(prob >= threshold)

                # Results display
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    risk_level = "High" if prob >= 0.7 else "Medium" if prob >= 0.3 else "Low"
                    
                    st.markdown(f"""
                    ## Prediction Results
                    
                    **Churn Probability:** {prob*100:.2f}%  
                    **Prediction:** {'🚨 Will Churn' if pred==1 else '✅ Will Stay'}  
                    **Risk Level:** {risk_level}  
                    **Method:** {method}
                    """)
                    
                    # Business recommendations
                    if prob >= 0.7:
                        st.error("🚨 **High Risk - Immediate Action Required**")
                        st.markdown("• Offer retention incentives\n• Schedule personal call\n• Review account issues")
                    elif prob >= 0.3:
                        st.warning("⚠️ **Medium Risk - Monitor Closely**")
                        st.markdown("• Send satisfaction survey\n• Monitor usage patterns\n• Consider loyalty program")
                    else:
                        st.success("✅ **Low Risk - Maintain Service**")
                        st.markdown("• Continue current service\n• Consider upselling\n• Use for referrals")
                
                with col2:
                    fig_gauge = create_gauge_chart(prob * 100, "Churn Risk %")
                    st.plotly_chart(fig_gauge, width="stretch")
        
        if prediction_mode == "Batch Processing":
            st.subheader("Batch Processing")
            
            batch_file = st.file_uploader("Upload batch CSV file", type=["csv"], key="batch")
            
            if batch_file is not None:
                batch_df = pd.read_csv(batch_file)
                
                # Remove target if present
                target_cols = [c for c in batch_df.columns if c.lower() in ["churn value", "churn", "target"]]
                if target_cols:
                    batch_df = batch_df.drop(columns=target_cols)
                    st.info(f"Removed target column: {target_cols[0]}")
                
                st.write(f"**Dataset:** {len(batch_df):,} customers, {len(batch_df.columns)} features")
                
                # Feature coverage analysis
                if show_debug and feature_list:
                    missing, zeros_count, present = check_feature_coverage(batch_df, feature_list)
                    
                    if missing:
                        with st.expander(f"⚠️ Missing {len(missing)} features (click to expand)", expanded=False):
                            st.write(missing[:20])
                    
                    high_zeros = {k: v for k, v in zeros_count.items() if v > 0.9}
                    if high_zeros:
                        with st.expander(f"⚠️ {len(high_zeros)} features are mostly zeros", expanded=False):
                            for feat, pct in list(high_zeros.items())[:10]:
                                st.write(f"• {feat}: {pct*100:.1f}% zeros")
                
                if st.button("🚀 Process Batch Predictions", type="primary"):
                    with st.spinner("Processing predictions..."):
                        # Align features
                        X_all = pd.DataFrame(0.0, index=batch_df.index, columns=feature_list, dtype="float64")
                        for c in batch_df.columns:
                            if c in X_all.columns:
                                X_all[c] = pd.to_numeric(batch_df[c], errors="coerce").fillna(0.0)
                        
                        # Predict based on model type
                        if is_pipeline:
                            Xs = X_all.values
                            probs, method = safe_predict_proba_fixed(model, Xs, is_pipeline=True)
                        else:
                            Xs = scaler.transform(X_all.values)
                            probs, method = safe_predict_proba_fixed(model, Xs, is_pipeline=False)
                        
                        preds = (np.asarray(probs) >= threshold).astype(int)
                        
                        # Diagnostic information
                        if show_debug:
                            st.markdown("---")
                            st.subheader("🔍 Diagnostic Information")
                            
                            diag_info, issues = diagnose_predictions(probs, threshold)
                            
                            # Display metrics
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                st.metric("Mean Probability", f"{diag_info['mean']:.3f}")
                                st.metric("Std Dev", f"{diag_info['std']:.3f}")
                            
                            with col2:
                                st.metric("Min Probability", f"{diag_info['min']:.3f}")
                                st.metric("Max Probability", f"{diag_info['max']:.3f}")
                            
                            with col3:
                                st.metric("Median Probability", f"{diag_info['median']:.3f}")
                                st.metric("% Above Threshold", f"{diag_info['pct_above_threshold']*100:.1f}%")
                            
                            # Show issues
                            if issues:
                                st.markdown("**Potential Issues Detected:**")
                                for issue in issues:
                                    st.warning(issue)
                            
                            # Probability distribution
                            fig_hist = px.histogram(x=probs, nbins=50, 
                                                    title="Distribution of Predicted Probabilities",
                                                    labels={'x': 'Probability', 'y': 'Count'})
                            fig_hist.add_vline(x=threshold, line_dash="dash", line_color="red",
                                              annotation_text=f"Threshold: {threshold}")
                            st.plotly_chart(fig_hist, width='stretch')
                            
                            st.info(f"**Prediction Method:** {method}")
                        
                        # Results
                        results_df = batch_df.copy()
                        results_df['Churn_Probability'] = probs
                        results_df['Churn_Prediction'] = preds
                        results_df['Risk_Level'] = np.where(probs >= 0.7, "High",
                                                          np.where(probs >= 0.3, "Medium", "Low"))
                        
                        # Summary
                        st.markdown("---")
                        st.subheader("Batch Results Summary")
                        
                        total = len(results_df)
                        churners = (preds == 1).sum()
                        high_risk = (results_df['Risk_Level'] == 'High').sum()
                        
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("Total Processed", f"{total:,}")
                        col2.metric("Predicted Churners", f"{churners:,}")
                        col3.metric("High Risk", f"{high_risk:,}")
                        col4.metric("Avg Risk Score", f"{probs.mean()*100:.1f}%")
                        
                        # Download results
                        csv = results_df.to_csv(index=False)
                        st.download_button("📥 Download Results", csv, 
                                         f"batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
                        
                        st.dataframe(results_df.head(20), width='stretch')
        
        else:  # Single Customer
            st.subheader("Alternative Single Customer Prediction")
            st.info("Alternatively, for single customer predictions, you may upload a CSV with one row in Batch Processing mode.")


        
# -----------------------------
# Model Evaluation
# -----------------------------
with TAB_EVAL:
    st.header("📈 Model Performance Assessment")
    eval_csv = st.file_uploader("Upload evaluation CSV (must include target)", type=["csv"], key="eval")
    target_name = st.text_input("Target column name", value="Churn Value")
    already_scaled = st.checkbox("Evaluation data is already scaled", value=False,
                                disabled=is_pipeline,
                                help="Disabled for pipeline models (scaling handled internally)")

    if model and feature_list and eval_csv is not None:
        df = pd.read_csv(eval_csv)
        if target_name not in df.columns:
            st.error(f"Target column '{target_name}' not found.")
        else:
            y = pd.to_numeric(df[target_name], errors="coerce").fillna(0).astype(int)
            X = df.drop(columns=[target_name]).copy()
            
            # Align features
            X_all = pd.DataFrame(0.0, index=X.index, columns=feature_list, dtype="float64")
            for c in X.columns:
                if c in X_all.columns:
                    X_all[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
            
            # Predict based on model type
            if is_pipeline:
                Xs = X_all.values
                probs, method = safe_predict_proba_fixed(model, Xs, is_pipeline=True)
            else:
                Xs = X_all.values if already_scaled else scaler.transform(X_all.values)
                probs, method = safe_predict_proba_fixed(model, Xs, is_pipeline=False)
            
            preds = (np.asarray(probs) >= threshold).astype(int)

            # Diagnostic section
            if show_debug:
                st.markdown("---")
                st.subheader("🔍 Prediction Diagnostics")
                
                diag_info, issues = diagnose_predictions(probs, threshold)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Prob Mean", f"{diag_info['mean']:.3f}")
                    st.metric("Prob Std", f"{diag_info['std']:.3f}")
                with col2:
                    st.metric("Prob Min", f"{diag_info['min']:.3f}")
                    st.metric("Prob Max", f"{diag_info['max']:.3f}")
                with col3:
                    st.metric("% Predicted Churn", f"{diag_info['pct_above_threshold']*100:.1f}%")
                
                if issues:
                    for issue in issues:
                        st.warning(issue)
                
                # Find optimal threshold
                if st.button("🎯 Find Optimal Threshold"):
                    opt_threshold, best_f1 = find_optimal_threshold(y, probs)
                    st.success(f"**Optimal threshold: {opt_threshold:.3f}** (F1: {best_f1:.3f})")
                    st.info("💡 Update this value in the sidebar for better predictions")
                    
                    # Show performance at different thresholds
                    thresholds_test = [0.3, 0.4, 0.5, 0.6, 0.7, opt_threshold]
                    threshold_results = []
                    
                    for t in thresholds_test:
                        preds_t = (probs >= t).astype(int)
                        acc_t = accuracy_score(y, preds_t)
                        prec_t = precision_score(y, preds_t, zero_division=0)
                        rec_t = recall_score(y, preds_t, zero_division=0)
                        f1_t = f1_score(y, preds_t, zero_division=0)
                        
                        threshold_results.append({
                            'Threshold': t,
                            'Accuracy': acc_t,
                            'Precision': prec_t,
                            'Recall': rec_t,
                            'F1': f1_t,
                            '% Churners': (preds_t == 1).mean()
                        })
                    
                    threshold_df = pd.DataFrame(threshold_results)
                    st.dataframe(threshold_df.round(3), width='stretch')

            # Calculate metrics
            acc = accuracy_score(y, preds)
            prec = precision_score(y, preds, zero_division=0)
            rec = recall_score(y, preds, zero_division=0)
            f1 = f1_score(y, preds, zero_division=0)
            try:
                auc = roc_auc_score(y, probs)
            except Exception:
                auc = float('nan')

            st.markdown("---")
            st.subheader("Performance Metrics")
            
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Accuracy", f"{acc:.3f}")
            k2.metric("Precision", f"{prec:.3f}")
            k3.metric("Recall", f"{rec:.3f}")
            k4.metric("F1-score", f"{f1:.3f}")
            k5.metric("AUC-ROC", f"{auc:.3f}" if not np.isnan(auc) else "—")

            col1, col2 = st.columns(2)
            
            with col1:
                cm = confusion_matrix(y, preds)
                fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", 
                                 x=["Stay","Churn"], y=["Stay","Churn"])
                fig_cm.update_layout(title="Confusion Matrix")
                st.plotly_chart(fig_cm, width='stretch')
            
            with col2:
                if not np.isnan(auc):
                    fpr, tpr, _ = roc_curve(y, probs)
                    fig_roc = go.Figure()
                    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name='ROC'))
                    fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Chance', line=dict(dash='dash')))
                    fig_roc.update_layout(title=f"ROC Curve (AUC={auc:.3f})", xaxis_title='FPR', yaxis_title='TPR')
                    st.plotly_chart(fig_roc, width='stretch')
            
            # Classification report
            st.subheader("Detailed Classification Report")
            report = classification_report(y, preds, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df.round(3), width='stretch')
            
            st.info(f"**Prediction Method Used:** {method}")

# -----------------------------
# Enhanced Explainability with Improved AI Explanations
# -----------------------------
with TAB_EXPLAIN:
    import shap
    from lime.lime_tabular import LimeTabularExplainer

    st.header("🔍 Explainability – SHAP & LIME with Enhanced AI Analysis")
    st.caption("Global = feature importance across the dataset; Local = explanation for one row. All explanations use RAW feature values; scaling is applied internally only for model predictions.")

    if model and scaler and feature_list:

        # --- Helper: matrix-level scaled detection (uses your detect_scaled) ---
        def looks_scaled_matrix(X: pd.DataFrame, min_cols: int = 4, agree_ratio: float = 0.6) -> bool:
            """
            Decide if a matrix looks standardized column-wise using detect_scaled().
            Only tests numeric-like columns with >5 unique values.
            """
            if X is None or X.empty:
                return False

            test_cols = []
            for c in X.columns:
                s = pd.to_numeric(X[c], errors="coerce").dropna()
                if s.nunique() > 5:
                    test_cols.append(s)

            if len(test_cols) < min_cols:
                return False

            votes = [detect_scaled(s) for s in test_cols]
            return (sum(votes) / len(votes)) >= agree_ratio

        # --- Helpers for robust path selection ---
        def _prep_aligned_numeric(df_like: pd.DataFrame, feature_list: list) -> pd.DataFrame:
            X = ensure_feature_order(pd.DataFrame(df_like).copy(), feature_list)
            for c in X.columns:
                if X[c].dtype == object:
                    X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
            return X

        def _probs_from_scaled_array(arr: np.ndarray) -> np.ndarray:
            p, _ = safe_predict_proba_fixed(model, arr)
            return np.asarray(p).ravel()

        def predict_proba_on_any_input(df_like: pd.DataFrame) -> np.ndarray:
            """
            Robust path selection for mixed-scale inputs:
              A) Treat as already standardized
              B) Apply the trained scaler
            Pick the path that yields higher prediction variance across the batch.
            """
            X_df = _prep_aligned_numeric(df_like, feature_list)
            X = X_df.values

            # Path A: assume standardized
            pA = varA = None
            try:
                pA = _probs_from_scaled_array(X)
                varA = float(np.nanvar(pA))
            except Exception:
                varA = -1.0

            # Path B: apply scaler
            pB = varB = None
            try:
                Xs = scaler.transform(X)
                pB = _probs_from_scaled_array(Xs)
                varB = float(np.nanvar(pB))
            except Exception:
                varB = -1.0

            # Choose the path with the stronger signal (variance as proxy)
            if varB is not None and varA is not None:
                if varB > varA + 1e-9:
                    chosen, probs = "B", pB
                elif varA > varB + 1e-9:
                    chosen, probs = "A", pA
                else:
                    chosen, probs = ("B", pB) if pB is not None else ("A", pA)
            elif varB is not None:
                chosen, probs = "B", pB
            else:
                chosen, probs = "A", pA

            st.session_state["explain_scaling_choice"] = chosen
            return probs

        # Flag partially unscaled numerics to help the user
        def flag_suspicious_numerics(X_df: pd.DataFrame, scaler, feature_list: list, z_thresh: float = 6.0):
            if not hasattr(scaler, "mean_") or not hasattr(scaler, "scale_"):
                return []
            X_aligned = _prep_aligned_numeric(X_df, feature_list)
            sus = []
            mu = getattr(scaler, "mean_", None)
            sd = getattr(scaler, "scale_", None)
            if mu is None or sd is None:
                return sus
            cols = X_aligned.columns.tolist()
            for i, c in enumerate(cols):
                if i >= len(sd):
                    continue
                m, s = float(mu[i]), float(sd[i])
                if s and s > 0:
                    z = (pd.to_numeric(X_aligned[c], errors="coerce") - m) / s
                    if (z.abs() > z_thresh).mean() > 0.05:  # >5% extreme => likely unscaled
                        sus.append(c)
            return sus
        

        # --- File upload (RAW space for plotting; scaling happens inside predict) ---
        exp_csv = st.file_uploader(
            "Upload a small sample (CSV, RAW preferred). If it's already standardized, I'll detect it and handle it.",
            type=["csv"],
            key="exp"
        )

        if exp_csv is not None:
            df = pd.read_csv(exp_csv)
            tgt = next((c for c in df.columns if c.lower() in ["churn value", "churn", "target"]), None)
            if tgt:
                df = df.drop(columns=[tgt])

            # X_raw = column-aligned, numeric, human-readable values for all plots
            X_raw = ensure_feature_order(df.copy(), feature_list)
            for c in X_raw.columns:
                if X_raw[c].dtype == object:
                    X_raw[c] = pd.to_numeric(X_raw[c], errors="coerce").fillna(0.0)

            
            
            # Validate engineered feature coverage to avoid flat SHAP
            present_cols = [c for c in X_raw.columns if c in feature_list]
            coverage = (len(present_cols) / len(feature_list)) if feature_list else 0.0

            # Detect TRUE raw categorical columns by exact (normalized) names only
            def _norm(s: str) -> str:
                return " ".join(s.lower().strip().split())

            normalized_cols = {_norm(c): c for c in df.columns}
            raw_expected = {
                "contract", "payment method", "internet service", "paperless billing",
                "streaming service", "tech support", "online security", "online backup",
                "dependents", "partner", "multiple lines"
            }
            likely_raw_cats = [orig for norm, orig in normalized_cols.items() if norm in raw_expected]

                        # If coverage is strong, proceed and just show a gentle note.
            if coverage >= 0.95:
                if likely_raw_cats:
                    st.info("ℹ️ Extra raw categorical columns present (ignored for the model): " +
                            ", ".join(likely_raw_cats[:10]) + (" ..." if len(likely_raw_cats) > 10 else ""))
                st.success(f"✅ Feature coverage looks good: **{coverage:.0%}** of expected engineered columns present.")

            # If coverage is moderate but acceptable, warn but continue.
            elif coverage >= 0.70:
                st.warning(f"⚠️ Feature coverage is moderate (**{coverage:.0%}**). Explanations may be less stable.")
                if likely_raw_cats:
                    st.caption("Extra raw categorical columns detected (ignored): " +
                               ", ".join(likely_raw_cats[:10]) + (" ..." if len(likely_raw_cats) > 10 else ""))

            # If coverage is too low, block and show details.
            else:
                missing_cols = [c for c in feature_list if c not in df.columns][:25]

                msg = f"""
❌ The uploaded file does **not** match the model’s engineered feature space.

- The model expects one-hot engineered columns (e.g., `Contract_Two year`).

Coverage of expected features: **{coverage:.0%}** (needs ≥ 70%).
"""
                if missing_cols:
                    msg += "\nExamples of missing engineered columns:\n- " + "\n- ".join(missing_cols)

                st.error(msg)
                st.info(
                    "✅ Use a dataset that has already gone through your **exact training preprocessing** "
                    "(same one-hot mapping & numeric engineering), e.g., your `final_test_data.csv`.\n\n"
                    "🔧 Best practice: save your full preprocessing pipeline (OneHotEncoder + scaler) and "
                    "load it here to transform raw files consistently."
                )
                st.stop()

            # UX hints about scaling choice and suspicious numerics
            sus_cols = flag_suspicious_numerics(df, scaler, feature_list, z_thresh=6.0)
            if sus_cols:
                st.caption("🔎 These numeric features look **unscaled** vs the training distribution: " +
                            ", ".join(sus_cols[:8]) + (" ..." if len(sus_cols) > 8 else ""))

            # Probe variance to catch constant-probability cases (which flatten SHAP)
            probes = df.iloc[: min(200, len(df))].copy()
            p_probe = predict_proba_on_any_input(probes)
            if p_probe is None or float(np.nanstd(p_probe)) < 1e-6:
                st.warning(
                    "⚠️ The model is returning (nearly) **constant probabilities** on this upload. "
                    "This usually happens when required engineered features are missing or all-zero. "
                    "SHAP/LIME will appear flat."
                )

            choice = st.session_state.get("explain_scaling_choice")
            if choice == "A":
                st.info("ℹ️ Using dataset as **already standardized** (best model signal).")
            elif choice == "B":
                st.warning("⚠️ Detected **mixed/unscaled** numerics — applied the trained **StandardScaler** internally for explanations.")

            # -----------------------------
            # SHAP GLOBAL (summary in RAW space)
            # -----------------------------
            st.subheader("Global: SHAP Summary (bar)")
            with st.expander("ℹ️ What does this show?", expanded=False):
                st.write("Ranks features by their average impact on model output across all rows. Larger bars mean greater influence on churn predictions.")

            # SHAP will call this; we convert to DataFrame with RAW columns; scaling inside predict
            def _predict_for_shap(arr: np.ndarray) -> np.ndarray:
                raw_df = pd.DataFrame(arr, columns=X_raw.columns)
                return predict_proba_on_any_input(raw_df)

            # Use RAW background and RAW samples so axes/values are human-readable
            bg = X_raw.iloc[: min(100, len(X_raw))]
            xs = X_raw.iloc[: min(150, len(X_raw))]

            with st.spinner("Generating SHAP values..."):
                explainer = shap.KernelExplainer(_predict_for_shap, bg)
                shap_values = explainer.shap_values(xs.values, nsamples=50)

            fig, ax = plt.subplots()
            shap.summary_plot(shap_values, features=xs, plot_type="bar", show=False)
            st.pyplot(fig, width='stretch')

            if st.button("🤖 Generate Enhanced AI Explanation - SHAP Summary", key="shap_summary_ai"):
                with st.spinner("Analyzing SHAP results..."):
                    explanation = explain_shap_summary(shap_values, xs.columns.tolist())
                    display_ai_explanation(explanation, "SHAP Global Analysis")

            # -----------------------------
            # SHAP DEPENDENCE (RAW space)
            # -----------------------------
            st.subheader("SHAP Dependence Plots - Feature Interactions")
            with st.expander("ℹ️ What do dependence plots show?", expanded=False):
                st.write("Shows how feature values affect SHAP values, revealing interactions. Each point is one customer; color by another feature to see interaction patterns.")

            dep_col1, dep_col2 = st.columns(2)
            with dep_col1:
                feature1 = st.selectbox("Primary Feature", xs.columns.tolist(), key="dep_feature1")
            with dep_col2:
                feature2 = st.selectbox("Interaction Feature (optional)", ["None"] + xs.columns.tolist(), key="dep_feature2")
                feature2 = None if feature2 == "None" else feature2

            if st.button("Generate Dependence Plot", key="dep_plot"):
                with st.spinner("Creating dependence plot..."):
                    dep_fig = create_shap_dependence_plot(shap_values, xs, feature1, feature2)
                    if dep_fig:
                        st.pyplot(dep_fig, width='stretch')

                        if feature2:
                            dependence_explanation = f"""
                            ### 📊 **Dependence Plot Analysis: {feature1} vs {feature2}**
                            • **Primary Feature:** {feature1} — how its values affect churn risk  
                            • **Interaction Feature:** {feature2} — color shows interaction strength  
                            • **Signals:** flat = weak impact; slope = strong impact; color gradients = interactions; clusters = segments
                            """
                        else:
                            dependence_explanation = f"""
                            ### 📊 **Dependence Plot Analysis: {feature1}**
                            • **Impact:** how {feature1} values directly shift churn risk  
                            • **Interpretation:** up = more churn risk; down = less; flat = minimal effect; scatter = non-linear/heterogeneous behavior
                            """
                        display_ai_explanation(dependence_explanation, "SHAP Dependence Analysis")

            # -----------------------------
            # SHAP LOCAL (waterfall in RAW space)
            # -----------------------------
            st.subheader("Local: SHAP Waterfall for one row")
            idx = st.number_input("Row index", min_value=0, max_value=max(0, len(xs) - 1), value=0)
            with st.expander("ℹ️ What does this show?", expanded=False):
                st.write("How individual feature values contributed to a single prediction. Red = push towards churn, Blue = push towards stay.")

            with st.spinner("Generating local explanation..."):
                if isinstance(shap_values, list):
                    vals = shap_values[0][idx]
                    base = np.mean(explainer.expected_value)
                else:
                    vals = shap_values[idx]
                    base = explainer.expected_value if isinstance(explainer.expected_value, (int, float)) else np.mean(explainer.expected_value)

                fig, ax = plt.subplots()
                shap.waterfall_plot(
                    shap.Explanation(
                        values=vals,
                        base_values=base,
                        data=xs.iloc[idx],
                        feature_names=xs.columns
                    ),
                    show=False,
                )
                st.pyplot(fig, width='stretch')

            if st.button("🤖 Generate Enhanced AI Explanation - Waterfall", key="shap_waterfall_ai"):
                with st.spinner("Analyzing individual prediction..."):
                    # Prob for that same row (auto-scales internally)
                    prob_row = predict_proba_on_any_input(xs.iloc[idx:idx+1])[0]
                    explanation = explain_shap_waterfall(
                        vals,
                        xs.iloc[idx].values,
                        xs.columns.tolist(),
                        base,
                        prob_row
                    )
                    display_ai_explanation(explanation, "SHAP Individual Customer Analysis")

            # -----------------------------
            # LIME LOCAL (train & explain in RAW space; scale inside predict_fn)
            # -----------------------------
            st.subheader("Local Explanation with LIME")
            with st.expander("ℹ️ How to read the LIME chart", expanded=False):
                st.markdown(
                    """
                    - **Green bars** push prediction **towards Churn (class 1)**; **red bars** push **towards Stay (class 0)**.  
                    - Longer bars = stronger local effect for this customer.  
                    - Text on the left shows the **feature condition** in human units (RAW space).
                    """
                )

            # LIME predict_fn uses the same universal predictor (auto-scales inside)
            def _lime_predict_fn(arr: np.ndarray) -> np.ndarray:
                raw_df = pd.DataFrame(arr, columns=X_raw.columns)
                p = predict_proba_on_any_input(raw_df)
                p = np.clip(p, 1e-6, 1 - 1e-6)
                return np.c_[1 - p, p]

            lime_row_idx = st.number_input(
                "Row index for LIME",
                min_value=0, max_value=max(0, len(X_raw) - 1), value=0, key="lime_idx"
            )

            # Build explainer in RAW space so bins/thresholds are human-friendly
            lime_exp = LimeTabularExplainer(
                training_data=X_raw.values,
                feature_names=X_raw.columns.tolist(),
                class_names=["Stay", "Churn"],
                mode="classification",
                discretize_continuous=True
            )

            with st.spinner("Generating LIME explanation..."):
                lime_explanation = lime_exp.explain_instance(
                    data_row=X_raw.iloc[lime_row_idx].values,
                    predict_fn=_lime_predict_fn,
                    num_features=10,
                    labels=[1]  # explain the positive class "Churn"
                )
                fig_lime = lime_explanation.as_pyplot_figure(label=1)
                st.pyplot(fig_lime, width='stretch')

            # Small result summary for the LIME row
            prob_churn = float(predict_proba_on_any_input(X_raw.iloc[lime_row_idx:lime_row_idx+1])[0])
            pred = int(prob_churn >= threshold)
            st.markdown(
                f"**Predicted:** {'🚨 Churn' if pred else '✅ Stay'}  ·  "
                f"**Prob(Churn):** {prob_churn*100:.2f}%  ·  "
                f"**Threshold:** {threshold:.2f}"
            )

            if st.button("🤖 Generate Enhanced AI Explanation - LIME", key="lime_ai"):
                with st.spinner("Analyzing LIME results..."):
                    explanation = explain_lime_plot(lime_explanation, prob_churn, threshold)
                    display_ai_explanation(explanation, "LIME Local Customer Analysis")

    else:
        st.warning("Load model, scaler and features (see sidebar) to enable explainability.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666666; font-size: 0.9em;'>
    Enhanced SVM Telecom Churn Analytics Dashboard | 
    Built with Streamlit & Machine Learning | 
    Version 3.0 - Complete with Enhanced AI-Powered XAI Explanations & SHAP Dependence Plots
</div>
""", unsafe_allow_html=True)