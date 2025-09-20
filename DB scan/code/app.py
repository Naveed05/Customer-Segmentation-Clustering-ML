import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

# ----------------------------
# Streamlit Config
# ----------------------------
st.set_page_config(page_title="DBSCAN Clustering", layout="wide")
st.title("🌀 Customer Segmentation using DBSCAN")

# ----------------------------
# File Upload
# ----------------------------
uploaded_file = st.sidebar.file_uploader("📂 Upload Dataset", type=["csv"])
if uploaded_file:
    data = pd.read_csv(uploaded_file)
else:
    # Change this path to your default dataset if needed
    data = pd.read_csv(r"C:\NareshIT All\Git projects\clustering_ml\DB scan\dataset\mall.csv")

# ----------------------------
# Sidebar Parameters
# ----------------------------
st.sidebar.subheader("⚙️ Parameters")
eps = st.sidebar.slider("Epsilon (eps)", 0.1, 10.0, 0.5, step=0.1)
min_samples = st.sidebar.slider("Minimum Samples", 2, 20, 5)

# Safe feature selection
all_columns = data.columns.tolist()
default_features = []

if "Annual Income (k$)" in all_columns and "Spending Score (1-100)" in all_columns:
    default_features = ["Annual Income (k$)", "Spending Score (1-100)"]
elif len(all_columns) >= 2:
    default_features = all_columns[:2]  # fallback to first 2 columns

features = st.sidebar.multiselect(
    "Select Features for Clustering",
    all_columns,
    default=default_features
)

# ----------------------------
# Main Logic
# ----------------------------
if len(features) >= 2:
    X = data[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Apply DBSCAN
    model = DBSCAN(eps=eps, min_samples=min_samples)
    data["Cluster"] = model.fit_predict(X_scaled)

    # Count clusters (ignore noise = -1)
    n_clusters = len(set(data["Cluster"])) - (1 if -1 in data["Cluster"].unique() else 0)

    # Evaluation
    if n_clusters > 1:
        sil_score = silhouette_score(X_scaled, data["Cluster"])
    else:
        sil_score = -1

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Data Preview", "🎯 2D Clusters", "🔮 3D Clusters", "📉 Evaluation"
    ])

    # Data Preview
    with tab1:
        st.subheader("Dataset with Cluster Labels")
        st.dataframe(data.head(20))

    # 2D Visualization
    with tab2:
        st.subheader("2D Cluster Visualization")
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.scatterplot(x=data[features[0]], y=data[features[1]],
                        hue=data["Cluster"], palette="Set2", s=120, ax=ax)
        plt.legend()
        st.pyplot(fig)

    # 3D Visualization
    with tab3:
        st.subheader("3D Cluster Visualization (Plotly)")
        if len(features) >= 3:
            fig_3d = px.scatter_3d(
                data,
                x=features[0], y=features[1], z=features[2],
                color=data["Cluster"].astype(str),
                opacity=0.8,
                title="3D Cluster Visualization"
            )
            st.plotly_chart(fig_3d, use_container_width=True)
        else:
            st.warning("⚠️ Please select at least 3 features for 3D visualization.")

    # Evaluation
    with tab4:
        st.subheader("Evaluation Metrics")
        col1, col2, col3 = st.columns(3)
        col1.metric("Number of Clusters", n_clusters)
        col2.metric("Noise Points", (data["Cluster"] == -1).sum())
        col3.metric("Silhouette Score", f"{sil_score:.3f}" if sil_score != -1 else "N/A")

        st.write("📊 Cluster Size Distribution")
        cluster_counts = data["Cluster"].value_counts().sort_index()
        st.bar_chart(cluster_counts)

    # Download option
    csv = data.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Download Clustered Data", csv, "dbscan_clustered.csv", "text/csv")

else:
    st.warning("⚠️ Please select at least 2 features for clustering.")
