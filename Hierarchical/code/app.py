import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.cluster import AgglomerativeClustering
import scipy.cluster.hierarchy as sch

# ----------------------------
# Streamlit Page Config
# ----------------------------
st.set_page_config(page_title="Hierarchical Clustering", layout="wide")
st.title("🌳 Customer Segmentation using Hierarchical Clustering")

# ----------------------------
# File Upload
# ----------------------------
uploaded_file = st.sidebar.file_uploader("📂 Upload Dataset", type=["csv"])
if uploaded_file:
    data = pd.read_csv(uploaded_file)
else:
    data = pd.read_csv(r"C:\NareshIT All\Git projects\clustering_ml\Hierarchical\Dataset\mall.csv")  # default

# ----------------------------
# Sidebar Parameters
# ----------------------------
st.sidebar.subheader("⚙️ Parameters")
n_clusters = st.sidebar.slider("Select Number of Clusters", 2, 10, 5)
linkage_method = st.sidebar.selectbox("Linkage Method", ["ward", "complete", "average", "single"])

features = st.sidebar.multiselect(
    "Select Features for Clustering",
    data.columns.tolist(),
    default=["Annual Income (k$)", "Spending Score (1-100)"]
)

# ----------------------------
# Main Clustering Logic
# ----------------------------
if len(features) >= 2:
    X = data[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit Agglomerative Clustering
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
    data['Cluster'] = model.fit_predict(X_scaled)

    # Evaluation
    sil_score = silhouette_score(X_scaled, data['Cluster'])

    # ----------------------------
    # Tabs Layout
    # ----------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Data Preview", "📈 Dendrogram", "🎯 2D Clusters", "🔮 3D Clusters", "📉 Evaluation"
    ])

    # Data Preview
    with tab1:
        st.subheader("Dataset with Cluster Labels")
        st.dataframe(data.head(20))

    # Dendrogram
    with tab2:
        st.subheader("Hierarchical Dendrogram")
        fig, ax = plt.subplots(figsize=(10, 6))
        dendrogram = sch.dendrogram(sch.linkage(X_scaled, method=linkage_method), ax=ax)
        st.pyplot(fig)

    # 2D Clusters
    with tab3:
        st.subheader("2D Cluster Visualization")
        fig, ax = plt.subplots(figsize=(7,6))
        sns.scatterplot(x=data[features[0]], y=data[features[1]],
                        hue=data['Cluster'], palette="Set1", s=120, ax=ax)
        plt.legend()
        st.pyplot(fig)

    # 3D Clusters
    with tab4:
        st.subheader("3D Cluster Visualization (Plotly)")
        if len(features) >= 3:
            fig_3d = px.scatter_3d(
                data,
                x=features[0], y=features[1], z=features[2],
                color=data['Cluster'].astype(str),
                opacity=0.8,
                title="3D Cluster Visualization"
            )
            st.plotly_chart(fig_3d, use_container_width=True)
        else:
            st.warning("⚠️ Please select at least 3 features for 3D clustering visualization.")

    # Evaluation Metrics
    with tab5:
        st.subheader("Evaluation Metrics")
        col1, col2 = st.columns(2)
        col1.metric("Silhouette Score", f"{sil_score:.3f}")
        col2.metric("Number of Clusters", n_clusters)

        st.write("📊 Cluster Size Distribution")
        cluster_counts = data['Cluster'].value_counts().sort_index()
        st.bar_chart(cluster_counts)

    # ----------------------------
    # Download Option
    # ----------------------------
    csv = data.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Download Clustered Data", csv, "hierarchical_clustered.csv", "text/csv")

else:
    st.warning("⚠️ Please select at least 2 features for clustering.")