import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import joblib

# ----------------------------
# Streamlit Page Config
# ----------------------------
st.set_page_config(page_title="K-Means Clustering", layout="wide")

st.title("🔵 Customer Segmentation using K-Means Clustering")

# ----------------------------
# File Upload
# ----------------------------
uploaded_file = st.sidebar.file_uploader("📂 Upload Dataset", type=["csv"])
if uploaded_file:
    data = pd.read_csv(uploaded_file)
else:
    data = pd.read_csv(r"C:\NareshIT All\Git projects\clustering_ml\K_means - clustering\dataset\mall.csv")  # default

# ----------------------------
# Sidebar Parameters
# ----------------------------
st.sidebar.subheader("⚙️ Parameters")
k = st.sidebar.slider("Select Number of Clusters (k)", 2, 10, 5)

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

    # Apply KMeans
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    data['Cluster'] = kmeans.fit_predict(X_scaled)

    # Evaluation
    sil_score = silhouette_score(X_scaled, data['Cluster'])

    # ----------------------------
    # Tabs Layout
    # ----------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Data Preview", "📈 EDA", "🎯 2D Clusters", "🔮 3D Clusters", "📉 Evaluation"
    ])

    # Data Preview
    with tab1:
        st.subheader("Dataset with Cluster Labels")
        st.dataframe(data.head(20))

    # EDA
    with tab2:
        st.subheader("Exploratory Data Analysis")

        col1, col2 = st.columns(2)
        with col1:
            st.write("📌 Correlation Heatmap")
            fig, ax = plt.subplots(figsize=(5,4))
            sns.heatmap(data[features].corr(), annot=True, cmap="coolwarm", ax=ax)
            st.pyplot(fig)

        with col2:
            st.write("📌 Pairplot of Features")
            st.pyplot(sns.pairplot(data[features]))

    # 2D Cluster Plot
    with tab3:
        st.subheader("2D Cluster Visualization")
        fig, ax = plt.subplots(figsize=(7,6))
        sns.scatterplot(x=data[features[0]], y=data[features[1]],
                        hue=data['Cluster'], palette="Set1", s=120, ax=ax)
        plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
                    s=200, c='black', marker='X', label="Centroids")
        plt.legend()
        st.pyplot(fig)

    # 3D Cluster Plot
    with tab4:
        st.subheader("3D Cluster Visualization (Plotly)")
        if len(features) >= 3:
            fig_3d = px.scatter_3d(
                data,
                x=features[0], y=features[1], z=features[2],
                color=data['Cluster'].astype(str),
                size_max=10,
                opacity=0.8,
                symbol=data['Cluster'].astype(str),
                title="3D Cluster Visualization"
            )
            st.plotly_chart(fig_3d, use_container_width=True)
        else:
            st.warning("⚠️ Please select at least 3 features for 3D clustering visualization.")

    # Evaluation Metrics
    with tab5:
        st.subheader("Evaluation Metrics")
        col1, col2, col3 = st.columns(3)
        col1.metric("Silhouette Score", f"{sil_score:.3f}")
        col2.metric("Inertia (WCSS)", f"{kmeans.inertia_:.2f}")
        col3.metric("Number of Clusters", k)

        st.write("📊 Cluster Size Distribution")
        cluster_counts = data['Cluster'].value_counts().sort_index()
        st.bar_chart(cluster_counts)

    # ----------------------------
    # Download Options
    # ----------------------------
    csv = data.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Download Clustered Data", csv, "clustered_data.csv", "text/csv")

    joblib.dump(kmeans, "kmeans_model.pkl")
    with open("kmeans_model.pkl", "rb") as f:
        st.download_button("💾 Download Trained Model", f, "kmeans_model.pkl")
else:
    st.warning("⚠️ Please select at least 2 features for clustering.")


# import streamlit as st
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.cluster import KMeans
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import silhouette_score

# st.set_page_config(page_title="K-Means Clustering", layout="wide")

# st.title("🔵 Customer Segmentation using K-Means Clustering")

# # File Upload
# uploaded_file = st.sidebar.file_uploader("📂 Upload Dataset", type=["csv"])
# if uploaded_file:
#     data = pd.read_csv(uploaded_file)
# else:
#     data = pd.read_csv(r'C:\NareshIT All\Git projects\clustering_ml\K_means - clustering\dataset\mall.csv')  # default

# # Sidebar
# st.sidebar.subheader("⚙️ Parameters")
# k = st.sidebar.slider("Select Number of Clusters (k)", 2, 10, 5)

# # Features selection
# features = st.sidebar.multiselect(
#     "Select Features for Clustering",
#     data.columns.tolist(),
#     default=["Annual Income (k$)", "Spending Score (1-100)"]
# )

# if len(features) >= 2:
#     X = data[features]
#     scaler = StandardScaler()
#     X_scaled = scaler.fit_transform(X)

#     # Apply KMeans
#     kmeans = KMeans(n_clusters=k, random_state=42)
#     data['Cluster'] = kmeans.fit_predict(X_scaled)

#     # Evaluation
#     sil_score = silhouette_score(X_scaled, data['Cluster'])

#     # Layout with Tabs
#     tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Preview", "📈 EDA", "🎯 Clusters", "📉 Evaluation"])

#     with tab1:
#         st.subheader("Dataset")
#         st.write(data.head())

#     with tab2:
#         st.subheader("Exploratory Data Analysis")
#         fig, ax = plt.subplots()
#         sns.heatmap(data[features].corr(), annot=True, cmap="coolwarm", ax=ax)
#         st.pyplot(fig)

#         st.subheader("Pairplot of Features")
#         st.pyplot(sns.pairplot(data[features]))

#     with tab3:
#         st.subheader("Cluster Visualization")
#         fig, ax = plt.subplots()
#         sns.scatterplot(x=data[features[0]], y=data[features[1]], 
#                         hue=data['Cluster'], palette="Set1", s=120, ax=ax)
#         plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1],
#                     s=200, c='black', marker='X', label="Centroids")
#         plt.legend()
#         st.pyplot(fig)

#     with tab4:
#         st.subheader("Evaluation Metrics")
#         st.metric("Silhouette Score", f"{sil_score:.3f}")
#         st.metric("Inertia (Within-cluster SSE)", f"{kmeans.inertia_:.2f}")

#     # Download clustered data
#     csv = data.to_csv(index=False).encode("utf-8")
#     st.download_button("📥 Download Clustered Data", csv, "clustered_data.csv", "text/csv")
# else:
#     st.warning("⚠️ Please select at least 2 features for clustering.")
