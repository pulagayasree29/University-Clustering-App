import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
import joblib, pickle

df = pd.read_excel(r"C:/Users/hp/Desktop/deploy/University_Clustering.xlsx")

X = df.select_dtypes(exclude='object')

pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', MinMaxScaler())
])

X_clean = pipeline.fit_transform(X)

joblib.dump(pipeline, 'processed1')

kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X_clean)

pickle.dump(kmeans, open('clust_UNIV.pkl', 'wb'))
