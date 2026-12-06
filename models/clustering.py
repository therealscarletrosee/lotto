"""
models/clustering.py
--------------------
K-Means clustering of draw feature vectors.

Purpose:
  Cluster draws by their statistical signature (sum, parity, range, etc.)
  to discover whether any "types" of draws recur historically.
  Cluster membership can be used as an additional scoring signal
  in the hybrid combination generator.

DISCLAIMER:
  Clustering historical draws cannot predict which cluster future draws
  will belong to. This is a pattern-exploration tool only.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from typing import Optional, Tuple


class DrawClusterer:
    """
    K-Means clustering with automatic K selection via silhouette score.

    Usage
    -----
    clusterer = DrawClusterer(k_min=2, k_max=10)
    clusterer.fit(feature_df)
    labels = clusterer.labels_
    score  = clusterer.score_combination(features_dict)
    """

    def __init__(self, k_min: int = 2, k_max: int = 10, random_state: int = 42):
        self.k_min = k_min
        self.k_max = k_max
        self.random_state = random_state

        self._scaler = StandardScaler()
        self._model: Optional[KMeans] = None
        self._pca: Optional[PCA] = None
        self._feature_cols: list = []
        self.optimal_k: int = 0
        self.labels_: Optional[np.ndarray] = None
        self.silhouette_scores_: dict = {}
        self._is_fitted = False

    def fit(self, feature_df: pd.DataFrame, feature_cols: list) -> "DrawClusterer":
        """
        Fit the scaler, find optimal K, and train the final K-Means model.

        Parameters
        ----------
        feature_df : pd.DataFrame
            DataFrame containing feature columns.
        feature_cols : list
            Column names to use as clustering features.

        Returns
        -------
        self
        """
        self._feature_cols = feature_cols
        X = feature_df[feature_cols].values

        # Drop rows with NaN (can occur at start of gap-feature computation)
        valid_mask = ~np.isnan(X).any(axis=1)
        X = X[valid_mask]

        if len(X) < self.k_min + 1:
            raise ValueError(
                f"Need at least {self.k_min + 1} draws to cluster, got {len(X)}."
            )

        # Scale
        X_scaled = self._scaler.fit_transform(X)

        # Auto-select K via silhouette score
        k_range = range(self.k_min, min(self.k_max + 1, len(X) // 2 + 1))
        best_k, best_score = self.k_min, -1.0
        scores = {}
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            labels = km.fit_predict(X_scaled)
            sil = silhouette_score(X_scaled, labels)
            scores[k] = round(float(sil), 4)
            if sil > best_score:
                best_score, best_k = sil, k

        self.silhouette_scores_ = scores
        self.optimal_k = best_k

        # Train final model
        self._model = KMeans(
            n_clusters=best_k, random_state=self.random_state, n_init=10
        )
        labels_all = np.full(len(feature_df), -1, dtype=int)
        labels_all[valid_mask] = self._model.fit_predict(X_scaled)
        self.labels_ = labels_all

        # Fit PCA for 2-D visualization
        self._pca = PCA(n_components=min(2, X_scaled.shape[1]))
        self._pca_coords = self._pca.fit_transform(X_scaled)

        self._X_scaled = X_scaled  # store for scoring
        self._is_fitted = True
        return self

    def predict(self, feature_df: pd.DataFrame) -> np.ndarray:
        """
        Predict cluster labels for new draws.

        Parameters
        ----------
        feature_df : pd.DataFrame

        Returns
        -------
        np.ndarray of int cluster labels.
        """
        self._check_fitted()
        X = feature_df[self._feature_cols].values
        X_scaled = self._scaler.transform(X)
        return self._model.predict(X_scaled)

    def conformity_score(self, feature_dict: dict) -> float:
        """
        Compute how closely a feature vector matches the nearest cluster centroid.

        Returns a score in [0, 1] where 1.0 = perfectly at a centroid center.

        Parameters
        ----------
        feature_dict : dict  {feature_name: value}

        Returns
        -------
        float
        """
        self._check_fitted()
        vec = np.array([[feature_dict.get(c, 0.0) for c in self._feature_cols]])
        vec_scaled = self._scaler.transform(vec)
        cluster = self._model.predict(vec_scaled)[0]
        centroid = self._model.cluster_centers_[cluster]
        dist = np.linalg.norm(vec_scaled - centroid)
        # Convert distance to a [0,1] score using a soft exponential decay
        score = float(np.exp(-dist / max(dist, 1e-6)))
        return round(score, 4)

    def get_pca_df(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """
        Return a DataFrame with PCA coordinates and cluster labels for plotting.

        Parameters
        ----------
        feature_df : pd.DataFrame  (must include draw_date)

        Returns
        -------
        pd.DataFrame with columns: pc1, pc2, cluster, draw_date
        """
        self._check_fitted()
        valid_mask = ~(
            feature_df[self._feature_cols].isna().any(axis=1)
        ).values
        coords = self._pca_coords
        labels = self.labels_[valid_mask]

        pca_df = pd.DataFrame(
            {"pc1": coords[:, 0], "pc2": coords[:, 1], "cluster": labels}
        )
        if "draw_date" in feature_df.columns:
            pca_df["draw_date"] = feature_df.loc[
                feature_df.index[valid_mask], "draw_date"
            ].values

        return pca_df

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("Call .fit() before using this method.")
