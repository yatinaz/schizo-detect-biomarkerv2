"""
Feature Importance Analysis for fMRI Connectivity
Identifies most discriminative ROI connections for schizophrenia classification
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ROIImportanceAnalyzer:
    """Analyze which ROI connections are most important for classification"""
    
    # Schizophrenia-relevant ROIs based on literature
    # These regions consistently show altered connectivity in schizophrenia
    SCHIZO_RELEVANT_ROIS = {
        # Prefrontal regions (executive function deficits)
        'Frontal_Sup_L': 2,
        'Frontal_Sup_R': 3,
        'Frontal_Mid_L': 6,
        'Frontal_Mid_R': 7,
        'Frontal_Inf_Oper_L': 10,
        'Frontal_Inf_Oper_R': 11,
        
        # Temporal regions (auditory hallucinations)
        'Temporal_Sup_L': 81,
        'Temporal_Sup_R': 82,
        'Temporal_Mid_L': 85,
        'Temporal_Mid_R': 86,
        
        # Thalamus (sensory gating)
        'Thalamus_L': 77,
        'Thalamus_R': 78,
        
        # Hippocampus (memory deficits)
        'Hippocampus_L': 37,
        'Hippocampus_R': 38,
        
        # Cingulate (cognitive control)
        'Cingulum_Ant_L': 31,
        'Cingulum_Ant_R': 32,
        'Cingulum_Mid_L': 33,
        'Cingulum_Mid_R': 34,
        
        # Insula (salience network)
        'Insula_L': 29,
        'Insula_R': 30,
    }
    
    def __init__(self, atlas_labels):
        """
        Args:
            atlas_labels: List of 116 AAL ROI names
        """
        self.atlas_labels = atlas_labels
        self.n_rois = len(atlas_labels)
        
    def get_connection_names(self):
        """Generate names for all ROI-ROI connections"""
        connections = []
        for i in range(self.n_rois):
            for j in range(i + 1, self.n_rois):
                connections.append(f"{self.atlas_labels[i]}-{self.atlas_labels[j]}")
        return connections
    
    def analyze_random_forest_importance(self, X, y, top_k=50):
        """
        Use Random Forest feature importance to find top connections
        
        Args:
            X: FC features (n_samples, 6670)
            y: Labels (n_samples,)
            top_k: Number of top features to return
        """
        logger.info("Training Random Forest for feature importance...")
        
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X, y)
        
        # Get feature importances
        importances = rf.feature_importances_
        connection_names = self.get_connection_names()
        
        # Sort by importance
        indices = np.argsort(importances)[::-1][:top_k]
        top_features = [(connection_names[i], importances[i]) for i in indices]
        
        logger.info(f"\nTop {top_k} most important connections:")
        for i, (name, imp) in enumerate(top_features[:20], 1):
            logger.info(f"{i}. {name}: {imp:.4f}")
        
        return top_features, indices
    
    def analyze_univariate_selection(self, X, y, top_k=50, method='f_classif'):
        """
        Use univariate statistical tests (ANOVA F-test or mutual information)
        
        Args:
            X: FC features
            y: Labels  
            top_k: Number of features
            method: 'f_classif' or 'mutual_info'
        """
        logger.info(f"Running univariate feature selection ({method})...")
        
        if method == 'f_classif':
            selector = SelectKBest(f_classif, k=top_k)
        else:
            selector = SelectKBest(mutual_info_classif, k=top_k)
        
        selector.fit(X, y)
        
        # Get scores
        scores = selector.scores_
        connection_names = self.get_connection_names()
        
        # Sort by score
        indices = np.argsort(scores)[::-1][:top_k]
        top_features = [(connection_names[i], scores[i]) for i in indices]
        
        logger.info(f"\nTop {top_k} connections by {method}:")
        for i, (name, score) in enumerate(top_features[:20], 1):
            logger.info(f"{i}. {name}: {score:.4f}")
        
        return top_features, indices
    
    def get_literature_based_features(self):
        """
        Get indices of connections involving schizophrenia-relevant ROIs
        Based on neuroscience literature
        """
        logger.info("Getting literature-based relevant connections...")
        
        # Get indices of relevant ROIs
        relevant_indices = []
        for roi_name, expected_idx in self.SCHIZO_RELEVANT_ROIS.items():
            # Find actual index in atlas_labels
            try:
                actual_idx = self.atlas_labels.index(roi_name)
                relevant_indices.append(actual_idx)
            except ValueError:
                logger.warning(f"ROI {roi_name} not found in atlas")
        
        logger.info(f"Found {len(relevant_indices)} literature-relevant ROIs")
        
        # Get all connections involving these ROIs
        connection_names = self.get_connection_names()
        relevant_connections = []
        relevant_feature_indices = []
        
        feature_idx = 0
        for i in range(self.n_rois):
            for j in range(i + 1, self.n_rois):
                if i in relevant_indices or j in relevant_indices:
                    relevant_connections.append(connection_names[feature_idx])
                    relevant_feature_indices.append(feature_idx)
                feature_idx += 1
        
        logger.info(f"Found {len(relevant_connections)} connections involving relevant ROIs")
        
        return relevant_connections, relevant_feature_indices
    
    def plot_importance_heatmap(self, importances, output_dir='results'):
        """
        Visualize feature importances as ROI-ROI heatmap
        
        Args:
            importances: Feature importance scores (6670,)
            output_dir: Where to save plot
        """
        Path(output_dir).mkdir(exist_ok=True)
        
        # Reconstruct full matrix from upper triangular
        importance_matrix = np.zeros((self.n_rois, self.n_rois))
        
        idx = 0
        for i in range(self.n_rois):
            for j in range(i + 1, self.n_rois):
                importance_matrix[i, j] = importances[idx]
                importance_matrix[j, i] = importances[idx]
                idx += 1
        
        # Plot
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            importance_matrix,
            xticklabels=False,
            yticklabels=False,
            cmap='YlOrRd',
            cbar_kws={'label': 'Importance Score'}
        )
        plt.title('ROI-ROI Connection Importance for Schizophrenia Classification')
        plt.xlabel('ROI Index')
        plt.ylabel('ROI Index')
        
        output_path = Path(output_dir) / 'roi_importance_heatmap.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved heatmap to {output_path}")
        plt.close()
    
    def get_roi_feature_mask(self, roi_names):
        """
        Create feature mask for connections involving specific ROIs
        
        Args:
            roi_names: Set or list of ROI names to include
        
        Returns:
            Boolean mask of shape (6670,) for selecting relevant connections
        """
        logger.info(f"Creating feature mask for {len(roi_names)} ROIs...")
        
        # Find indices of the specified ROIs in the atlas
        relevant_indices = []
        for roi_name in roi_names:
            try:
                actual_idx = self.atlas_labels.index(roi_name)
                relevant_indices.append(actual_idx)
            except ValueError:
                logger.warning(f"ROI {roi_name} not found in atlas")
        
        logger.info(f"Found {len(relevant_indices)} ROIs in atlas")
        
        # Create mask for connections involving these ROIs
        mask = np.zeros(6670, dtype=bool)  # 116*115/2 = 6670 connections
        
        feature_idx = 0
        for i in range(self.n_rois):
            for j in range(i + 1, self.n_rois):
                # Include connection if either ROI is in our list
                if i in relevant_indices or j in relevant_indices:
                    mask[feature_idx] = True
                feature_idx += 1
        
        logger.info(f"Selected {mask.sum()}/{len(mask)} connections")
        
        return mask
    
    def create_feature_selection_mask(self, X, y, n_features=500, method='random_forest'):
        """
        Create boolean mask for feature selection
        
        Args:
            X: Training features
            y: Training labels
            n_features: Number of features to keep
            method: 'random_forest', 'f_classif', 'mutual_info', or 'literature'
        
        Returns:
            Boolean mask of shape (6670,)
        """
        mask = np.zeros(X.shape[1], dtype=bool)
        
        if method == 'literature':
            _, indices = self.get_literature_based_features()
        elif method == 'random_forest':
            _, indices = self.analyze_random_forest_importance(X, y, n_features)
        elif method == 'f_classif':
            _, indices = self.analyze_univariate_selection(X, y, n_features, 'f_classif')
        elif method == 'mutual_info':
            _, indices = self.analyze_univariate_selection(X, y, n_features, 'mutual_info')
        else:
            raise ValueError(f"Unknown method: {method}")
        
        mask[indices] = True
        logger.info(f"Created feature mask: keeping {mask.sum()}/{len(mask)} features")
        
        return mask


def main():
    """Example usage"""
    from nilearn import datasets
    
    # Get AAL atlas labels
    atlas = datasets.fetch_atlas_aal(version='SPM12')
    labels = atlas.labels
    
    # Create analyzer
    analyzer = ROIImportanceAnalyzer(labels)
    
    # Get literature-based features
    lit_connections, lit_indices = analyzer.get_literature_based_features()
    print(f"\nLiterature-based relevant connections: {len(lit_connections)}")
    print("Examples:")
    for conn in lit_connections[:10]:
        print(f"  - {conn}")


if __name__ == "__main__":
    main()
