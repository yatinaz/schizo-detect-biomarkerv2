"""
Parkinson's Disease fMRI — v1.1 (Site-Leakage Fix)
====================================================

Problem with v1.0
-----------------
100% accuracy = data leakage.  Healthy controls (HC) come from ds004302
(schizophrenia dataset) and Parkinson's Disease patients (PD) from ds004392.
The model learned scanner/site differences instead of disease signal.

This experiment
---------------
Step 1 — Confirm leakage: train Logistic Regression to predict SITE (0/1)
         from FC features.  If AUC > 0.75 → leakage confirmed.

Step 2 — Remove site effects via ComBat harmonization (neuroHarmonize).
         Diagnosis is passed as a biological covariate so disease signal
         is preserved while scanner differences are regressed out.
         After harmonisation, re-check site-prediction AUC (target < 0.6).

         ⚠ CAVEAT: When ALL HC belong to site-0 and ALL PD to site-1 the
         site and disease labels are perfectly confounded.  ComBat with a
         diagnosis covariate makes a best-effort separation, but results
         must be interpreted with caution.  A properly mixed HC pool is
         the real fix; see the flag at the end of run().

Step 3 — Replace MLP with SVM (RBF) + Logistic Regression (ElasticNet).
         StratifiedKFold(5) on disease label.
         Report per-class accuracy, ROC-AUC, confusion matrix.
         Save best model with suffix v1.1.

Hard constraint
---------------
FCMLPInference interface unchanged: input FC vector → output dict with
  {predicted_class, predicted_label, probabilities, confidence}.
"""

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import sys
import json
import pickle
import time
import warnings
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    accuracy_score
)
from sklearn.pipeline import Pipeline

import torch

from src.train.data_loading import (
    load_dataset_labels,
    discover_functional_data,
    preprocess_all_subjects,
)
from src.train.components.feature_selectors import ROIImportanceAnalyzer
from nilearn import datasets


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _default_parkinson_rois():
    return {
        'Precentral_L', 'Precentral_R',
        'Postcentral_L', 'Postcentral_R',
        'Paracentral_Lobule_L', 'Paracentral_Lobule_R',
        'Supp_Motor_Area_L', 'Supp_Motor_Area_R',
        'Putamen_L', 'Putamen_R',
        'Caudate_L', 'Caudate_R',
        'Pallidum_L', 'Pallidum_R',
        'Thalamus_L', 'Thalamus_R',
        'Frontal_Sup_L', 'Frontal_Sup_R',
        'Frontal_Mid_L', 'Frontal_Mid_R',
        'Precuneus_L', 'Precuneus_R',
        'Cingulum_Post_L', 'Cingulum_Post_R',
        'Angular_L', 'Angular_R',
        'Cerebelum_Crus1_L', 'Cerebelum_Crus1_R',
        'Cerebelum_Crus2_L', 'Cerebelum_Crus2_R',
        'Cerebelum_6_L', 'Cerebelum_6_R',
        'Cerebelum_4_5_L', 'Cerebelum_4_5_R',
        'Temporal_Sup_L', 'Temporal_Sup_R',
        'Temporal_Mid_L', 'Temporal_Mid_R',
        'Hippocampus_L', 'Hippocampus_R',
    }


def _check_site_leakage(X: np.ndarray, sites: np.ndarray, label: str = "") -> float:
    """
    Train a logistic regression to predict SITE from FC features.
    Returns cross-validated ROC-AUC.  AUC > 0.75 → site leakage.
    """
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(max_iter=1000, C=0.1, solver='lbfgs')),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    site_probs = cross_val_predict(pipe, X, sites, cv=cv, method='predict_proba')
    auc = roc_auc_score(sites, site_probs[:, 1])
    tag = f" [{label}]" if label else ""
    print(f"  Site-prediction AUC{tag}: {auc:.4f}  "
          f"({'LEAKAGE CONFIRMED' if auc > 0.75 else 'OK'})")
    return auc


def _harmonize(X: np.ndarray, sites: np.ndarray, labels: np.ndarray):
    """
    Apply ComBat harmonization via neuroHarmonize.
    Returns (X_harmonized, harmonize_model).

    diagnosis is passed as a biological covariate so ComBat preserves
    disease signal while removing scanner/site differences.

    If neuroHarmonize is not installed, returns (X, None) with a warning.
    """
    try:
        from neuroHarmonize import harmonizationLearn
    except ImportError:
        warnings.warn(
            "neuroHarmonize not found.  Install with: pip install neuroHarmonize\n"
            "Skipping harmonization — site leakage will NOT be removed.",
            RuntimeWarning,
        )
        return X, None

    covars = pd.DataFrame({
        'SITE': sites.astype(str),     # neuroHarmonize needs string site labels
        'diagnosis': labels.astype(int),
    })

    print("  Running ComBat harmonization (SITE + diagnosis covariate)…")
    print("  ⚠ NOTE: HC and PD sites are perfectly confounded.  "
          "ComBat will make a best-effort correction.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, X_harmonized = harmonizationLearn(X.copy(), covars)

    print(f"  Harmonization complete.  Output shape: {X_harmonized.shape}")
    return X_harmonized, model


# ---------------------------------------------------------------------------
# Main experiment class
# ---------------------------------------------------------------------------

class ParkinsonV2Experiment:
    """
    Parkinson's v1.1: site-leakage fix → SVM/LR with ComBat harmonization.
    """

    def __init__(self, config: dict):
        self.config = config

    # ── Data loading ───────────────────────────────────────────────────────

    def load_data(self):
        """
        Load HC (site=0, from ds004302) and PD (site=1, from ds004392).
        Returns: fc_features, labels, sites, subject_ids
        """
        schizo_data_dir = Path(
            self.config.get('dataset', {}).get(
                'schizo_data_dir', PROJECT_ROOT / "ds004302-1.0.1"
            )
        )
        pd_data_dir = Path(
            self.config.get('dataset', {}).get(
                'data_dir', PROJECT_ROOT / "data" / "parkinson_fmri"
            )
        )

        # ── Healthy Controls (site 0) ──────────────────────────────────────
        print(f"  Loading HC from: {schizo_data_dir}")
        schizo_labels_df = load_dataset_labels(schizo_data_dir,
                                               dataset_type='schizophrenia')
        hc_labels_df = schizo_labels_df[schizo_labels_df['label'] == 0].copy()
        hc_entries = discover_functional_data(schizo_data_dir, hc_labels_df)
        print(f"    ✓ {len(hc_entries)} HC subjects")

        # ── Parkinson's Patients (site 1) ──────────────────────────────────
        print(f"  Loading PD from: {pd_data_dir}")
        pd_participants_df = pd.read_csv(pd_data_dir / "participants.tsv", sep='\t')
        pd_labels_df = pd.DataFrame({
            'subject_id': pd_participants_df['participant_id'],
            'label': 1,
            'group': 'PD',
        })
        pd_entries = discover_functional_data(pd_data_dir, pd_labels_df)
        print(f"    ✓ {len(pd_entries)} PD subjects")

        # ── Preprocess ─────────────────────────────────────────────────────
        combined_entries = hc_entries + pd_entries
        fc_features, labels, subject_ids, groups, sites = preprocess_all_subjects(
            combined_entries,
            force_preprocess=False,
            cache_dir=PROJECT_ROOT / "data" / "cache" / "parkinson_combined",
        )

        # ── Build site array (HC=0, PD=1, same as disease label here) ─────
        n_hc = np.sum(labels == 0)
        n_pd = np.sum(labels == 1)
        # Re-derive site from label order (HC loaded first → labels 0 are site 0)
        sites = labels.copy()  # HC=0 → site ds004302; PD=1 → site ds004392

        print(f"\n  Dataset summary:")
        print(f"    HC  (site ds004302): {n_hc}")
        print(f"    PD  (site ds004392): {n_pd}")
        print(f"    Total subjects: {len(labels)}")
        print(f"    FC features: {fc_features.shape[1]}")

        return fc_features, labels, sites, subject_ids

    # ── Feature selection ──────────────────────────────────────────────────

    def apply_feature_selection(self, fc_features: np.ndarray):
        """Apply Parkinson's-relevant ROI feature mask (deterministic)."""
        atlas = datasets.fetch_atlas_aal(version='SPM12')
        analyzer = ROIImportanceAnalyzer(atlas.labels)
        parkinson_rois = _default_parkinson_rois()
        feature_mask = analyzer.get_roi_feature_mask(parkinson_rois)
        fc_selected = fc_features[:, feature_mask]
        print(f"  Feature selection: {fc_features.shape[1]} → {fc_selected.shape[1]} features")
        return fc_selected, feature_mask

    # ── CV with SVM + LR ──────────────────────────────────────────────────

    def run_cv(self, X: np.ndarray, y: np.ndarray):
        """
        5-fold stratified CV.  Evaluates SVM (RBF) and LR (ElasticNet).
        Returns per-fold metrics and the best model type string.
        """
        n_folds = self.config.get('cv', {}).get('n_folds', 5)
        seed = self.config.get('dataset', {}).get('random_seed', 42)
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

        results = {
            'svm': {'acc': [], 'auc': [], 'hc_recall': [], 'pd_recall': [], 'cms': []},
            'lr':  {'acc': [], 'auc': [], 'hc_recall': [], 'pd_recall': [], 'cms': []},
        }

        print(f"\n  Running {n_folds}-fold stratified CV…")
        for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
            X_tr, X_va = X[tr_idx], X[va_idx]
            y_tr, y_va = y[tr_idx], y[va_idx]

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_va_s = scaler.transform(X_va)

            # SVM (RBF kernel) — best for high-dim small-N
            svm = SVC(kernel='rbf', C=1.0, gamma='scale',
                      probability=True, random_state=seed)
            svm.fit(X_tr_s, y_tr)
            svm_probs = svm.predict_proba(X_va_s)[:, 1]
            svm_preds = svm.predict(X_va_s)

            # LR + ElasticNet (l1_ratio=0.5)
            lr = LogisticRegression(
                penalty='elasticnet', solver='saga',
                l1_ratio=0.5, C=1.0, max_iter=2000, random_state=seed
            )
            lr.fit(X_tr_s, y_tr)
            lr_probs = lr.predict_proba(X_va_s)[:, 1]
            lr_preds = lr.predict(X_va_s)

            for tag, preds, probs in [('svm', svm_preds, svm_probs),
                                      ('lr',  lr_preds,  lr_probs)]:
                cm = confusion_matrix(y_va, preds, labels=[0, 1])
                hc_recall = cm[0, 0] / max(cm[0].sum(), 1)
                pd_recall = cm[1, 1] / max(cm[1].sum(), 1)
                try:
                    auc = roc_auc_score(y_va, probs)
                except Exception:
                    auc = 0.5
                results[tag]['acc'].append(accuracy_score(y_va, preds))
                results[tag]['auc'].append(auc)
                results[tag]['hc_recall'].append(hc_recall)
                results[tag]['pd_recall'].append(pd_recall)
                results[tag]['cms'].append(cm)

            print(f"    Fold {fold_i+1}: "
                  f"SVM acc={results['svm']['acc'][-1]:.3f} "
                  f"AUC={results['svm']['auc'][-1]:.3f} | "
                  f"LR  acc={results['lr']['acc'][-1]:.3f} "
                  f"AUC={results['lr']['auc'][-1]:.3f}")

        # Summary
        print(f"\n  {'─'*60}")
        print(f"  {'Model':<6}  {'Acc':>8}  {'AUC':>8}  {'HC rec':>8}  {'PD rec':>8}")
        print(f"  {'─'*60}")
        for tag in ('svm', 'lr'):
            r = results[tag]
            print(f"  {tag.upper():<6}  "
                  f"{np.mean(r['acc']):>8.3f}  "
                  f"{np.mean(r['auc']):>8.3f}  "
                  f"{np.mean(r['hc_recall']):>8.3f}  "
                  f"{np.mean(r['pd_recall']):>8.3f}")

        # Aggregated confusion matrices
        for tag in ('svm', 'lr'):
            agg_cm = np.sum(results[tag]['cms'], axis=0)
            print(f"\n  Aggregated CM ({tag.upper()}):")
            print(f"             Pred HC  Pred PD")
            print(f"  True HC     {agg_cm[0,0]:5d}    {agg_cm[0,1]:5d}")
            print(f"  True PD     {agg_cm[1,0]:5d}    {agg_cm[1,1]:5d}")

        # Pick best by mean AUC
        best = 'svm' if np.mean(results['svm']['auc']) >= np.mean(results['lr']['auc']) else 'lr'
        print(f"\n  Best model: {best.upper()} "
              f"(mean AUC={np.mean(results[best]['auc']):.3f})")
        return results, best

    # ── Final model training ───────────────────────────────────────────────

    def train_final_model(self, X: np.ndarray, y: np.ndarray, model_type: str):
        """
        Retrain chosen model on the full harmonised dataset.
        Returns (model, scaler).
        """
        seed = self.config.get('dataset', {}).get('random_seed', 42)
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X)

        if model_type == 'svm':
            model = SVC(kernel='rbf', C=1.0, gamma='scale',
                        probability=True, random_state=seed)
        else:
            model = LogisticRegression(
                penalty='elasticnet', solver='saga',
                l1_ratio=0.5, C=1.0, max_iter=2000, random_state=seed
            )
        model.fit(X_s, y)
        return model, scaler

    # ── Save ───────────────────────────────────────────────────────────────

    def save_model(self,
                   model,
                   scaler: StandardScaler,
                   feature_mask: np.ndarray,
                   cv_metrics: dict,
                   model_type: str,
                   model_dir: Path):
        """Save sklearn checkpoint in FCMLPInference-compatible format."""
        model_dir.mkdir(parents=True, exist_ok=True)

        mean_acc = float(np.mean(cv_metrics[model_type]['acc']))
        mean_auc = float(np.mean(cv_metrics[model_type]['auc']))
        timestamp = int(time.time())

        checkpoint = {
            'model_backend': 'sklearn',
            'model_type': model_type.upper(),
            'sklearn_model': pickle.dumps(model),
            'scaler': pickle.dumps(scaler),
            'pca': None,
            'feature_mask': feature_mask.tolist(),
            'second_mask': None,
            'class_names': ['healthy', 'parkinson'],
            'model_config': {
                'model_type': model_type.upper(),
                'n_classes': 2,
                'input_dim': int(feature_mask.sum()),
            },
            'cv_metrics': {
                'n_folds': 5,
                'acc_mean': mean_acc,
                'acc_std': float(np.std(cv_metrics[model_type]['acc'])),
                'auc_mean': mean_auc,
                'auc_std': float(np.std(cv_metrics[model_type]['auc'])),
                'hc_recall_mean': float(np.mean(cv_metrics[model_type]['hc_recall'])),
                'pd_recall_mean': float(np.mean(cv_metrics[model_type]['pd_recall'])),
            },
            'experiment': 'parkinson_v1.1_site_leakage_fix',
            'timestamp': datetime.now().isoformat(),
        }

        # Versioned copy
        versioned_path = model_dir / f"fc_mlp_v1.1_{model_type}_{timestamp}.pth"
        torch.save(checkpoint, versioned_path)
        print(f"\n  ✅ Versioned model saved: {versioned_path}")

        # Production copy (what the API loads)
        prod_dir = PROJECT_ROOT / "models" / "parkinson_fmri"
        prod_dir.mkdir(parents=True, exist_ok=True)
        prod_path = prod_dir / "fc_mlp.pth"
        torch.save(checkpoint, prod_path)
        print(f"  ✅ Production model saved: {prod_path}")

        # Config JSON
        config_json = {
            'model_type': model_type.upper(),
            'backend': 'sklearn',
            'task': 'parkinson_disease_detection',
            'input_type': 'functional_connectivity',
            'atlas': 'AAL116',
            'classes': ['healthy', 'parkinson'],
            'version': 'v1.1',
            'cv_accuracy': mean_acc,
            'cv_auc': mean_auc,
            'trained_date': datetime.now().isoformat(),
            'note': (
                'ComBat harmonization applied to address ds004302/ds004392 '
                'site confound.  HC and PD sites are perfectly confounded; '
                'results should be validated with a mixed-site dataset.'
            ),
        }
        config_path = prod_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config_json, f, indent=2)
        print(f"  ✅ Config saved: {config_path}")

    # ── Full pipeline ──────────────────────────────────────────────────────

    def run(self) -> dict:
        MAJORITY_BASELINE = 0.0  # will be computed from data

        print(f"\n{'='*70}")
        print("PARKINSON'S v1.1 — SITE LEAKAGE FIX")
        print(f"{'='*70}\n")

        # ── Step 1: Load data ──────────────────────────────────────────────
        print("Step 1: Loading data…")
        print("-" * 60)
        fc_features, labels, sites, subject_ids = self.load_data()

        n_hc = int(np.sum(labels == 0))
        n_pd = int(np.sum(labels == 1))
        n_total = len(labels)
        MAJORITY_BASELINE = max(n_hc, n_pd) / n_total

        print(f"\n  Class distribution: HC={n_hc} ({100*n_hc/n_total:.1f}%), "
              f"PD={n_pd} ({100*n_pd/n_total:.1f}%)")
        print(f"  Majority-class baseline: {MAJORITY_BASELINE:.3f}")

        # ── Step 2: Site leakage check ─────────────────────────────────────
        print("\nStep 2: Site leakage diagnosis…")
        print("-" * 60)
        print("  Training logistic regression to predict SITE from FC features…")
        site_auc_before = _check_site_leakage(fc_features, sites, "before harmonization")

        leakage_confirmed = site_auc_before > 0.75
        print(f"  → Leakage confirmed: {leakage_confirmed}")

        # ── Step 3: ComBat harmonization ───────────────────────────────────
        harmonize_model = None
        if leakage_confirmed:
            print("\nStep 3: ComBat harmonization…")
            print("-" * 60)
            fc_features, harmonize_model = _harmonize(fc_features, sites, labels)
            site_auc_after = _check_site_leakage(fc_features, sites, "after harmonization")
            if site_auc_after > 0.6:
                print(f"\n  ⚠ WARNING: Site AUC still {site_auc_after:.3f} > 0.6 after harmonization.")
                print("  This is expected when site and disease label are perfectly confounded.")
                print("  The ComBat correction is approximate.  A proper mixed-site HC pool")
                print("  is required for reliable Parkinson's vs HC classification.\n")
        else:
            print("\nStep 3: Site leakage not confirmed (AUC ≤ 0.75) — skipping harmonization.")
            site_auc_after = site_auc_before

        # ── Step 4: Feature selection ──────────────────────────────────────
        print("\nStep 4: Feature selection (Parkinson's ROI mask)…")
        print("-" * 60)
        fc_selected, feature_mask = self.apply_feature_selection(fc_features)

        # ── Step 5: Cross-validation ───────────────────────────────────────
        print("\nStep 5: 5-fold stratified cross-validation…")
        print("-" * 60)
        cv_metrics, best_model_type = self.run_cv(fc_selected, labels)

        best_mean_acc = float(np.mean(cv_metrics[best_model_type]['acc']))
        best_mean_auc = float(np.mean(cv_metrics[best_model_type]['auc']))

        # ── Step 6: Retrain on full data ───────────────────────────────────
        print("\nStep 6: Retraining best model on full dataset…")
        print("-" * 60)
        final_model, final_scaler = self.train_final_model(
            fc_selected, labels, best_model_type
        )
        print(f"  Model type : {best_model_type.upper()}")
        print(f"  CV Accuracy: {best_mean_acc:.3f}")
        print(f"  CV AUC     : {best_mean_auc:.3f}")

        # ── Step 7: Save ───────────────────────────────────────────────────
        print("\nStep 7: Saving model…")
        print("-" * 60)
        model_dir = PROJECT_ROOT / "models" / "experiments" / "parkinson_fmri"
        self.save_model(
            final_model, final_scaler, feature_mask,
            cv_metrics, best_model_type, model_dir
        )

        # ── Final summary ──────────────────────────────────────────────────
        print(f"\n{'='*70}")
        print("PARKINSON'S v1.1 — RESULTS")
        print(f"{'='*70}")
        print(f"  Site AUC before harmonization : {site_auc_before:.4f}")
        print(f"  Site AUC after  harmonization : {site_auc_after:.4f}")
        print(f"  Best model                    : {best_model_type.upper()}")
        print(f"  CV Accuracy (5-fold)          : {best_mean_acc:.3f}")
        print(f"  CV AUC     (5-fold)           : {best_mean_auc:.3f}")
        print(f"  Majority-class baseline       : {MAJORITY_BASELINE:.3f}")

        if best_mean_auc < 0.65:
            print(f"\n  🚩 FLAG: AUC {best_mean_auc:.3f} < 0.65 after harmonization.")
            print("     The HC pool (HC drawn from a schizophrenia dataset, ds004302)")
            print("     is too small and/or mismatched for reliable Parkinson's classification.")
            print("     RECOMMENDATION: obtain a proper age-matched HC cohort scanned")
            print("     on the same scanner as the PD patients (ds004392).")

        print(f"\n{'='*70}")
        print("EXPERIMENT COMPLETE")
        print(f"{'='*70}\n")

        return {
            'site_auc_before': site_auc_before,
            'site_auc_after': site_auc_after,
            'best_model_type': best_model_type,
            'cv_metrics': cv_metrics,
            'mean_acc': best_mean_acc,
            'mean_auc': best_mean_auc,
        }


# ---------------------------------------------------------------------------

def main():
    config = {
        'dataset': {
            'data_dir':       str(PROJECT_ROOT / "data" / "parkinson_fmri"),
            'schizo_data_dir': str(PROJECT_ROOT / "ds004302-1.0.1"),
            'random_seed': 42,
        },
        'cv': {'n_folds': 5},
    }
    experiment = ParkinsonV2Experiment(config)
    return experiment.run()


if __name__ == '__main__':
    main()
