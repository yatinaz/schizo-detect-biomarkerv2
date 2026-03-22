"""
Schizophrenia fMRI - v6 GNN
============================

Graph Neural Network classifier on 116-node AAL brain connectivity graphs.

Architecture
------------
  Input  : 116x116 FC matrix per subject (reconstructed from 6670-dim v5 cache)
  Graph  : 116 nodes (AAL ROIs), edges = top-K=20 per node by |FC|, undirected
  Node features : row i of FC matrix (116-dim) -- full FC profile of each ROI
  Layer 1 : GCNConv(116 -> 64) + BatchNorm + ReLU + Dropout(0.3)
  Layer 2 : GCNConv(64  -> 64) + BatchNorm + ReLU
  Readout : global_mean_pool -> Linear(64, 2)

Training
--------
  Same StratifiedKFold(5) + compound stratum as v5_multisite.
  ComBat harmonization (location+scale, fit on train fold only).
  AdamW  lr=0.001  weight_decay=1e-4
  Class-weighted cross-entropy (balanced)
  Early stopping on val AUC  patience=20
  100 epochs max

Baseline to beat: v5 LR  AUC=0.693 +/- 0.025

Output
------
  models/schizophrenia_fmri/gnn_v1.pth          -- production model
  models/fc_mlp_v6_gnn_{timestamp}.pth           -- versioned checkpoint
"""

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import sys
import json
import time
import warnings
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.nn.norm import BatchNorm as PyGBatchNorm

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score

from src.train.data_loading import (
    load_multi_dataset_labels,
    discover_functional_data,
    preprocess_all_subjects,
)
from src.train.training_utils import set_all_seeds, compute_class_weights

# ---------------------------------------------------------------------------
# Dataset config (reuse v5 REST-only: ds000030 + COBRE)
# ---------------------------------------------------------------------------

DATASET_CONFIGS = [
    {
        'dir':       PROJECT_ROOT / 'ds000030',
        'label_col': 'diagnosis',
        'label_map': {'CONTROL': 0, 'SCHZ': 1},
        'site':      'ds000030',
    },
    {
        'dir':       PROJECT_ROOT / 'cobre_bids',
        'label_col': 'diagnosis',
        'label_map': {'CONTROL': 0, 'SCHZ': 1},
        'site':      'cobre',
    },
]

CACHE_DIR    = PROJECT_ROOT / 'data' / 'cache_multisite'
MODELS_DIR   = PROJECT_ROOT / 'models' / 'schizophrenia_fmri'
MODELS_DIR.mkdir(parents=True, exist_ok=True)
(PROJECT_ROOT / 'models').mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

N_NODES    = 116          # AAL ROIs
N_FOLDS    = 5
SEED       = 42
K_EDGES    = 20           # top-K neighbours per node
HIDDEN_DIM = 64
DROPOUT    = 0.3
LR         = 1e-3
WD         = 1e-4
EPOCHS     = 100
PATIENCE   = 20
BATCH_SIZE = 16

# ---------------------------------------------------------------------------
# Self-contained ComBat (same as v5)
# ---------------------------------------------------------------------------

def combat_fit(X: np.ndarray, sites: list) -> dict:
    grand_mean = X.mean(axis=0)
    grand_std  = X.std(axis=0) + 1e-8
    site_params = {}
    for s in sorted(set(sites)):
        mask = np.array([si == s for si in sites])
        site_params[s] = {
            'mean': X[mask].mean(axis=0),
            'std':  X[mask].std(axis=0) + 1e-8,
        }
    return {'grand_mean': grand_mean, 'grand_std': grand_std, 'site_params': site_params}


def combat_transform(X: np.ndarray, sites: list, params: dict) -> np.ndarray:
    X_out = X.copy().astype(np.float64)
    for i, s in enumerate(sites):
        if s in params['site_params']:
            sm = params['site_params'][s]['mean']
            ss = params['site_params'][s]['std']
            X_out[i] = (X[i] - sm) / ss * params['grand_std'] + params['grand_mean']
    return X_out

# ---------------------------------------------------------------------------
# FC vector -> matrix -> PyG graph
# ---------------------------------------------------------------------------

# Pre-compute upper triangle indices once
_TRIU_IDX = np.triu_indices(N_NODES, k=1)   # (2, 6670)


def fc_vec_to_matrix(fc_vec: np.ndarray) -> np.ndarray:
    """Reconstruct symmetric 116x116 FC matrix from 6670-dim upper-triangle vector."""
    mat = np.zeros((N_NODES, N_NODES), dtype=np.float32)
    mat[_TRIU_IDX] = fc_vec
    mat = mat + mat.T   # symmetric; diagonal stays 0
    return mat


def fc_matrix_to_graph(fc_mat: np.ndarray, label: int, k: int = K_EDGES) -> Data:
    """
    Build a PyG Data object from a 116x116 FC matrix.

    Node features : row i of fc_mat  (shape [116, 116])
    Edges         : top-k per node by |FC|, undirected (both directions added)
    """
    n = N_NODES
    abs_fc = np.abs(fc_mat)

    # Build edge set: for each node pick top-k neighbours
    src_list, dst_list = [], []
    for i in range(n):
        row = abs_fc[i].copy()
        row[i] = -1.0          # exclude self-loops
        top_k_j = np.argpartition(row, -k)[-k:]
        for j in top_k_j:
            src_list.append(i);  dst_list.append(j)
            src_list.append(j);  dst_list.append(i)   # undirected

    # Deduplicate
    edge_set = set(zip(src_list, dst_list))
    if edge_set:
        edges = np.array(list(edge_set), dtype=np.int64)  # (E, 2)
        edge_index = torch.from_numpy(edges.T).long()      # (2, E)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)

    x = torch.from_numpy(fc_mat).float()    # (116, 116)
    y = torch.tensor([label], dtype=torch.long)
    return Data(x=x, edge_index=edge_index, y=y)


def build_graphs(fc_features: np.ndarray, labels: np.ndarray, k: int = K_EDGES):
    """Convert array of FC vectors to list of PyG Data objects."""
    graphs = []
    for fc_vec, lbl in zip(fc_features, labels):
        mat   = fc_vec_to_matrix(fc_vec)
        graph = fc_matrix_to_graph(mat, int(lbl), k=k)
        graphs.append(graph)
    return graphs

# ---------------------------------------------------------------------------
# GCN model
# ---------------------------------------------------------------------------

class BrainGCN(nn.Module):
    """
    2-layer GCN for brain connectivity graphs.

    Layer 1: GCNConv(116 -> hidden) + BatchNorm + ReLU + Dropout
    Layer 2: GCNConv(hidden -> hidden) + BatchNorm + ReLU
    Readout : global mean pool -> Linear(hidden, 2)
    """

    def __init__(self, in_channels: int = N_NODES, hidden: int = HIDDEN_DIM,
                 out_classes: int = 2, dropout: float = DROPOUT):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden)
        self.bn1   = PyGBatchNorm(hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.bn2   = PyGBatchNorm(hidden)
        self.drop  = dropout
        self.head  = nn.Linear(hidden, out_classes)

    def forward(self, x, edge_index, batch):
        # Layer 1
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.drop, training=self.training)
        # Layer 2
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        # Readout
        x = global_mean_pool(x, batch)    # (batch_size, hidden)
        return self.head(x)               # (batch_size, 2)

# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out  = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(out, batch.y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs, all_preds, all_labels = [], [], []
    for batch in loader:
        batch = batch.to(device)
        out   = model(batch.x, batch.edge_index, batch.batch)
        loss  = criterion(out, batch.y.view(-1))
        total_loss += loss.item() * batch.num_graphs
        probs = torch.softmax(out, dim=1)[:, 1]
        preds = out.argmax(dim=1)
        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch.y.view(-1).cpu().numpy())
    n = len(loader.dataset)
    avg_loss = total_loss / n
    acc  = accuracy_score(all_labels, all_preds)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = float('nan')
    return avg_loss, acc, auc, np.array(all_preds), np.array(all_labels)


def train_fold(train_graphs, val_graphs, y_tr, device, fold_i):
    """Train one GCN fold with early stopping on val AUC."""
    set_all_seeds(SEED + fold_i)

    # Class-weighted CE
    class_weights = compute_class_weights(y_tr).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    train_loader = PyGDataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = PyGDataLoader(val_graphs,   batch_size=BATCH_SIZE, shuffle=False)

    model = BrainGCN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=10, factor=0.5
    )

    best_auc        = -1.0
    best_state      = None
    patience_count  = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_auc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_auc)

        if (epoch % 20 == 0) or epoch == 1:
            print(f'    epoch {epoch:3d}  train_loss={train_loss:.4f}  '
                  f'val_acc={val_acc:.3f}  val_auc={val_auc:.3f}')

        if val_auc > best_auc:
            best_auc   = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f'    Early stopping at epoch {epoch}  (best val AUC={best_auc:.3f})')
                break

    model.load_state_dict(best_state)
    return model, best_auc

# ---------------------------------------------------------------------------
# Main experiment class
# ---------------------------------------------------------------------------

class V6GNNExperiment:
    """v6: GNN classifier on brain connectivity graphs (ds000030 + COBRE)."""

    def __init__(self, config: dict | None = None, config_path=None):
        self.config = config or {}

    # ── Data loading (same pipeline as v5) ─────────────────────────────────

    def load_data(self):
        dataset_configs = self.config.get('dataset_configs', DATASET_CONFIGS)
        cache_dir = Path(self.config.get('cache_dir', str(CACHE_DIR)))

        print('\nStep 1: Loading labels...')
        labels_df = load_multi_dataset_labels(dataset_configs)

        print('\nStep 2: Discovering functional data...')
        entries = discover_functional_data(
            dataset_dir=Path(dataset_configs[0]['dir']),
            labels_df=labels_df,
        )
        print(f'  Found {len(entries)} subjects')

        print('\nStep 3: Preprocessing / loading cache...')
        fc_features, labels, subject_ids, groups, sites = preprocess_all_subjects(
            entries,
            force_preprocess=self.config.get('force_preprocess', False),
            cache_dir=cache_dir,
        )
        return fc_features, labels, subject_ids, groups, sites

    # ── Full CV run ─────────────────────────────────────────────────────────

    def run(self) -> dict:
        print(f'\n{"="*70}')
        print('SCHIZOPHRENIA v6 -- GNN (BrainGCN, 2-layer)')
        print(f'K={K_EDGES} edges/node | hidden={HIDDEN_DIM} | {N_FOLDS}-fold CV')
        print(f'{"="*70}\n')

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'Device: {device}')

        # ── Load data ─────────────────────────────────────────────────────
        fc_features, labels, subject_ids, groups, sites = self.load_data()

        n_subj = len(labels)
        classes, counts = np.unique(labels, return_counts=True)
        class_dist = dict(zip(classes.tolist(), counts.tolist()))
        majority_baseline = float(max(counts) / n_subj)

        print(f'\nDataset summary:')
        print(f'  n_subjects : {n_subj}')
        print(f'  class dist : {class_dist}  (0=HC, 1=SZ)')
        print(f'  Majority baseline: {majority_baseline:.3f}')
        site_names = sorted(set(sites))
        for s in site_names:
            mask = np.array([si == s for si in sites])
            print(f'  {s}: HC={int(np.sum(labels[mask]==0))}, SZ={int(np.sum(labels[mask]==1))}')

        # ── Compound stratum for balanced CV ──────────────────────────────
        site_to_idx = {s: i for i, s in enumerate(site_names)}
        n_sites     = len(site_to_idx)
        site_indices = np.array([site_to_idx[s] for s in sites])
        strata = labels * n_sites + site_indices

        # ── 5-fold CV ─────────────────────────────────────────────────────
        print(f'\nStep 4: {N_FOLDS}-fold stratified CV (label x site stratum)...')
        print('-' * 60)

        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        sites_arr = np.array(sites)

        fold_aucs   = []
        fold_accs   = []
        fold_hcrecs = []
        fold_szrecs = []
        fold_models = []

        per_site_preds = {s: [] for s in site_names}
        per_site_probs = {s: [] for s in site_names}
        per_site_true  = {s: [] for s in site_names}

        for fold_i, (tr_idx, va_idx) in enumerate(skf.split(fc_features, strata)):
            print(f'\n  --- Fold {fold_i+1}/{N_FOLDS} ---')

            X_tr, X_va   = fc_features[tr_idx], fc_features[va_idx]
            y_tr, y_va   = labels[tr_idx],       labels[va_idx]
            sites_tr      = sites_arr[tr_idx].tolist()
            sites_va      = sites_arr[va_idx].tolist()

            print(f'    n_train={len(y_tr)}, n_val={len(y_va)}  '
                  f'train HC={int(np.sum(y_tr==0))}, SZ={int(np.sum(y_tr==1))}')

            # ComBat harmonization (fit on train only)
            cb_params = combat_fit(X_tr, sites_tr)
            X_tr_cb   = combat_transform(X_tr, sites_tr, cb_params).astype(np.float32)
            X_va_cb   = combat_transform(X_va, sites_va, cb_params).astype(np.float32)

            # Build graphs
            train_graphs = build_graphs(X_tr_cb, y_tr)
            val_graphs   = build_graphs(X_va_cb, y_va)

            print(f'    Graphs built: train={len(train_graphs)}, val={len(val_graphs)}'
                  f'  (edges/graph ~{train_graphs[0].num_edges})')

            # Train
            model, best_val_auc = train_fold(train_graphs, val_graphs, y_tr, device, fold_i)
            fold_models.append((fold_i, best_val_auc, model.state_dict()))

            # Final evaluation
            criterion = nn.CrossEntropyLoss()
            val_loader = PyGDataLoader(val_graphs, batch_size=BATCH_SIZE, shuffle=False)
            _, acc, auc, preds, _ = evaluate(model, val_loader, criterion, device)

            cm     = confusion_matrix(y_va, preds, labels=[0, 1])
            hc_rec = cm[0, 0] / max(cm[0].sum(), 1)
            sz_rec = cm[1, 1] / max(cm[1].sum(), 1)

            fold_aucs.append(auc)
            fold_accs.append(acc)
            fold_hcrecs.append(hc_rec)
            fold_szrecs.append(sz_rec)

            print(f'    Fold {fold_i+1} result:  Acc={acc:.3f}  AUC={auc:.3f}'
                  f'  HC-rec={hc_rec:.3f}  SZ-rec={sz_rec:.3f}')

            # Per-site accumulation
            for j, s in enumerate(sites_va):
                per_site_true[s].append(int(y_va[j]))
                per_site_preds[s].append(int(preds[j]))

        # ── Cross-validation summary ───────────────────────────────────────
        print(f'\n{"="*70}')
        print(f'CROSS-VALIDATION SUMMARY  ({N_FOLDS}-fold)')
        print(f'{"="*70}')
        print(f'  {"Fold":<6}  {"Acc":>6}  {"AUC":>6}  {"HC-rec":>7}  {"SZ-rec":>7}')
        for i, (acc, auc, hcr, szr) in enumerate(
                zip(fold_accs, fold_aucs, fold_hcrecs, fold_szrecs), 1):
            print(f'  Fold {i:<2}  {acc:>6.3f}  {auc:>6.3f}  {hcr:>7.3f}  {szr:>7.3f}')
        print(f'  {"─"*48}')
        mean_auc = float(np.mean(fold_aucs))
        std_auc  = float(np.std(fold_aucs))
        mean_acc = float(np.mean(fold_accs))
        std_acc  = float(np.std(fold_accs))
        print(f'  Mean    {mean_acc:>6.3f}+-{std_acc:.3f}  {mean_auc:>6.3f}+-{std_auc:.3f}'
              f'  {np.mean(fold_hcrecs):>7.3f}  {np.mean(fold_szrecs):>7.3f}')
        print(f'\n  Majority-class baseline: {majority_baseline:.3f}')
        print(f'  v5 LR baseline AUC     : 0.693')
        delta = mean_auc - 0.693
        sign  = '+' if delta >= 0 else ''
        print(f'  GNN vs v5 LR           : {sign}{delta:.3f}')

        # ── Per-site breakdown ─────────────────────────────────────────────
        print(f'\n{"="*70}')
        print('PER-SITE ACCURACY BREAKDOWN')
        print(f'{"="*70}')
        for s in site_names:
            y_true_s = np.array(per_site_true[s])
            y_pred_s = np.array(per_site_preds[s])
            if len(y_true_s) == 0:
                continue
            acc_s = accuracy_score(y_true_s, y_pred_s)
            cm_s  = confusion_matrix(y_true_s, y_pred_s, labels=[0, 1])
            hcr_s = cm_s[0, 0] / max(cm_s[0].sum(), 1)
            szr_s = cm_s[1, 1] / max(cm_s[1].sum(), 1)
            try:
                auc_s = roc_auc_score(y_true_s, y_pred_s)
            except ValueError:
                auc_s = float('nan')
            print(f'\n  Site: {s}  (n={len(y_true_s)}, '
                  f'HC={int(np.sum(y_true_s==0))}, SZ={int(np.sum(y_true_s==1))})')
            print(f'    Acc={acc_s:.3f}  AUC={auc_s:.3f}  '
                  f'HC-rec={hcr_s:.3f}  SZ-rec={szr_s:.3f}')

        # ── Save best-fold model ───────────────────────────────────────────
        best_fold_i, best_fold_auc, best_state = max(fold_models, key=lambda t: t[1])
        print(f'\nSaving best fold ({best_fold_i+1}, AUC={best_fold_auc:.3f}) model...')

        # Reconstruct model with best weights
        best_model = BrainGCN().to(device)
        best_model.load_state_dict(best_state)

        timestamp    = int(time.time())
        versioned    = PROJECT_ROOT / 'models' / f'fc_mlp_v6_gnn_{timestamp}.pth'
        production   = MODELS_DIR / 'gnn_v1.pth'

        checkpoint = {
            'model_state_dict': best_state,
            'architecture': {
                'in_channels': N_NODES,
                'hidden':      HIDDEN_DIM,
                'out_classes': 2,
                'dropout':     DROPOUT,
                'k_edges':     K_EDGES,
            },
            'metrics': {
                'mean_auc': mean_auc,
                'std_auc':  std_auc,
                'mean_acc': mean_acc,
                'std_acc':  std_acc,
                'fold_aucs': fold_aucs,
            },
            'best_fold':    best_fold_i + 1,
            'n_subjects':   n_subj,
            'version':      'v6_gnn',
        }

        torch.save(checkpoint, versioned)
        torch.save(checkpoint, production)
        print(f'  Versioned : {versioned}')
        print(f'  Production: {production}')

        # Save config JSON alongside production model
        config_out = {
            'model_type':   'BrainGCN',
            'version':      'v6_gnn',
            'n_nodes':      N_NODES,
            'k_edges':      K_EDGES,
            'hidden_dim':   HIDDEN_DIM,
            'in_channels':  N_NODES,
            'mean_auc':     round(mean_auc, 4),
        }
        with open(MODELS_DIR / 'gnn_config.json', 'w') as f:
            json.dump(config_out, f, indent=2)

        print(f'\n{"="*70}')
        print('EXPERIMENT COMPLETE')
        print(f'{"="*70}')

        return {
            'version_id': f'schizophrenia_v6_gnn',
            'metrics': {
                'test_acc': mean_acc,
                'test_auc': mean_auc,
            },
            'fold_aucs':  fold_aucs,
            'mean_auc':   mean_auc,
            'std_auc':    std_auc,
        }


# ---------------------------------------------------------------------------

def main():
    experiment = V6GNNExperiment()
    return experiment.run()


if __name__ == '__main__':
    main()
