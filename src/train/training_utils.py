"""
Training Utilities
Shared functions for data splitting, DataLoader creation, and training helpers
"""

import os
import random
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, classification_report, confusion_matrix


def create_data_splits(X, y, subject_ids, groups, test_size=0.15, val_size=0.15, random_seed=42):
    """
    Split data into train/val/test sets with stratification
    
    Args:
        X: Features (n_subjects, n_features)
        y: Labels (n_subjects,)
        subject_ids: List of subject IDs
        groups: List of group names
        test_size: Proportion for test set
        val_size: Proportion for validation set (from remaining after test)
        random_seed: Random seed for reproducibility
    
    Returns:
        Dictionary with train/val/test splits
    """
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test, ids_temp, ids_test, grp_temp, grp_test = train_test_split(
        X, y, subject_ids, groups,
        test_size=test_size,
        stratify=y,
        random_state=random_seed
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val, ids_train, ids_val, grp_train, grp_val = train_test_split(
        X_temp, y_temp, ids_temp, grp_temp,
        test_size=val_size_adjusted,
        stratify=y_temp,
        random_state=random_seed
    )
    
    print(f"{'='*70}")
    print(f"DATA SPLITS")
    print(f"{'='*70}")
    print(f"Training set:   {len(X_train)} subjects (Class 0: {np.sum(y_train==0)}, Class 1: {np.sum(y_train==1)})")
    print(f"Validation set: {len(X_val)} subjects (Class 0: {np.sum(y_val==0)}, Class 1: {np.sum(y_val==1)})")
    print(f"Test set:       {len(X_test)} subjects (Class 0: {np.sum(y_test==0)}, Class 1: {np.sum(y_test==1)})")
    print()
    
    return {
        'X_train': X_train, 'y_train': y_train, 'ids_train': ids_train, 'grp_train': grp_train,
        'X_val': X_val, 'y_val': y_val, 'ids_val': ids_val, 'grp_val': grp_val,
        'X_test': X_test, 'y_test': y_test, 'ids_test': ids_test, 'grp_test': grp_test
    }


def create_dataloaders(splits, batch_size=16):
    """
    Create PyTorch DataLoaders for train/val/test
    
    Args:
        splits: Dictionary with train/val/test data splits
        batch_size: Batch size for DataLoaders
        
    Returns:
        train_loader, val_loader, test_loader
    """
    train_dataset = TensorDataset(
        torch.FloatTensor(splits['X_train']),
        torch.LongTensor(splits['y_train'])
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(splits['X_val']),
        torch.LongTensor(splits['y_val'])
    )
    test_dataset = TensorDataset(
        torch.FloatTensor(splits['X_test']),
        torch.LongTensor(splits['y_test'])
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader


def compute_class_weights(y_train):
    """
    Compute class weights for imbalanced data
    
    Args:
        y_train: Training labels (n_samples,)
        
    Returns:
        Tensor: Class weights for loss function
    """
    class_counts = np.bincount(y_train)
    total = len(y_train)
    weights = total / (len(class_counts) * class_counts)
    return torch.FloatTensor(weights)


def set_all_seeds(seed=42):
    """Set random seeds for full reproducibility across torch, numpy, and random"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def scale_features(X_train, X_val=None, X_test=None):
    """
    StandardScaler fit on training data only, applied to all splits.
    Prevents data leakage from test/val statistics.

    Args:
        X_train: Training features (n_train, n_features)
        X_val: Optional validation features
        X_test: Optional test features

    Returns:
        Scaled versions of provided arrays + the fitted scaler
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    result = [X_train_scaled]
    if X_val is not None:
        result.append(scaler.transform(X_val))
    if X_test is not None:
        result.append(scaler.transform(X_test))
    result.append(scaler)

    return tuple(result)


def train_single_fold(model, train_loader, val_loader, device, config, fold_num=None):
    """
    Train a model for one fold with early stopping.

    Args:
        model: PyTorch model
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        device: 'cpu' or 'cuda'
        config: Dict with 'epochs', 'learning_rate', 'weight_decay', 'patience'
        fold_num: Optional fold number for logging

    Returns:
        model (best state loaded), training history list
    """
    n_epochs = config.get('epochs', 100)
    lr = config.get('learning_rate', 0.0001)
    weight_decay = config.get('weight_decay', 1e-4)
    patience = config.get('patience', 20)

    # Compute class weights from training data
    train_labels = []
    for _, labels in train_loader:
        train_labels.extend(labels.numpy())
    class_weights = compute_class_weights(np.array(train_labels))

    criterion = torch.nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5
    )

    fold_label = f"Fold {fold_num}" if fold_num is not None else "Training"

    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    history = []

    for epoch in range(n_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= len(train_loader)
        train_acc = train_correct / train_total

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(device), labels.to(device)
                outputs = model(features)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = val_correct / val_total

        scheduler.step(val_loss)

        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss, 'train_acc': train_acc,
            'val_loss': val_loss, 'val_acc': val_acc
        })

        # Print progress every 20 epochs
        if (epoch + 1) % 20 == 0:
            print(f"  [{fold_label}] Epoch {epoch+1:3d}/{n_epochs}: "
                  f"train_acc={train_acc:.3f}, val_acc={val_acc:.3f}, val_loss={val_loss:.4f}")

        # Early stopping on val loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  [{fold_label}] Early stopping at epoch {epoch+1}")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, history


def evaluate_model(model, data_loader, device):
    """
    Evaluate model and return comprehensive metrics.

    Args:
        model: Trained PyTorch model
        data_loader: DataLoader to evaluate on
        device: 'cpu' or 'cuda'

    Returns:
        Dict with accuracy, auc, f1, predictions, probabilities, labels,
        confusion_matrix, classification_report
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for features, labels in data_loader:
            features = features.to(device)
            outputs = model(features)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy()[:, 1])

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = np.mean(all_preds == all_labels)

    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0

    f1 = f1_score(all_labels, all_preds, average='weighted')
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, digits=4, output_dict=True)

    return {
        'accuracy': accuracy,
        'auc': auc,
        'f1': f1,
        'predictions': all_preds,
        'probabilities': all_probs,
        'labels': all_labels,
        'confusion_matrix': cm,
        'classification_report': report
    }
