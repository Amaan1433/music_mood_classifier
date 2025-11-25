#!/usr/bin/env python3
"""Converted music-mood-classification notebook -> script.

This script extracts features from `dataset/` and trains RandomForest, XGBoost and SVM
for comparison, computing accuracy/precision/recall/f1 for train and test splits and
producing line and bar plots for comparison.

Run with the project venv Python:
  .venv/bin/python music_mood_classification_converted.py
"""
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

from feature_extractor import extract_features


def extract_dataset(root: Path, out_csv: Path) -> pd.DataFrame:
    rows = []
    files = sorted(root.rglob('*.wav'))
    print(f'Found {len(files)} files under {root}')
    for f in files:
        label = f.parent.name
        try:
            feats = extract_features(str(f))
        except Exception as e:
            print('feature extract failed for', f, e)
            continue
        row = {'file': str(f), 'label': label}
        row.update(feats)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


def train_models(df: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)

    feat_cols = [c for c in df.columns if c not in ('file', 'label')]
    X = df[feat_cols].fillna(0.0).values
    le = LabelEncoder()
    y = le.fit_transform(df['label'].values)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),
    }
    if XGBClassifier is not None:
        models['XGBoost'] = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)

    records = []
    for name, m in models.items():
        print('Training', name)
        m.fit(X_train_s, y_train)
        joblib.dump({'model': m, 'scaler': scaler, 'label_encoder': le, 'feature_names': feat_cols}, models_dir / f'{name.lower()}.joblib')
        for split, Xs, ys in [('train', X_train_s, y_train), ('test', X_test_s, y_test)]:
            preds = m.predict(Xs)
            acc = accuracy_score(ys, preds)
            prec, rec, f1, _ = precision_recall_fscore_support(ys, preds, average='weighted', zero_division=0)
            records.append({'model': name, 'split': split, 'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1})

    res = pd.DataFrame(records)
    res.to_csv(out_dir / 'classifier_metrics.csv', index=False)
    
    # Print evaluation metrics
    print('\n' + '='*80)
    print('EVALUATION METRICS RESULTS')
    print('='*80)
    for model_name in res['model'].unique():
        print(f'\n{model_name}:')
        model_data = res[res['model'] == model_name]
        for split in ['train', 'test']:
            split_data = model_data[model_data['split'] == split].iloc[0]
            print(f'  {split.upper():5s} - Accuracy: {split_data["accuracy"]:.4f}, Precision: {split_data["precision"]:.4f}, Recall: {split_data["recall"]:.4f}, F1: {split_data["f1"]:.4f}')
    print('='*80 + '\n')
    
    # Find best model based on test F1 score
    test_results = res[res['split'] == 'test'].copy()
    best_idx = test_results['f1'].idxmax()
    best_model_name = test_results.loc[best_idx, 'model']
    best_f1 = test_results.loc[best_idx, 'f1']
    best_accuracy = test_results.loc[best_idx, 'accuracy']
    
    print('='*80)
    print('BEST MODEL COMPARISON')
    print('='*80)
    print(f'\nBest Model: {best_model_name}')
    print(f'  Test Accuracy: {best_accuracy:.4f}')
    print(f'  Test F1 Score: {best_f1:.4f}')
    print('\nComparison (Test F1 Scores):')
    for _, row in test_results.iterrows():
        marker = ' ← BEST' if row['model'] == best_model_name else ''
        print(f'  {row["model"]:15s}: {row["f1"]:.4f}{marker}')
    print('='*80 + '\n')
    
    # Save best model as pickle
    best_model_file = models_dir / f'{best_model_name.lower()}.joblib'
    best_model_pickle = out_dir / 'best_model.pkl'
    import shutil
    shutil.copy(best_model_file, best_model_pickle)
    print(f'Best model saved to: {best_model_pickle}')
    
    # Also save metadata about best model
    best_model_info = {
        'model_name': best_model_name,
        'test_accuracy': best_accuracy,
        'test_f1': best_f1,
        'test_precision': test_results.loc[best_idx, 'precision'],
        'test_recall': test_results.loc[best_idx, 'recall'],
        'model_file': str(best_model_pickle)
    }
    joblib.dump(best_model_info, out_dir / 'best_model_info.pkl')
    print(f'Best model info saved to: {out_dir / "best_model_info.pkl"}\n')

    # plots
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 4))
    for i, metric in enumerate(metrics):
        ax = axes[i]
        for split, style in [('train', '-o'), ('test', '--s')]:
            dfp = res[res['split'] == split]
            ax.plot(dfp['model'], dfp[metric], style, label=split)
        ax.set_title(metric)
        ax.set_ylim(0,1)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / 'metrics_line.png')

    # grouped bar chart
    fig2, axs = plt.subplots(2,2, figsize=(12,8))
    axs = axs.flatten()
    models_list = res['model'].unique()
    x = np.arange(len(models_list))
    width = 0.35
    for i, metric in enumerate(metrics):
        ax = axs[i]
        train_vals = [res[(res.model==m)&(res.split=='train')][metric].values[0] for m in models_list]
        test_vals = [res[(res.model==m)&(res.split=='test')][metric].values[0] for m in models_list]
        ax.bar(x - width/2, train_vals, width, label='train')
        ax.bar(x + width/2, test_vals, width, label='test')
        ax.set_xticks(x)
        ax.set_xticklabels(models_list)
        ax.set_ylabel(metric)
        ax.set_ylim(0,1)
        ax.legend()
    fig2.tight_layout()
    fig2.savefig(out_dir / 'metrics_bar.png')

    print('Saved metrics and plots to', out_dir)


def main():
    root = Path('dataset')
    out_dir = Path('artifacts')
    out_dir.mkdir(parents=True, exist_ok=True)
    features_csv = out_dir / 'dataset_features_converted.csv'
    df = extract_dataset(root, features_csv)
    if df.empty:
        print('No data extracted. Exiting.')
        return
    train_models(df, out_dir)


if __name__ == '__main__':
    main()
