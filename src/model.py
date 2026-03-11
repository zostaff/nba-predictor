"""
model.py — Train base models + stacking ensemble, evaluate, save.
"""

import numpy as np
import pickle
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score

from .config import FEATURE_COLS, HYPERPARAMS, TRAIN_SPLIT, VAL_SPLIT, RANDOM_SEED


def _metrics(y_true, y_prob) -> dict:
    y_pred = (y_prob > 0.5).astype(int)
    return {
        'accuracy': round(accuracy_score(y_true, y_pred), 4),
        'log_loss': round(log_loss(y_true, y_prob), 4),
        'brier':    round(brier_score_loss(y_true, y_prob), 4),
        'auc_roc':  round(roc_auc_score(y_true, y_prob), 4),
    }


def train(features_df, save_dir: str = 'models') -> dict:
    """
    Train three base models + a stacking meta-model.

    Splits:
      train  = 0 … 70 %
      val    = 70 … 85 %   (used to fit the meta-model)
      test   = 85 … 100 %  (final evaluation)

    Returns dict with results, predictions, and model objects.
    """
    print("\n🤖 Training models …")

    X = features_df[FEATURE_COLS].values
    y = features_df['target'].values

    s1 = int(len(X) * TRAIN_SPLIT)
    s2 = int(len(X) * VAL_SPLIT)
    X_tr, y_tr = X[:s1], y[:s1]
    X_va, y_va = X[s1:s2], y[s1:s2]
    X_te, y_te = X[s2:], y[s2:]

    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_va_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)

    base_models = {
        'lr':  LogisticRegression(**HYPERPARAMS['logistic_regression'], random_state=RANDOM_SEED),
        'rf':  RandomForestClassifier(**HYPERPARAMS['random_forest'], random_state=RANDOM_SEED),
        'gbm': GradientBoostingClassifier(**HYPERPARAMS['gradient_boosting'], random_state=RANDOM_SEED),
    }

    results = {}
    val_preds, test_preds = {}, {}

    for tag, mdl in base_models.items():
        print(f"   📊 {tag.upper()} …")
        scaled = tag == 'lr'
        mdl.fit(X_tr_s if scaled else X_tr, y_tr)
        val_preds[tag]  = mdl.predict_proba(X_va_s if scaled else X_va)[:, 1]
        test_preds[tag] = mdl.predict_proba(X_te_s if scaled else X_te)[:, 1]
        m = _metrics(y_te, test_preds[tag])
        results[tag] = m
        print(f"      acc={m['accuracy']:.2%}  auc={m['auc_roc']:.4f}  ll={m['log_loss']:.4f}")

    # ── stacking ────────────────────────────────────────────
    print("   🔥 Stacking ensemble …")
    key_idx = [FEATURE_COLS.index(f) for f in
               ['elo_prob', 'home_exp_streak', 'implied_home_prob']
               if f in FEATURE_COLS]

    meta_va = np.column_stack([val_preds[t] for t in base_models] + [X_va_s[:, key_idx]])
    meta_te = np.column_stack([test_preds[t] for t in base_models] + [X_te_s[:, key_idx]])

    meta = LogisticRegression(max_iter=1000, C=1.0)
    meta.fit(meta_va, y_va)
    stacked_prob = meta.predict_proba(meta_te)[:, 1]
    sm = _metrics(y_te, stacked_prob)
    results['stacked'] = sm
    print(f"      acc={sm['accuracy']:.2%}  auc={sm['auc_roc']:.4f}  ll={sm['log_loss']:.4f}")

    # ── save ────────────────────────────────────────────────
    out = Path(save_dir)
    out.mkdir(exist_ok=True)
    for tag, mdl in base_models.items():
        pickle.dump(mdl, open(out / f'{tag}.pkl', 'wb'))
    pickle.dump(meta, open(out / 'meta.pkl', 'wb'))
    pickle.dump(scaler, open(out / 'scaler.pkl', 'wb'))
    print(f"   💾 Saved to {out}/")

    return {
        'results': results,
        'stacked_probs': stacked_prob,
        'y_test': y_te,
        'test_df': features_df.iloc[s2:],
        'base_models': base_models,
        'meta_model': meta,
        'scaler': scaler,
    }


def feature_importance(gbm_model, X_test: np.ndarray) -> list[tuple[str, float]]:
    """Permutation-based importance (SHAP approximation)."""
    print("\n📊 Feature importance …")
    base = gbm_model.predict_proba(X_test)[:, 1]
    imp = {}
    for i, name in enumerate(FEATURE_COLS):
        Xp = X_test.copy()
        np.random.shuffle(Xp[:, i])
        imp[name] = round(float(np.mean(np.abs(base - gbm_model.predict_proba(Xp)[:, 1]))), 5)
    ranked = sorted(imp.items(), key=lambda x: x[1], reverse=True)
    for j, (n, v) in enumerate(ranked[:10]):
        print(f"   {j+1:2d}. {n:30s} {v:.5f}")
    return ranked
