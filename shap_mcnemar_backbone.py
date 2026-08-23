"""
shap_mcnemar_backbone.py
========================
Public backbone implementation of the SHAP-McNemar Stepwise Feature
Selection Framework proposed in:

    Gonlachanvit, P., Senjuntichai, A., & Senjuntichai, T. (2026). 
    SHAP-McNemar Stepwise Feature Selection for Machine Learning in Credit Risk Modeling. 
    Machine Learning with Applications, 100977. https://doi.org/https://doi.org/10.1016/j.mlwa.2026.100977 

Overview
--------
The framework is model-agnostic and alternates between two phases:

  Backward phase
      Starting from the lowest-SHAP-ranked feature, the framework tests
      whether removing that feature causes a statistically significant
      performance loss using the McNemar mid-p test. 
      If the p-value exceeds alpha_remove (fail to reject H0:
      reduced model is not worse), the feature is removed and the phase
      ends.  Otherwise the next-lowest-ranked candidate is tested.

  Forward phase
      Each previously eliminated feature is temporarily re-added and its
      SHAP contribution is recomputed to rank candidates.  The highest-
      ranked candidate is tested first: if adding it causes a statistically
      significant improvement (p < alpha_add), it is permanently re-added
      and the phase ends.  Cached predictions from the SHAP ranking step
      are reused for the McNemar test, avoiding redundant model refits.

The search terminates when neither phase makes a change in the same
outer iteration, i.e., no candidate satisfies the McNemar criterion in
either direction.

Usage
-----
Users must supply two callables:

  train_predict_fn(X_train, y_train, X_thrs, y_thrs, X_val, y_val,
                   feature_cols)
      Fits a model on X_train / y_train, optimizes the threshold
      on X_thrs / y_thrs, and returns binary predictions and predicted
      probabilities on X_val.
      Returns : Tuple[np.ndarray, np.ndarray]  -> (y_pred, y_prob)

  shap_fn(X_train, y_train, feature_cols, shap_sample_size,
          shap_random_seed)
      Trains a model on X_train / y_train and computes mean absolute
      SHAP values for each feature in feature_cols.
      Returns : dict[str, float]  -> {feature_name: mean_abs_shap}

See the companion file `shap_mcnemar_adapters.py` for ready-to-use
adapters for penalized logistic regression and XGBoost.

"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ── Type aliases ──────────────────────────────────────────────────────────────

TrainPredictFn = Callable[
    [pd.DataFrame, np.ndarray,   # X_train, y_train
     pd.DataFrame, np.ndarray,   # X_thrs,  y_thrs
     pd.DataFrame, np.ndarray,   # X_val,   y_val
     List[str]],                 # feature_cols
    Tuple[np.ndarray, np.ndarray],  # (y_pred, y_prob)
]

SHAPFn = Callable[
    [pd.DataFrame, np.ndarray,   # X_train, y_train
     List[str],                  # feature_cols
     int,                        # shap_sample_size
     int],                       # shap_random_seed
    Dict[str, float],            # {feature_name: mean_abs_shap}
]


# ═══════════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════════

def mid_p_value(x: int, n: int, p0: float = 0.5) -> float:
    """
    One-sided mid-p value for the McNemar test (Fagerland et al., 2013).

    Under H0: n01 >= n10 (reduced model not worse than full model),
    the test statistic T = n01 follows Binomial(n, 0.5).

    Parameters
    ----------
    x  : int    Observed value of T (= n01).
    n  : int    Total discordant pairs (= n01 + n10).
    p0 : float  Null probability (default 0.5).

    Returns
    -------
    float  One-sided mid-p value.
    """
    if n == 0:
        return 0.5
    return binom.cdf(x - 1, n, p0) + 0.5 * binom.pmf(x, n, p0)


def shap_mcnemar_stepwise(
    X_train: pd.DataFrame,
    y_train,
    X_thrs: pd.DataFrame,
    y_thrs,
    X_val: pd.DataFrame,
    y_val,
    *,
    train_predict_fn: TrainPredictFn,
    shap_fn: SHAPFn,
    alpha_remove: float = 0.05,
    alpha_add: float = 0.05,
    shap_sample_size: int = 600,
    shap_random_seed: int = 14,
    max_outer_iters: int = 100,
    verbose: bool = True,
) -> Tuple[List[str], List[pd.DataFrame], pd.DataFrame, pd.DataFrame, int]:
    """
    SHAP-McNemar Stepwise Feature Selection (model-agnostic).

    Parameters
    ----------
    X_train, y_train : DataFrame, array-like
        Resampled training subset (e.g. post K-Means SMOTE, 50% of
        the full training set).  Used for model fitting and SHAP
        computation throughout the search.
    X_thrs, y_thrs : DataFrame, array-like
        Threshold optimization set (e.g. 20% of the full training set,
        no resampling).  Used inside train_predict_fn to find the
        optimal classification threshold.
    X_val, y_val : DataFrame, array-like
        Validation set (e.g. 30% of the full training set, no
        resampling).  Used for the McNemar mid-p test at every
        backward and forward decision step.
    train_predict_fn : TrainPredictFn
        Callable that fits a model and returns (y_pred, y_prob) on
        X_val.  Any modeling hyperparameters — including the threshold 
        optimization — should be bound into this callable by the caller 
        (e.g. via functools.partial), since they are specific to the 
        underlying model rather than to the search algorithm itself.  
          Signature::

            y_pred, y_prob = train_predict_fn(
                X_train, y_train,
                X_thrs,  y_thrs,
                X_val,   y_val,
                feature_cols,        # list[str] — active features
            )

    shap_fn : SHAPFn
        Callable that returns mean absolute SHAP values per feature.
        Signature::

            shap_scores = shap_fn(
                X_train, y_train,
                feature_cols,        # list[str] — active features
                shap_sample_size,    # int
                shap_random_seed,    # int
            )
            # returns dict[str, float]

    alpha_remove : float, default 0.05
        Significance level for backward removal.  A feature is removed
        when the McNemar mid-p value exceeds alpha_remove, indicating
        insufficient evidence that its removal hurts performance.
    alpha_add : float, default 0.05
        Significance level for forward addition.  A feature is re-added
        when the McNemar mid-p value falls below alpha_add, indicating
        statistically significant performance improvement.
    shap_sample_size : int, default 600
        Number of training observations sampled for SHAP computation.
        Smaller values reduce runtime; larger values improve stability.
    shap_random_seed : int, default 14
        Random seed for SHAP sampling.  Changing this seed perturbs the
        search trajectory and can be used for stability analysis.
    max_outer_iters : int, default 100
        Maximum number of outer iterations before forced termination,
        regardless of whether the McNemar criterion has been satisfied.
    verbose : bool, default True
        If True, prints iteration-level progress including SHAP scores,
        McNemar p-values, and performance metrics at each decision step.

    Returns
    -------
    eliminated : list[str]
        Features permanently removed from the final subset.
    history : list[pd.DataFrame]
        SHAP importance rankings (descending) at each outer iteration.
        history[i] corresponds to iteration i+1.
    final_features : pd.DataFrame
        Single-column DataFrame with column 'Feature' listing the
        selected features in their final order.
    iter_metrics : pd.DataFrame
        Row-level log of every removal and addition decision, including
        iteration number, action, feature name, McNemar p-value, active
        feature count, and classification metrics on the validation set.
    n_model_fits : int
        Total number of model fits performed during the search.  Useful
        for empirical computational cost comparison.

    Notes
    -----
    Cooldown mechanism
        A feature removed in iteration t cannot be re-added in the same
        iteration t (last_removed guard), and a feature added in
        iteration t cannot be removed in the same iteration t
        (last_added guard).  This prevents cycling.

    Prediction caching
        During the forward phase, predictions from the SHAP ranking fit
        are cached and reused for the McNemar test, avoiding a redundant
        second model refit per candidate.
    """
    # ── Initialize ────────────────────────────────────────────────────────────
    X_train_orig = X_train.copy()
    X_thrs_orig  = X_thrs.copy()
    X_val_orig   = X_val.copy()

    Xc_train = X_train.copy()
    Xc_thrs  = X_thrs.copy()
    Xc_val   = X_val.copy()

    y_train_arr = np.asarray(y_train)
    y_thrs_arr  = np.asarray(y_thrs)
    y_val_arr   = np.asarray(y_val)

    eliminated   : List[str]           = []
    history      : List[pd.DataFrame]  = []
    iter_metrics : List[dict]          = []

    outer_iter   = 0
    last_added   : Optional[str] = None
    last_removed : Optional[str] = None
    n_model_fits = 0

    # ── Main loop ─────────────────────────────────────────────────────────────
    while outer_iter < max_outer_iters:
        outer_iter   += 1
        cur_features  = list(Xc_train.columns)

        if verbose:
            print(f"\n{'='*60}")
            print(f"  Iteration {outer_iter}  |  Active features: {len(cur_features)}")
            print(f"{'='*60}")

        if len(cur_features) == 1:
            if verbose:
                print("  Only one feature remaining — stopping.")
            break

        # ── Fit full baseline model for this iteration ─────────────────────
        y_full, _ = train_predict_fn(
            Xc_train, y_train_arr,
            Xc_thrs,  y_thrs_arr,
            Xc_val,   y_val_arr,
            cur_features,
        )
        n_model_fits += 1

        # ── Rank features by mean absolute SHAP ──
        shap_scores = shap_fn(
            Xc_train, y_train_arr,
            cur_features,
            shap_sample_size,
            shap_random_seed,
        )
        shap_rank_asc = (
            pd.DataFrame({
                "Feature"    : list(shap_scores.keys()),
                "MeanAbsSHAP": list(shap_scores.values()),
            })
            .sort_values("MeanAbsSHAP", ascending=True)
            .reset_index(drop=True)
        )
        history.append(
            shap_rank_asc
            .sort_values("MeanAbsSHAP", ascending=False)
            .reset_index(drop=True)
        )

        # ══════════════════════════════════════════════════════════════════════
        # BACKWARD PHASE
        # Test removal of each feature starting from the lowest SHAP rank.
        # The first feature whose removal does not significantly hurt
        # performance is eliminated.
        # ══════════════════════════════════════════════════════════════════════
        removed_this_round = False
        if verbose:
            print("\n  --- Backward phase ---")

        for _, row in shap_rank_asc.iterrows():
            cand     = row["Feature"]
            mean_abs = float(row["MeanAbsSHAP"])

            # Cooldown: skip the feature that was most recently re-added
            if cand == last_added:
                if verbose:
                    print(f"  [Cooldown] Skipping recently added feature: {cand}")
                continue

            # Evaluate reduced model (current features minus candidate)
            red_features = [f for f in cur_features if f != cand]
            y_hat_red, prob_red = train_predict_fn(
                Xc_train[red_features], y_train_arr,
                Xc_thrs [red_features], y_thrs_arr,
                Xc_val  [red_features], y_val_arr,
                red_features,
            )
            n_model_fits += 1

            # McNemar mid-p test
            # H0: reduced model not worse than full model
            # Remove if p > alpha_remove (fail to reject H0)
            n10   = int(np.sum( (y_full == y_val_arr) & (y_hat_red != y_val_arr)))
            n01   = int(np.sum( (y_full != y_val_arr) & (y_hat_red == y_val_arr)))
            p_mid = mid_p_value(n01, n01 + n10)
            decision = "REMOVE" if p_mid > alpha_remove else "KEEP"

            if verbose:
                print(f"  {decision:>8s}: {cand:<30s} | "
                      f"SHAP={mean_abs:.5f} | mid-p={p_mid:.4f} | "
                      f"n01={n01:4d} | n10={n10:4d}")

            if decision == "REMOVE":
                metrics = _compute_metrics(y_val_arr, y_hat_red, prob_red)
                if verbose:
                    _print_metrics(metrics)

                # Update state
                eliminated.append(cand)
                Xc_train     = Xc_train[red_features]
                Xc_thrs      = Xc_thrs [red_features]
                Xc_val       = Xc_val  [red_features]
                cur_features = red_features
                last_removed, last_added = cand, None
                removed_this_round = True

                iter_metrics.append({
                    "iter"      : outer_iter,
                    "action"    : "remove",
                    "feature"   : cand,
                    "mid_p"     : p_mid,
                    "n_features": len(cur_features),
                    **metrics,
                })
                break  # one removal per backward phase

        # ══════════════════════════════════════════════════════════════════════
        # FORWARD PHASE
        # For each eliminated feature, temporarily re-add it and compute its
        # SHAP contribution to rank candidates.  Test from highest SHAP rank
        # downward; re-add the first candidate that yields a statistically
        # significant improvement (p < alpha_add).
        # Predictions from the SHAP ranking step are cached to avoid a
        # redundant model refit during McNemar testing.
        # ══════════════════════════════════════════════════════════════════════
        added_this_round = False

        if eliminated:
            if verbose:
                print("\n  --- Forward phase ---")

            mean_abs_all       : Dict[str, float] = {}
            cached_predictions : Dict[str, dict]  = {}

            for cand in eliminated:
                # Cooldown: skip the feature that was most recently removed
                if cand == last_removed:
                    if verbose:
                        print(f"  [Cooldown] Skipping recently removed feature: {cand}")
                    continue

                aug_features = cur_features + [cand]

                # Build augmented feature sets
                Xtr_aug = pd.concat([Xc_train, X_train_orig[[cand]]], axis=1)[aug_features]
                Xth_aug = pd.concat([Xc_thrs,  X_thrs_orig [[cand]]], axis=1)[aug_features]
                Xva_aug = pd.concat([Xc_val,   X_val_orig  [[cand]]], axis=1)[aug_features]

                # Fit model and cache predictions (reused in McNemar test below)
                y_hat_tmp, prob_tmp = train_predict_fn(
                    Xtr_aug, y_train_arr,
                    Xth_aug, y_thrs_arr,
                    Xva_aug, y_val_arr,
                    aug_features,
                )
                n_model_fits += 1

                cached_predictions[cand] = {
                    "y_hat"       : y_hat_tmp,
                    "y_prob"      : prob_tmp,
                    "aug_features": aug_features,
                }

                # Compute SHAP contribution of the candidate in augmented context
                shap_aug = shap_fn(
                    Xtr_aug, y_train_arr,
                    aug_features,
                    shap_sample_size,
                    shap_random_seed,
                )
                mean_abs_all[cand] = shap_aug.get(cand, 0.0)

            if not mean_abs_all:
                if verbose:
                    print("  No eligible forward candidates this round.")
            else:
                # Rank candidates by SHAP (descending) and test
                shap_add_rank = pd.DataFrame(
                    sorted(mean_abs_all.items(), key=lambda x: x[1], reverse=True),
                    columns=["Feature", "MeanAbsSHAP"],
                )

                for _, row in shap_add_rank.iterrows():
                    cand         = row["Feature"]
                    mean_abs     = float(row["MeanAbsSHAP"])
                    y_hat_add    = cached_predictions[cand]["y_hat"]
                    prob_add     = cached_predictions[cand]["y_prob"]
                    aug_features = cached_predictions[cand]["aug_features"]

                    # McNemar mid-p test
                    # H0: baseline model not worse than augmented model
                    # Add if p < alpha_add (reject H0 — augmented is better)
                    n10   = int(np.sum( (y_full != y_val_arr) & (y_hat_add == y_val_arr)))
                    n01   = int(np.sum( (y_full == y_val_arr) & (y_hat_add != y_val_arr)))
                    p_mid = mid_p_value(n01, n01 + n10)
                    decision = "ADD" if p_mid < alpha_add else "NOT ADDED"

                    if verbose:
                        print(f"  {decision:>9s}: {cand:<30s} | "
                              f"SHAP={mean_abs:.5f} | mid-p={p_mid:.4f} | "
                              f"n01={n01:4d} | n10={n10:4d}")

                    if decision == "ADD":
                        metrics = _compute_metrics(y_val_arr, y_hat_add, prob_add)
                        if verbose:
                            _print_metrics(metrics)

                        # Rebuild augmented DataFrames for state update
                        Xtr_add = pd.concat(
                            [Xc_train, X_train_orig[[cand]]], axis=1
                        )[aug_features]
                        Xth_add = pd.concat(
                            [Xc_thrs,  X_thrs_orig [[cand]]], axis=1
                        )[aug_features]
                        Xva_add = pd.concat(
                            [Xc_val,   X_val_orig  [[cand]]], axis=1
                        )[aug_features]

                        # Update state
                        eliminated.remove(cand)
                        Xc_train     = Xtr_add
                        Xc_thrs      = Xth_add
                        Xc_val       = Xva_add
                        cur_features = aug_features
                        last_added, last_removed = cand, None
                        added_this_round = True

                        iter_metrics.append({
                            "iter"      : outer_iter,
                            "action"    : "add",
                            "feature"   : cand,
                            "mid_p"     : p_mid,
                            "n_features": len(cur_features),
                            **metrics,
                        })
                        break  # one addition per forward phase

        # ── Check stopping criterion ──────────────────────────────────────────
        if not removed_this_round and not added_this_round:
            if verbose:
                print(
                    f"\n  [Stop] No feature satisfied the McNemar criterion "
                    f"in either direction — search terminated at iteration "
                    f"{outer_iter}."
                )
            break

    # ── Final summary ─────────────────────────────────────────────────────────
    final_features = list(Xc_train.columns)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Search complete.")
        print(f"  Selected features ({len(final_features)}): {final_features}")
        print(f"  Eliminated features ({len(eliminated)}): {eliminated}")
        print(f"  Total model fits: {n_model_fits}")
        print(f"{'='*60}")

    return (
        eliminated,
        history,
        pd.DataFrame(final_features, columns=["Feature"]),
        pd.DataFrame(iter_metrics),
        n_model_fits,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Internal helpers  (not part of the public API)
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict:
    """Compute standard classification metrics for a single decision step."""
    cm = confusion_matrix(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")

    return {
        "accuracy" : float(np.mean(y_pred == y_true)),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall"   : recall_score   (y_true, y_pred, zero_division=0),
        "f1"       : f1_score       (y_true, y_pred, zero_division=0),
        "auc"      : auc,
        "tn"       : int(cm[0, 0]),
        "fp"       : int(cm[0, 1]),
        "fn"       : int(cm[1, 0]),
        "tp"       : int(cm[1, 1]),
    }


def _print_metrics(metrics: dict) -> None:
    """Print classification metrics for a single decision step."""
    print(
        f"    → Accuracy={metrics['accuracy']:.4f} | "
        f"Precision={metrics['precision']:.4f} | "
        f"Recall={metrics['recall']:.4f} | "
        f"F1={metrics['f1']:.4f} | "
        f"AUC={metrics['auc']:.4f}"
    )
    print(
        f"    → Confusion matrix: "
        f"TN={metrics['tn']} | FP={metrics['fp']} | "
        f"FN={metrics['fn']} | TP={metrics['tp']}"
    )
