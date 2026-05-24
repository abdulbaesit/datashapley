"""Reproducible Data Shapley extensions for the project report.

The original repository implementation imports TensorFlow even when only KNN
experiments are needed. This module keeps the project extension executable in a
modern sklearn-only environment and adds report-ready experiments around
robustness, data cleaning, model transfer, convergence, and source valuation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    pairwise_distances,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


Array = np.ndarray


@dataclass(frozen=True)
class DatasetBundle:
    """Container for one scaled breast-cancer train/test split."""

    X_train: Array
    X_test: Array
    y_train: Array
    y_test: Array
    feature_names: Array
    target_names: Array


@dataclass(frozen=True)
class CorruptedDataset:
    """A dataset with controlled corruption and the true corrupted indices."""

    X_train: Array
    y_train_corrupted: Array
    corrupted_indices: Array
    corruption_type: str


@dataclass(frozen=True)
class ShapleyResult:
    """Raw TMC-Shapley output and the value-function endpoints."""

    values: Array
    marginals: Array
    full_score: float
    empty_score: float
    efficiency_gap: float


def load_scaled_breast_cancer(
    seed: int = 42,
    test_size: float = 0.2,
    stratify: bool = True,
) -> DatasetBundle:
    """Load the UCI breast-cancer data and standardize features for KNN."""

    data = load_breast_cancer()
    stratify_labels = data.target if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_labels,
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return DatasetBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train.astype(int),
        y_test=y_test.astype(int),
        feature_names=data.feature_names,
        target_names=data.target_names,
    )


def make_corrupted_dataset(
    X_train: Array,
    y_train: Array,
    corruption_rate: float,
    seed: int,
    corruption_type: str = "label_flip",
    feature_noise_std: float = 1.25,
    outlier_shift_std: float = 4.0,
) -> CorruptedDataset:
    """Create a controlled corruption scenario.

    The features are already standardized, so the noise parameters are in
    standard-deviation units.
    """

    rng = np.random.default_rng(seed)
    n_corrupt = int(round(corruption_rate * len(y_train)))
    corrupted_indices = np.sort(rng.choice(len(y_train), n_corrupt, replace=False))
    X_corr = X_train.copy()
    y_corr = y_train.copy()

    if corruption_type == "label_flip":
        y_corr[corrupted_indices] = 1 - y_corr[corrupted_indices]
    elif corruption_type == "feature_noise":
        noise = rng.normal(
            loc=0.0,
            scale=feature_noise_std,
            size=(n_corrupt, X_train.shape[1]),
        )
        X_corr[corrupted_indices] = X_corr[corrupted_indices] + noise
    elif corruption_type == "outlier_shift":
        shifts = rng.normal(
            loc=0.0,
            scale=outlier_shift_std,
            size=(n_corrupt, X_train.shape[1]),
        )
        X_corr[corrupted_indices] = X_corr[corrupted_indices] + shifts
    else:
        raise ValueError(f"Unknown corruption_type={corruption_type!r}")

    return CorruptedDataset(
        X_train=X_corr,
        y_train_corrupted=y_corr.astype(int),
        corrupted_indices=corrupted_indices,
        corruption_type=corruption_type,
    )


def majority_empty_score(y_test: Array) -> float:
    """Use the majority-class test accuracy as v(empty)."""

    counts = np.bincount(y_test.astype(int))
    return float(counts.max() / len(y_test))


def _knn_accuracy_from_distances(
    distances: Array,
    y_train: Array,
    y_test: Array,
    train_indices: Sequence[int],
    k: int = 5,
    empty_score: Optional[float] = None,
) -> float:
    """Evaluate KNN accuracy for a coalition using precomputed distances."""

    if empty_score is None:
        empty_score = majority_empty_score(y_test)
    if len(train_indices) == 0:
        return empty_score

    idx = np.asarray(train_indices, dtype=int)
    k_eff = min(k, len(idx))
    selected_distances = distances[:, idx]
    nearest_positions = np.argpartition(selected_distances, k_eff - 1, axis=1)[
        :, :k_eff
    ]
    nearest_labels = y_train[idx][nearest_positions]
    positive_votes = nearest_labels.sum(axis=1)
    predictions = (positive_votes > (k_eff / 2.0)).astype(int)
    return float(accuracy_score(y_test, predictions))


def tmc_shapley_knn(
    X_train: Array,
    y_train: Array,
    X_test: Array,
    y_test: Array,
    n_iterations: int = 120,
    k: int = 5,
    seed: int = 0,
    sources: Optional[Sequence[Sequence[int]]] = None,
    tolerance: Optional[float] = None,
    patience: int = 5,
) -> ShapleyResult:
    """Estimate Data Shapley values via random permutations.

    If ``sources`` is provided, each source is treated as one cooperative-game
    player and its marginal contribution is split equally across its points.
    """

    rng = np.random.default_rng(seed)
    n_points = len(y_train)
    if sources is None:
        sources = [np.array([i], dtype=int) for i in range(n_points)]
    else:
        sources = [np.asarray(source, dtype=int) for source in sources]

    distances = pairwise_distances(X_test, X_train, metric="euclidean")
    empty_score = majority_empty_score(y_test)
    all_indices = np.arange(n_points)
    full_score = _knn_accuracy_from_distances(
        distances, y_train, y_test, all_indices, k=k, empty_score=empty_score
    )

    marginals = np.zeros((n_iterations, n_points), dtype=float)
    source_count = len(sources)

    for iteration in range(n_iterations):
        order = rng.permutation(source_count)
        coalition: List[int] = []
        previous_score = empty_score
        close_count = 0

        for source_id in order:
            source_indices = sources[source_id]
            coalition.extend(source_indices.tolist())
            current_score = _knn_accuracy_from_distances(
                distances,
                y_train,
                y_test,
                coalition,
                k=k,
                empty_score=empty_score,
            )
            marginal = (current_score - previous_score) / len(source_indices)
            marginals[iteration, source_indices] = marginal
            previous_score = current_score

            if tolerance is not None:
                scale = max(abs(full_score), 1e-12)
                if abs(full_score - current_score) <= tolerance * scale:
                    close_count += 1
                    if close_count >= patience:
                        break
                else:
                    close_count = 0

    values = marginals.mean(axis=0)
    efficiency_gap = float(abs(values.sum() - (full_score - empty_score)))
    return ShapleyResult(
        values=values,
        marginals=marginals,
        full_score=full_score,
        empty_score=empty_score,
        efficiency_gap=efficiency_gap,
    )


def loo_values_knn(
    X_train: Array,
    y_train: Array,
    X_test: Array,
    y_test: Array,
    k: int = 5,
) -> Array:
    """Fast leave-one-out value baseline for KNN."""

    n_points = len(y_train)
    distances = pairwise_distances(X_test, X_train, metric="euclidean")
    empty_score = majority_empty_score(y_test)
    all_indices = np.arange(n_points)
    full_score = _knn_accuracy_from_distances(
        distances, y_train, y_test, all_indices, k=k, empty_score=empty_score
    )

    values = np.zeros(n_points, dtype=float)
    for point_idx in range(n_points):
        kept = np.delete(all_indices, point_idx)
        removed_score = _knn_accuracy_from_distances(
            distances, y_train, y_test, kept, k=k, empty_score=empty_score
        )
        values[point_idx] = full_score - removed_score
    return values


def training_loss_values(
    X_train: Array,
    y_train_corrupted: Array,
    seed: int = 0,
) -> Array:
    """Return negative training loss so lower values mean more suspicious."""

    clf = LogisticRegression(max_iter=5000, random_state=seed)
    clf.fit(X_train, y_train_corrupted)
    probabilities = clf.predict_proba(X_train)
    observed_prob = probabilities[np.arange(len(y_train_corrupted)), y_train_corrupted]
    losses = -np.log(np.clip(observed_prob, 1e-12, 1.0))
    return -losses


def make_classifier(model_name: str, seed: int = 0) -> object:
    """Create a sklearn classifier for downstream evaluation."""

    if model_name == "KNN":
        return KNeighborsClassifier(n_neighbors=5)
    if model_name == "Logistic":
        return LogisticRegression(max_iter=5000, random_state=seed)
    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=seed,
        )
    raise ValueError(f"Unknown model_name={model_name!r}")


def classifier_accuracy(
    X_train: Array,
    y_train: Array,
    X_test: Array,
    y_test: Array,
    model_name: str = "KNN",
    seed: int = 0,
) -> float:
    """Train one model and return test accuracy."""

    clf = make_classifier(model_name, seed=seed)
    clf.fit(X_train, y_train)
    return float(clf.score(X_test, y_test))


def select_lowest(values: Array, budget: int) -> Array:
    """Select the lowest-valued examples, with deterministic tie handling."""

    order = np.lexsort((np.arange(len(values)), values))
    return np.sort(order[:budget])


def ranking_metrics(
    values: Array,
    corrupted_indices: Array,
    budget: int,
) -> Dict[str, float]:
    """Measure how well low values identify corrupted points."""

    selected = select_lowest(values, budget)
    corrupted = np.zeros(len(values), dtype=bool)
    corrupted[corrupted_indices] = True
    hits = np.intersect1d(selected, corrupted_indices).size
    y_true = corrupted.astype(int)
    suspicion_score = -values

    metrics = {
        "precision_at_budget": hits / max(budget, 1),
        "recall_at_budget": hits / max(len(corrupted_indices), 1),
        "selected_corrupt_count": float(hits),
    }
    if len(np.unique(y_true)) == 2:
        metrics["auroc"] = float(roc_auc_score(y_true, suspicion_score))
        metrics["average_precision"] = float(
            average_precision_score(y_true, suspicion_score)
        )
    else:
        metrics["auroc"] = np.nan
        metrics["average_precision"] = np.nan
    return metrics


def accuracy_after_removal(
    X_train: Array,
    y_train: Array,
    X_test: Array,
    y_test: Array,
    removed_indices: Array,
    model_name: str = "KNN",
    seed: int = 0,
) -> float:
    """Train after removing the selected suspicious points."""

    kept = np.setdiff1d(np.arange(len(y_train)), removed_indices)
    return classifier_accuracy(
        X_train[kept],
        y_train[kept],
        X_test,
        y_test,
        model_name=model_name,
        seed=seed,
    )


def accuracy_after_relabeling(
    X_train: Array,
    y_corrupted: Array,
    y_true: Array,
    X_test: Array,
    y_test: Array,
    selected_indices: Array,
    model_name: str = "KNN",
    seed: int = 0,
) -> float:
    """Simulate a manual audit that corrects selected labels."""

    y_fixed = y_corrupted.copy()
    y_fixed[selected_indices] = y_true[selected_indices]
    return classifier_accuracy(
        X_train,
        y_fixed,
        X_test,
        y_test,
        model_name=model_name,
        seed=seed,
    )


def evaluate_rankings(
    rankings: Dict[str, Array],
    corrupted_indices: Array,
    X_train: Array,
    y_corrupted: Array,
    y_true: Array,
    X_test: Array,
    y_test: Array,
    budget: int,
    model_name: str = "KNN",
    seed: int = 0,
    random_repeats: int = 40,
) -> pd.DataFrame:
    """Compare suspicious-point rankings by detection and repair utility."""

    rows = []
    baseline_acc = classifier_accuracy(
        X_train, y_corrupted, X_test, y_test, model_name=model_name, seed=seed
    )

    for method, values in rankings.items():
        selected = select_lowest(values, budget)
        metrics = ranking_metrics(values, corrupted_indices, budget)
        removal_acc = accuracy_after_removal(
            X_train,
            y_corrupted,
            X_test,
            y_test,
            selected,
            model_name=model_name,
            seed=seed,
        )
        relabel_acc = accuracy_after_relabeling(
            X_train,
            y_corrupted,
            y_true,
            X_test,
            y_test,
            selected,
            model_name=model_name,
            seed=seed,
        )
        rows.append(
            {
                "method": method,
                "budget": budget,
                "baseline_accuracy": baseline_acc,
                "removal_accuracy": removal_acc,
                "removal_gain": removal_acc - baseline_acc,
                "relabel_accuracy": relabel_acc,
                "relabel_gain": relabel_acc - baseline_acc,
                **metrics,
            }
        )

    rng = np.random.default_rng(seed + 999)
    random_rows = []
    for _ in range(random_repeats):
        selected = rng.choice(len(y_corrupted), budget, replace=False)
        random_values = np.where(
            np.isin(np.arange(len(y_corrupted)), selected),
            -1.0,
            0.0,
        )
        metrics = ranking_metrics(random_values, corrupted_indices, budget)
        removal_acc = accuracy_after_removal(
            X_train,
            y_corrupted,
            X_test,
            y_test,
            selected,
            model_name=model_name,
            seed=seed,
        )
        relabel_acc = accuracy_after_relabeling(
            X_train,
            y_corrupted,
            y_true,
            X_test,
            y_test,
            selected,
            model_name=model_name,
            seed=seed,
        )
        random_rows.append(
            {
                "method": "Random",
                "budget": budget,
                "baseline_accuracy": baseline_acc,
                "removal_accuracy": removal_acc,
                "removal_gain": removal_acc - baseline_acc,
                "relabel_accuracy": relabel_acc,
                "relabel_gain": relabel_acc - baseline_acc,
                **metrics,
            }
        )

    random_df = pd.DataFrame(random_rows)
    if not random_df.empty:
        rows.append(random_df.mean(numeric_only=True).to_dict() | {"method": "Random"})
    return pd.DataFrame(rows)


def budgeted_cleaning_curve(
    rankings: Dict[str, Array],
    X_train: Array,
    y_corrupted: Array,
    y_true: Array,
    X_test: Array,
    y_test: Array,
    budgets: Sequence[int],
    model_name: str = "KNN",
    seed: int = 0,
    random_repeats: int = 50,
) -> pd.DataFrame:
    """Simulate label-auditing budgets and compare recovery curves."""

    rows = []
    baseline_acc = classifier_accuracy(
        X_train, y_corrupted, X_test, y_test, model_name=model_name, seed=seed
    )
    clean_acc = classifier_accuracy(
        X_train, y_true, X_test, y_test, model_name=model_name, seed=seed
    )

    for budget in budgets:
        for method, values in rankings.items():
            selected = select_lowest(values, budget)
            acc = accuracy_after_relabeling(
                X_train,
                y_corrupted,
                y_true,
                X_test,
                y_test,
                selected,
                model_name=model_name,
                seed=seed,
            )
            rows.append(
                {
                    "method": method,
                    "budget": budget,
                    "budget_fraction": budget / len(y_corrupted),
                    "accuracy": acc,
                    "gain_over_corrupted": acc - baseline_acc,
                    "remaining_gap_to_clean": clean_acc - acc,
                    "baseline_accuracy": baseline_acc,
                    "clean_accuracy": clean_acc,
                }
            )

        rng = np.random.default_rng(seed + 7000 + budget)
        random_accs = []
        for _ in range(random_repeats):
            selected = rng.choice(len(y_corrupted), budget, replace=False)
            random_accs.append(
                accuracy_after_relabeling(
                    X_train,
                    y_corrupted,
                    y_true,
                    X_test,
                    y_test,
                    selected,
                    model_name=model_name,
                    seed=seed,
                )
            )
        random_accs = np.asarray(random_accs)
        rows.append(
            {
                "method": "Random",
                "budget": budget,
                "budget_fraction": budget / len(y_corrupted),
                "accuracy": float(random_accs.mean()),
                "accuracy_std": float(random_accs.std(ddof=0)),
                "gain_over_corrupted": float(random_accs.mean() - baseline_acc),
                "remaining_gap_to_clean": float(clean_acc - random_accs.mean()),
                "baseline_accuracy": baseline_acc,
                "clean_accuracy": clean_acc,
            }
        )

    return pd.DataFrame(rows)


def convergence_table(
    marginals: Array,
    corrupted_indices: Array,
    checkpoints: Sequence[int],
    budget: int,
) -> pd.DataFrame:
    """Track detection and rank stability as TMC samples accumulate."""

    full_values = marginals.mean(axis=0)
    rows = []
    for checkpoint in checkpoints:
        c = min(checkpoint, len(marginals))
        values = marginals[:c].mean(axis=0)
        metrics = ranking_metrics(values, corrupted_indices, budget)
        rho = spearmanr(values, full_values).correlation
        rows.append(
            {
                "iterations": c,
                "spearman_with_full": float(rho) if np.isfinite(rho) else np.nan,
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def source_groups(
    y_train: Array,
    n_sources: int = 10,
    seed: int = 0,
) -> List[Array]:
    """Create roughly balanced source groups for group-level Shapley."""

    rng = np.random.default_rng(seed)
    groups = [[] for _ in range(n_sources)]
    for label in np.unique(y_train):
        label_indices = np.where(y_train == label)[0]
        rng.shuffle(label_indices)
        for pos, idx in enumerate(label_indices):
            groups[pos % n_sources].append(int(idx))
    return [np.array(sorted(group), dtype=int) for group in groups]


def corrupt_sources(
    y_train: Array,
    sources: Sequence[Array],
    bad_source: int = 3,
    bad_rate: float = 0.65,
    background_rate: float = 0.05,
    seed: int = 0,
) -> Tuple[Array, Array]:
    """Create a source-level corruption problem with one bad data provider."""

    rng = np.random.default_rng(seed)
    y_corrupted = y_train.copy()
    corrupted_indices: List[int] = []
    for source_id, source_indices in enumerate(sources):
        rate = bad_rate if source_id == bad_source else background_rate
        n_corrupt = int(round(rate * len(source_indices)))
        if n_corrupt == 0:
            continue
        chosen = rng.choice(source_indices, n_corrupt, replace=False)
        y_corrupted[chosen] = 1 - y_corrupted[chosen]
        corrupted_indices.extend(chosen.tolist())
    return y_corrupted.astype(int), np.array(sorted(corrupted_indices), dtype=int)


def source_value_table(
    sources: Sequence[Array],
    point_values: Array,
    corrupted_indices: Array,
    bad_source: int,
) -> pd.DataFrame:
    """Aggregate point values to provider/source-level report rows."""

    corrupted_set = set(corrupted_indices.tolist())
    rows = []
    for source_id, source_indices in enumerate(sources):
        corrupt_count = sum(int(i in corrupted_set) for i in source_indices)
        rows.append(
            {
                "source_id": source_id,
                "size": len(source_indices),
                "corrupted_count": corrupt_count,
                "corruption_rate": corrupt_count / len(source_indices),
                "source_shapley_value": float(point_values[source_indices].sum()),
                "is_bad_source": source_id == bad_source,
            }
        )
    out = pd.DataFrame(rows)
    out["rank_lowest_value"] = out["source_shapley_value"].rank(method="min")
    return out.sort_values("source_shapley_value").reset_index(drop=True)


def run_main_label_experiment(
    seed: int = 42,
    corruption_rate: float = 0.2,
    n_iterations: int = 120,
) -> Dict[str, object]:
    """Run the main reproducible label-flip experiment."""

    bundle = load_scaled_breast_cancer(seed=seed)
    corrupted = make_corrupted_dataset(
        bundle.X_train,
        bundle.y_train,
        corruption_rate=corruption_rate,
        seed=seed + 100,
        corruption_type="label_flip",
    )
    shap = tmc_shapley_knn(
        corrupted.X_train,
        corrupted.y_train_corrupted,
        bundle.X_test,
        bundle.y_test,
        n_iterations=n_iterations,
        seed=seed + 200,
    )
    loo = loo_values_knn(
        corrupted.X_train,
        corrupted.y_train_corrupted,
        bundle.X_test,
        bundle.y_test,
    )
    loss = training_loss_values(
        corrupted.X_train, corrupted.y_train_corrupted, seed=seed
    )
    rankings = {"TMC-Shapley": shap.values, "LOO": loo, "Loss": loss}
    budget = len(corrupted.corrupted_indices)
    metrics = evaluate_rankings(
        rankings,
        corrupted.corrupted_indices,
        corrupted.X_train,
        corrupted.y_train_corrupted,
        bundle.y_train,
        bundle.X_test,
        bundle.y_test,
        budget=budget,
        model_name="KNN",
        seed=seed,
    )
    metrics["shapley_full_score"] = shap.full_score
    metrics["shapley_empty_score"] = shap.empty_score
    metrics["shapley_efficiency_gap"] = shap.efficiency_gap
    return {
        "bundle": bundle,
        "corrupted": corrupted,
        "shapley": shap,
        "loo_values": loo,
        "loss_values": loss,
        "rankings": rankings,
        "metrics": metrics,
    }


def run_corruption_type_experiment(
    seed: int = 42,
    corruption_rate: float = 0.2,
    n_iterations: int = 60,
) -> pd.DataFrame:
    """Compare label, feature-noise, and outlier corruption."""

    bundle = load_scaled_breast_cancer(seed=seed)
    rows = []
    for offset, corruption_type in enumerate(
        ["label_flip", "feature_noise", "outlier_shift"]
    ):
        corrupted = make_corrupted_dataset(
            bundle.X_train,
            bundle.y_train,
            corruption_rate=corruption_rate,
            seed=seed + 300 + offset,
            corruption_type=corruption_type,
        )
        shap = tmc_shapley_knn(
            corrupted.X_train,
            corrupted.y_train_corrupted,
            bundle.X_test,
            bundle.y_test,
            n_iterations=n_iterations,
            seed=seed + 400 + offset,
        )
        budget = len(corrupted.corrupted_indices)
        metrics = ranking_metrics(shap.values, corrupted.corrupted_indices, budget)
        selected = select_lowest(shap.values, budget)
        removal_acc = accuracy_after_removal(
            corrupted.X_train,
            corrupted.y_train_corrupted,
            bundle.X_test,
            bundle.y_test,
            selected,
            model_name="KNN",
            seed=seed,
        )
        baseline_acc = classifier_accuracy(
            corrupted.X_train,
            corrupted.y_train_corrupted,
            bundle.X_test,
            bundle.y_test,
            model_name="KNN",
            seed=seed,
        )
        rows.append(
            {
                "corruption_type": corruption_type,
                "baseline_accuracy": baseline_acc,
                "removal_accuracy": removal_acc,
                "removal_gain": removal_acc - baseline_acc,
                "mean_clean_value": float(
                    np.delete(shap.values, corrupted.corrupted_indices).mean()
                ),
                "mean_corrupted_value": float(
                    shap.values[corrupted.corrupted_indices].mean()
                ),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def run_repeated_seed_experiment(
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    corruption_rate: float = 0.2,
    n_iterations: int = 60,
) -> pd.DataFrame:
    """Estimate robustness across independent splits and corruptions."""

    rows = []
    for seed in seeds:
        result = run_main_label_experiment(
            seed=seed,
            corruption_rate=corruption_rate,
            n_iterations=n_iterations,
        )
        metrics = result["metrics"].copy()
        metrics["seed"] = seed
        rows.append(metrics)
    return pd.concat(rows, ignore_index=True)


def run_model_transfer_experiment(
    main_result: Dict[str, object],
    seed: int = 42,
) -> pd.DataFrame:
    """Test whether KNN-Shapley-selected fixes transfer to other learners."""

    bundle: DatasetBundle = main_result["bundle"]
    corrupted: CorruptedDataset = main_result["corrupted"]
    rankings: Dict[str, Array] = main_result["rankings"]
    budget = len(corrupted.corrupted_indices)
    rows = []
    for model_name in ["KNN", "Logistic", "RandomForest"]:
        baseline = classifier_accuracy(
            corrupted.X_train,
            corrupted.y_train_corrupted,
            bundle.X_test,
            bundle.y_test,
            model_name=model_name,
            seed=seed,
        )
        clean = classifier_accuracy(
            corrupted.X_train,
            bundle.y_train,
            bundle.X_test,
            bundle.y_test,
            model_name=model_name,
            seed=seed,
        )
        for method, values in rankings.items():
            selected = select_lowest(values, budget)
            fixed = accuracy_after_relabeling(
                corrupted.X_train,
                corrupted.y_train_corrupted,
                bundle.y_train,
                bundle.X_test,
                bundle.y_test,
                selected,
                model_name=model_name,
                seed=seed,
            )
            rows.append(
                {
                    "model": model_name,
                    "method": method,
                    "baseline_accuracy": baseline,
                    "fixed_accuracy": fixed,
                    "clean_label_accuracy": clean,
                    "gain_over_corrupted": fixed - baseline,
                    "gap_closed_fraction": (
                        (fixed - baseline) / (clean - baseline)
                        if clean > baseline
                        else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def run_source_experiment(
    seed: int = 42,
    n_iterations: int = 100,
    n_sources: int = 10,
    bad_source: int = 3,
) -> pd.DataFrame:
    """Run group/source-level Data Shapley with one bad source."""

    bundle = load_scaled_breast_cancer(seed=seed)
    sources = source_groups(bundle.y_train, n_sources=n_sources, seed=seed)
    y_corrupted, corrupted_indices = corrupt_sources(
        bundle.y_train,
        sources,
        bad_source=bad_source,
        seed=seed + 500,
    )
    shap = tmc_shapley_knn(
        bundle.X_train,
        y_corrupted,
        bundle.X_test,
        bundle.y_test,
        n_iterations=n_iterations,
        seed=seed + 600,
        sources=sources,
    )
    return source_value_table(sources, shap.values, corrupted_indices, bad_source)


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    """Save a dataframe with a stable directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def plot_value_distribution(
    values: Array,
    corrupted_indices: Array,
    path: Path,
) -> None:
    """Plot clean vs corrupted Shapley value distributions."""

    mask = np.zeros(len(values), dtype=bool)
    mask[corrupted_indices] = True
    plt.figure(figsize=(8, 5))
    plt.hist(values[~mask], bins=26, alpha=0.72, label="Clean", color="#2e7d32")
    plt.hist(
        values[mask],
        bins=18,
        alpha=0.72,
        label="Corrupted",
        color="#c62828",
    )
    plt.axvline(0, color="black", linewidth=1, alpha=0.55)
    plt.xlabel("Estimated TMC-Shapley value")
    plt.ylabel("Training points")
    plt.title("Low Data Shapley Values Concentrate on Corrupted Labels")
    plt.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180)
    plt.close()


def plot_method_metrics(metrics: pd.DataFrame, path: Path) -> None:
    """Plot precision and repair gain for the main methods."""

    show = metrics[metrics["method"].isin(["TMC-Shapley", "LOO", "Loss", "Random"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    colors = {
        "TMC-Shapley": "#2e7d32",
        "LOO": "#ef6c00",
        "Loss": "#1565c0",
        "Random": "#757575",
    }
    axes[0].bar(
        show["method"],
        100 * show["precision_at_budget"],
        color=[colors[m] for m in show["method"]],
    )
    axes[0].set_ylabel("Corrupted labels found (%)")
    axes[0].set_title("Detection with 20% audit budget")
    axes[0].set_ylim(0, 100)
    axes[0].axhline(20, color="#b71c1c", linestyle="--", linewidth=1, alpha=0.6)

    axes[1].bar(
        show["method"],
        100 * show["relabel_gain"],
        color=[colors[m] for m in show["method"]],
    )
    axes[1].set_ylabel("Accuracy gain after relabeling (points)")
    axes[1].set_title("Utility of auditing selected points")
    axes[1].axhline(0, color="black", linewidth=1, alpha=0.45)
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180)
    plt.close()


def plot_cleaning_curve(curve: pd.DataFrame, path: Path) -> None:
    """Plot accuracy recovery as more labels are audited."""

    plt.figure(figsize=(8, 5))
    colors = {
        "TMC-Shapley": "#2e7d32",
        "LOO": "#ef6c00",
        "Loss": "#1565c0",
        "Random": "#757575",
    }
    for method, group in curve.groupby("method"):
        group = group.sort_values("budget_fraction")
        plt.plot(
            100 * group["budget_fraction"],
            100 * group["accuracy"],
            marker="o",
            linewidth=2,
            label=method,
            color=colors.get(method),
        )
    baseline = curve["baseline_accuracy"].iloc[0]
    clean = curve["clean_accuracy"].iloc[0]
    plt.axhline(100 * baseline, color="black", linestyle="--", linewidth=1, alpha=0.5)
    plt.axhline(100 * clean, color="#2e7d32", linestyle=":", linewidth=1, alpha=0.7)
    plt.xlabel("Training labels audited and corrected (%)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Budgeted Data Cleaning Curve")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180)
    plt.close()


def plot_convergence(convergence: pd.DataFrame, path: Path) -> None:
    """Plot convergence of detection and rank stability."""

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(
        convergence["iterations"],
        100 * convergence["precision_at_budget"],
        marker="o",
        color="#2e7d32",
        label="Corruption detection",
    )
    ax1.axhline(20, color="#b71c1c", linestyle="--", linewidth=1, alpha=0.55)
    ax1.set_xlabel("TMC permutations")
    ax1.set_ylabel("Corrupted labels found (%)", color="#2e7d32")
    ax1.tick_params(axis="y", labelcolor="#2e7d32")
    ax1.set_ylim(0, 100)

    ax2 = ax1.twinx()
    ax2.plot(
        convergence["iterations"],
        convergence["spearman_with_full"],
        marker="s",
        color="#1565c0",
        label="Spearman vs full run",
    )
    ax2.set_ylabel("Rank correlation with full run", color="#1565c0")
    ax2.tick_params(axis="y", labelcolor="#1565c0")
    ax2.set_ylim(0, 1.02)
    plt.title("TMC-Shapley Convergence")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180)
    plt.close()


def plot_source_values(source_df: pd.DataFrame, path: Path) -> None:
    """Plot source-level Shapley values."""

    ordered = source_df.sort_values("source_id")
    colors = np.where(ordered["is_bad_source"], "#c62828", "#1565c0")
    plt.figure(figsize=(8, 4.8))
    plt.bar(ordered["source_id"].astype(str), ordered["source_shapley_value"], color=colors)
    plt.axhline(0, color="black", linewidth=1, alpha=0.5)
    plt.xlabel("Data source / provider")
    plt.ylabel("Group Shapley value")
    plt.title("Source-Level Data Shapley Flags the Bad Provider")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180)
    plt.close()


def run_all_experiments(
    output_dir: str | Path = "extension_results",
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """Run every report extension and save CSV/PNG artifacts."""

    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    main = run_main_label_experiment(seed=seed, n_iterations=120)
    metrics = main["metrics"]
    save_dataframe(metrics, output_dir / "main_method_metrics.csv")

    plot_value_distribution(
        main["shapley"].values,
        main["corrupted"].corrupted_indices,
        figures_dir / "main_shapley_distribution.png",
    )
    plot_method_metrics(metrics, figures_dir / "main_method_comparison.png")

    budgets = [
        0,
        int(0.05 * len(main["bundle"].y_train)),
        int(0.10 * len(main["bundle"].y_train)),
        int(0.15 * len(main["bundle"].y_train)),
        len(main["corrupted"].corrupted_indices),
    ]
    curve = budgeted_cleaning_curve(
        main["rankings"],
        main["corrupted"].X_train,
        main["corrupted"].y_train_corrupted,
        main["bundle"].y_train,
        main["bundle"].X_test,
        main["bundle"].y_test,
        budgets=budgets,
        seed=seed,
    )
    save_dataframe(curve, output_dir / "budgeted_cleaning_curve.csv")
    plot_cleaning_curve(curve, figures_dir / "budgeted_cleaning_curve.png")

    checkpoints = [5, 10, 20, 40, 80, 120]
    convergence = convergence_table(
        main["shapley"].marginals,
        main["corrupted"].corrupted_indices,
        checkpoints=checkpoints,
        budget=len(main["corrupted"].corrupted_indices),
    )
    save_dataframe(convergence, output_dir / "convergence.csv")
    plot_convergence(convergence, figures_dir / "convergence.png")

    corruption_types = run_corruption_type_experiment(seed=seed, n_iterations=60)
    save_dataframe(corruption_types, output_dir / "corruption_type_robustness.csv")

    repeated = run_repeated_seed_experiment(seeds=(0, 1, 2, 3, 4), n_iterations=60)
    save_dataframe(repeated, output_dir / "repeated_seed_metrics.csv")
    repeated_summary = (
        repeated.groupby("method")
        .agg(
            precision_mean=("precision_at_budget", "mean"),
            precision_std=("precision_at_budget", "std"),
            auroc_mean=("auroc", "mean"),
            relabel_gain_mean=("relabel_gain", "mean"),
            relabel_gain_std=("relabel_gain", "std"),
        )
        .reset_index()
    )
    save_dataframe(repeated_summary, output_dir / "repeated_seed_summary.csv")

    transfer = run_model_transfer_experiment(main, seed=seed)
    save_dataframe(transfer, output_dir / "model_transfer.csv")

    source_df = run_source_experiment(seed=seed, n_iterations=100)
    save_dataframe(source_df, output_dir / "source_level_shapley.csv")
    plot_source_values(source_df, figures_dir / "source_level_shapley.png")

    return {
        "main_method_metrics": metrics,
        "budgeted_cleaning_curve": curve,
        "convergence": convergence,
        "corruption_type_robustness": corruption_types,
        "repeated_seed_metrics": repeated,
        "repeated_seed_summary": repeated_summary,
        "model_transfer": transfer,
        "source_level_shapley": source_df,
    }


if __name__ == "__main__":
    run_all_experiments(Path(__file__).resolve().parent / "extension_results")
