"""
Plots for the qualitative analysis of the features: do the classes look different?
They work on the merged table made by rename_and_merge(), once the windows are labelled
(e.g. with add_labels_LIAS()), for any feature type: TSFresh, MOMENT or Mantis.

Four views, from simplest to most involved:
    - Histograms: one feature at a time.
    - PCA: all features squeezed to 2 dimensions, without using the labels.
    - t-SNE: all features squeezed to 2 dimensions keeping neighbours together, without the labels.
    - LDA: all features squeezed to the dimensions that best separate the classes, using the labels.
Every function draws the classes in the same order, so a class has the same colour in all four.
"""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import f_classif
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from common.feature_merging import FEATURE_TYPES


def get_feature_columns(df: pd.DataFrame, feature_type: str) -> list[str]:
    """
    Returns the feature columns of one type: the ones named '<feature_type>_...', which is
    how rename_and_merge() names them (e.g. 'moment_a_17').

    Raises:
        ValueError: If feature_type is not supported or df has no such columns.
    """
    if feature_type not in FEATURE_TYPES:
        raise ValueError(f"feature_type must be one of {FEATURE_TYPES}, not '{feature_type}'.")

    feature_cols = [col for col in df.columns if str(col).startswith(f"{feature_type}_")]
    if not feature_cols:
        raise ValueError(f"df has no '{feature_type}_...' columns. Is it really a {feature_type} table?")
    return feature_cols


def wrap_feature_name(name: str, width: int = 35) -> str:
    """
    Splits a long feature name over several lines so it fits above a subplot, breaking
    only after the '__' that TSFresh puts between the parts of its names
    (e.g. 'tsfresh_a_value__permutation_entropy__dimension_8__tau_1').
    Short names, like the MOMENT and Mantis ones, come back unchanged.
    """
    parts = name.split("__")
    lines = [parts[0]]
    for part in parts[1:]:
        if len(lines[-1]) + 2 + len(part) <= width:
            lines[-1] += "__" + part
        else:
            lines[-1] += "__"
            lines.append(part)
    return "\n".join(lines)


def rank_features_by_f_score(df: pd.DataFrame,
                             feature_type: str,
                             label_col: str = "class") -> pd.Series:
    """
    Scores every feature by how well it separates the classes on its own, best first.

    The score is the ANOVA F-score: the spread of the class means divided by the spread
    inside each class. A high score means the classes sit at clearly different values of
    that feature; a score near 0 means the classes overlap. It looks at one feature at a
    time, so it cannot see features that only separate the classes together.

    Args:
        df (pd.DataFrame): Labelled windows, one row each, with a label_col column.
        feature_type (str): Which features to score: "tsfresh", "moment" or "mantis".
        label_col (str): The column holding the class of each window.

    Returns:
        pd.Series: The F-score of each feature column, sorted from highest to lowest.
    """
    if label_col not in df.columns:
        raise ValueError(f"df has no '{label_col}' column. Label the windows first, e.g. with add_labels_LIAS().")

    feature_cols = get_feature_columns(df, feature_type)
    # float64: the embeddings come as float32, which is not precise enough for the small F-scores
    f_scores, _ = f_classif(df[feature_cols].astype("float64"), df[label_col])

    # A feature that is the same in every window gets NaN (0 divided by 0). It separates nothing, so 0.
    f_scores = np.nan_to_num(f_scores, nan=0.0)
    return pd.Series(f_scores, index=feature_cols).sort_values(ascending=False)


def plot_class_histograms(df: pd.DataFrame,
                          feature_type: str,
                          features: list[str] | None = None,
                          top_k: int = 6,
                          label_col: str = "class",
                          class_names: dict | None = None,
                          bins: int = 40,
                          n_cols: int = 3,
                          scaled: bool = False) -> plt.Figure:
    """
    For a few features, draws one histogram per class on the same axes, to see whether the
    classes take different values.

    If features is not given, the top_k features with the highest F-score are drawn
    (see rank_features_by_f_score()), so the plot shows the best case for this feature type.
    Each histogram is normalized (density=True), so a class with more windows does not
    look bigger.

    With scaled=True the features are standardized first (mean 0, standard deviation 1),
    as the models see them after scale_features(). Standardizing only shifts and stretches
    each feature, so the shapes stay the same and only the values on the x-axis change.

    Args:
        df (pd.DataFrame): Labelled windows, one row each, with a label_col column.
        feature_type (str): Which features to draw: "tsfresh", "moment" or "mantis".
        features (list[str] | None): The feature columns to draw. None picks the best top_k.
        top_k (int): How many features to draw when features is None.
        label_col (str): The column holding the class of each window.
        class_names (dict | None): Display name of each class, e.g.
            {1: "healthy", 2: "1 broken bar", 3: "2 broken bars"}. None shows the raw labels.
        bins (int): Number of bins of each histogram.
        n_cols (int): Number of plots per row.
        scaled (bool): Draw the standardized features instead of the raw ones.

    Returns:
        plt.Figure: The figure, one subplot per feature.
    """
    feature_cols = get_feature_columns(df, feature_type)
    if features is None:
        features = list(rank_features_by_f_score(df, feature_type, label_col).index[:top_k])
    else:
        unknown = [col for col in features if col not in feature_cols]
        if unknown:
            raise ValueError(f"These are not {feature_type} feature columns of df: {unknown}")

    if scaled:
        df = df.copy()
        df[feature_cols] = get_scaled_features(df, feature_type)

    classes = sorted(df[label_col].unique())
    n_rows = math.ceil(len(features) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows), squeeze=False)

    for ax, feature in zip(axes.flat, features):
        # Same bin edges for every class, so their bars line up and can be compared
        bin_edges = np.histogram_bin_edges(df[feature], bins=bins)
        for label in classes:
            values = df.loc[df[label_col] == label, feature]
            name = class_names.get(label, label) if class_names else label
            ax.hist(values, bins=bin_edges, density=True, alpha=0.5, label=str(name))
        ax.set_title(wrap_feature_name(feature), fontsize=10)
        ax.set_xlabel("scaled feature value" if scaled else "feature value")
        ax.set_ylabel("density")

    # Hide the empty subplots of the last row
    for ax in axes.flat[len(features):]:
        ax.set_visible(False)

    axes.flat[0].legend(title=label_col)
    fig.suptitle(f"{feature_type} features, {scaling_label(scaled)}: value distribution per class")
    fig.tight_layout()
    return fig


def scatter_by_class(ax: plt.Axes,
                     points: np.ndarray,
                     labels: pd.Series,
                     class_names: dict | None = None) -> None:
    """
    Draws 2-D points on ax, one colour per class, in sorted class order (the same order
    as the histograms, so the colours match).

    Args:
        ax (plt.Axes): Where to draw.
        points (np.ndarray): Shape (n_windows, 2), one row per window.
        labels (pd.Series): The class of each window, in the same order as points.
        class_names (dict | None): Display name of each class. None shows the raw labels.
    """
    labels = np.asarray(labels)
    for label in sorted(np.unique(labels)):
        in_class = labels == label
        name = class_names.get(label, label) if class_names else label
        ax.scatter(points[in_class, 0], points[in_class, 1], s=8, alpha=0.6, label=str(name))


def get_scaled_features(df: pd.DataFrame, feature_type: str) -> np.ndarray:
    """
    Returns the features of one type, standardized (mean 0, standard deviation 1).

    The scaler is fit on all of df: these plots only look at the data, nothing is
    evaluated on it, so there is nothing to leak.
    """
    return StandardScaler().fit_transform(df[get_feature_columns(df, feature_type)].astype("float64"))


def get_features(df: pd.DataFrame, feature_type: str, scaled: bool) -> np.ndarray:
    """
    Returns the features of one type as a float64 array, standardized if scaled is True.

    PCA and t-SNE compare features with each other, so without scaling the features with
    the largest values dominate. Drawing both shows how much that matters for a feature type.
    """
    if scaled:
        return get_scaled_features(df, feature_type)
    return df[get_feature_columns(df, feature_type)].to_numpy(dtype="float64")


def scaling_label(scaled: bool) -> str:
    """The words added to a plot's title to say whether the features were scaled."""
    return "after scaling" if scaled else "before scaling"


def plot_pca(df: pd.DataFrame,
             feature_type: str,
             scaled: bool = True,
             label_col: str = "class",
             class_names: dict | None = None) -> plt.Figure:
    """
    Projects every window onto the first 2 principal components of the features and
    colours each point by its class.

    PCA does not see the labels: it keeps the 2 directions along which the windows vary
    the most. If the classes form separate groups here, the biggest differences between
    windows are the differences between classes. The axis labels say how much of the
    total variance each component keeps; if it is small, the plot shows only a small part
    of the picture. Before scaling, the features with the largest values decide the
    directions on their own.

    Args:
        df (pd.DataFrame): Labelled windows, one row each, with a label_col column.
        feature_type (str): Which features to use: "tsfresh", "moment" or "mantis".
        scaled (bool): Standardize the features first (mean 0, standard deviation 1).
        label_col (str): The column holding the class of each window.
        class_names (dict | None): Display name of each class. None shows the raw labels.

    Returns:
        plt.Figure: The figure.
    """
    pca = PCA(n_components=2)
    points = pca.fit_transform(get_features(df, feature_type, scaled))
    variance = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(6, 5))
    scatter_by_class(ax, points, df[label_col], class_names)
    ax.set_xlabel(f"PC 1 ({variance[0]:.1f}% of variance)")
    ax.set_ylabel(f"PC 2 ({variance[1]:.1f}% of variance)")
    ax.legend(title=label_col, markerscale=2)
    ax.set_title(f"{feature_type} features: PCA, {scaling_label(scaled)}")
    fig.tight_layout()
    return fig


def plot_tsne(df: pd.DataFrame,
              feature_type: str,
              scaled: bool = True,
              perplexity: float = 30,
              seed: int = 42,
              label_col: str = "class",
              class_names: dict | None = None) -> plt.Figure:
    """
    Maps every window to 2-D with t-SNE and colours each point by its class.

    t-SNE does not see the labels: it places windows that are close in the feature space
    close in the plot. Read it for which windows end up together, not for distances: the
    size of a group and the gap between two groups mean nothing. The result depends on
    perplexity (roughly, how many neighbours each window pays attention to) and on the
    seed, so a group worth reporting should stay when those change.

    As is usual, the features are first reduced to 50 dimensions with PCA, which removes
    noise and makes t-SNE much faster.

    Args:
        df (pd.DataFrame): Labelled windows, one row each, with a label_col column.
        feature_type (str): Which features to use: "tsfresh", "moment" or "mantis".
        scaled (bool): Standardize the features first (mean 0, standard deviation 1).
        perplexity (float): Roughly the number of neighbours of each window. Usually 5 to 50.
        seed (int): Seed of the random start of t-SNE.
        label_col (str): The column holding the class of each window.
        class_names (dict | None): Display name of each class. None shows the raw labels.

    Returns:
        plt.Figure: The figure.
    """
    X = get_features(df, feature_type, scaled)
    X = PCA(n_components=min(50, X.shape[1]), random_state=seed).fit_transform(X)
    points = TSNE(n_components=2, perplexity=perplexity, random_state=seed).fit_transform(X)

    fig, ax = plt.subplots(figsize=(6, 5))
    scatter_by_class(ax, points, df[label_col], class_names)
    ax.set_xticks([])  # t-SNE coordinates have no meaning, so no ticks
    ax.set_yticks([])
    ax.legend(title=label_col, markerscale=2)
    ax.set_title(f"{feature_type} features: t-SNE, {scaling_label(scaled)}\n"
                 f"(perplexity {perplexity}, seed {seed})")
    fig.tight_layout()
    return fig


def plot_lda(train_df: pd.DataFrame,
             test_df: pd.DataFrame,
             feature_type: str,
             scaled: bool = True,
             label_col: str = "class",
             class_names: dict | None = None) -> plt.Figure:
    """
    Projects the windows onto the 2 directions that best separate the classes (LDA),
    learnt on the training windows, and draws the training and the test windows side by side.

    Unlike PCA and t-SNE, LDA uses the labels: it looks for the directions where the class
    means are far apart and each class is tight. With many features it can separate the
    training windows well even when nothing real separates them, so the left plot alone
    proves little. The right plot is the honest one: test windows from files LDA has never
    seen. If they fall in the same groups, the separation is real.

    With scaled=True the features are standardized with the training set's mean and
    standard deviation. LDA uses shrinkage (solver "eigen", shrinkage "auto"), which keeps
    it stable when there are many features compared to windows, as with MOMENT. With k
    classes LDA has at most k - 1 directions, so a 2-D plot needs at least 3 classes.

    Args:
        train_df (pd.DataFrame): Training windows, with a label_col column. LDA is fit on them.
        test_df (pd.DataFrame): Test windows, with a label_col column. Only projected.
        feature_type (str): Which features to use: "tsfresh", "moment" or "mantis".
        scaled (bool): Standardize the features first, with the training set's mean and std.
        label_col (str): The column holding the class of each window.
        class_names (dict | None): Display name of each class. None shows the raw labels.

    Returns:
        plt.Figure: The figure, training windows on the left and test windows on the right.

    Raises:
        ValueError: If the training windows have fewer than 3 classes.
    """
    if train_df[label_col].nunique() < 3:
        raise ValueError("LDA gives a 2-D plot only with at least 3 classes.")

    feature_cols = get_feature_columns(train_df, feature_type)
    X_train = train_df[feature_cols].to_numpy(dtype="float64")
    X_test = test_df[feature_cols].to_numpy(dtype="float64")
    if scaled:
        scaler = StandardScaler().fit(X_train)  # train set's mean and std only
        X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    lda = LinearDiscriminantAnalysis(n_components=2, solver="eigen", shrinkage="auto")
    lda.fit(X_train, train_df[label_col])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    panels = [(axes[0], X_train, train_df[label_col], "training windows (LDA fit on these)"),
              (axes[1], X_test, test_df[label_col], "test windows (unseen)")]
    for ax, X, labels, title in panels:
        scatter_by_class(ax, lda.transform(X), labels, class_names)
        ax.set_title(title)
        ax.set_xlabel("LD 1")
    axes[0].set_ylabel("LD 2")
    axes[0].legend(title=label_col, markerscale=2)
    fig.suptitle(f"{feature_type} features: LDA, {scaling_label(scaled)}")
    fig.tight_layout()
    return fig
