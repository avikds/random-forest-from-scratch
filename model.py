"""
Random Forest from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impurity
def impurity(labels):
    """Return a non-negative impurity score for a 1D array of integer class labels."""
    
    # Calculate the frequency of each class.
    _, counts = np.unique(labels, return_counts=True)
    
    # Convert counts to probabilities.
    probabilities = counts / len(labels)
    
    # Use Gini impurity: 1 - sum(p_i^2).
    return float(1.0 - np.sum(probabilities ** 2))

# Step 2 - split_dataset
def split_dataset(features, labels, feature_index, threshold):
    # Partition rows into left (feature <= threshold) and right (feature > threshold)
    left_mask = features[:, feature_index] <= threshold
    right_mask = features[:, feature_index] > threshold

    left_features = features[left_mask]
    left_labels = labels[left_mask]

    right_features = features[right_mask]
    right_labels = labels[right_mask]

    return left_features, left_labels, right_features, right_labels

# Step 3 - split_score
def impurity(labels):
    """Return a non-negative impurity score for a 1D array of integer class labels."""
    _, counts = np.unique(labels, return_counts=True)
    probabilities = counts / len(labels)
    return float(1.0 - np.sum(probabilities ** 2))


def split_score(parent_labels, left_labels, right_labels):
    # Calculate the impurity of the parent.
    parent_impurity = impurity(parent_labels)

    # Calculate the weighted impurity of the two child groups.
    n_parent = len(parent_labels)
    n_left = len(left_labels)
    n_right = len(right_labels)

    weighted_child_impurity = (
        (n_left / n_parent) * impurity(left_labels)
        + (n_right / n_parent) * impurity(right_labels)
    )

    # Positive values indicate that the split reduces impurity.
    return float(parent_impurity - weighted_child_impurity)

# Step 4 - best_split
def impurity(labels):
    """Return a non-negative impurity score for a 1D array of integer class labels."""
    if len(labels) == 0:
        return 0.0

    _, counts = np.unique(labels, return_counts=True)
    probabilities = counts / len(labels)

    return float(1.0 - np.sum(probabilities ** 2))


def split_dataset(features, labels, feature_index, threshold):
    """Partition rows into left (<= threshold) and right (> threshold) groups."""
    left_mask = features[:, feature_index] <= threshold
    right_mask = features[:, feature_index] > threshold

    return (
        features[left_mask],
        labels[left_mask],
        features[right_mask],
        labels[right_mask],
    )


def split_score(parent_labels, left_labels, right_labels):
    """Return the impurity reduction produced by a candidate split."""
    n_parent = len(parent_labels)

    if n_parent == 0:
        return 0.0

    parent_impurity = impurity(parent_labels)

    weighted_child_impurity = (
        (len(left_labels) / n_parent) * impurity(left_labels)
        + (len(right_labels) / n_parent) * impurity(right_labels)
    )

    return float(parent_impurity - weighted_child_impurity)


def best_split(features, labels, feature_indices):
    # Search for the feature and threshold with the largest impurity reduction.
    best_feature_index = None
    best_threshold = None
    best_score = 0.0

    for feature_index in feature_indices:
        values = features[:, feature_index]

        # Use midpoints between consecutive unique values as candidate thresholds.
        unique_values = np.unique(values)

        if len(unique_values) < 2:
            continue

        thresholds = (unique_values[:-1] + unique_values[1:]) / 2.0

        for threshold in thresholds:
            left_features, left_labels, right_features, right_labels = (
                split_dataset(features, labels, feature_index, threshold)
            )

            # Ignore splits that produce an empty child.
            if len(left_labels) == 0 or len(right_labels) == 0:
                continue

            score = split_score(labels, left_labels, right_labels)

            if score > best_score:
                best_score = score
                best_feature_index = feature_index
                best_threshold = threshold

    return {
        "feature_index": best_feature_index,
        "threshold": best_threshold,
        "score": float(best_score),
    }

# Step 5 - should_stop
def should_stop(labels, depth, max_depth, min_samples_split):
    """Return True if this node should become a leaf instead of splitting further."""

    # Stop if the node is already pure.
    if len(np.unique(labels)) <= 1:
        return True

    # Stop if the maximum allowed depth has been reached.
    if depth >= max_depth:
        return True

    # Stop if there are too few samples to perform a split.
    if len(labels) < min_samples_split:
        return True

    return False

# Step 6 - leaf_prediction
def leaf_prediction(labels):
    # Choose the most frequent class (majority vote).
    values, counts = np.unique(labels, return_counts=True)

    # np.unique returns sorted values, so ties are resolved
    # deterministically in favor of the smaller class label.
    return int(values[np.argmax(counts)])

# Step 7 - build_tree
def impurity(labels):
    """Return a non-negative impurity score for a 1D array of integer class labels."""
    if len(labels) == 0:
        return 0.0

    _, counts = np.unique(labels, return_counts=True)
    probabilities = counts / len(labels)

    return float(1.0 - np.sum(probabilities ** 2))


def split_dataset(features, labels, feature_index, threshold):
    """Partition rows into left (<= threshold) and right (> threshold) groups."""
    left_mask = features[:, feature_index] <= threshold
    right_mask = features[:, feature_index] > threshold

    return (
        features[left_mask],
        labels[left_mask],
        features[right_mask],
        labels[right_mask],
    )


def split_score(parent_labels, left_labels, right_labels):
    """Return the impurity reduction produced by a candidate split."""
    n_parent = len(parent_labels)

    if n_parent == 0:
        return 0.0

    parent_impurity = impurity(parent_labels)

    weighted_child_impurity = (
        (len(left_labels) / n_parent) * impurity(left_labels)
        + (len(right_labels) / n_parent) * impurity(right_labels)
    )

    return float(parent_impurity - weighted_child_impurity)


def best_split(features, labels, feature_indices):
    """Find the feature and threshold that give the best impurity reduction."""
    best_feature_index = None
    best_threshold = None
    best_score = 0.0

    for feature_index in feature_indices:
        values = features[:, feature_index]
        unique_values = np.unique(values)

        if len(unique_values) < 2:
            continue

        # Candidate thresholds are midpoints between consecutive values.
        thresholds = (unique_values[:-1] + unique_values[1:]) / 2.0

        for threshold in thresholds:
            _, left_labels, _, right_labels = split_dataset(
                features, labels, feature_index, threshold
            )

            if len(left_labels) == 0 or len(right_labels) == 0:
                continue

            score = split_score(labels, left_labels, right_labels)

            if score > best_score:
                best_score = score
                best_feature_index = feature_index
                best_threshold = threshold

    return {
        "feature_index": best_feature_index,
        "threshold": best_threshold,
        "score": float(best_score),
    }


def should_stop(labels, depth, max_depth, min_samples_split):
    """Return True if this node should become a leaf."""
    if len(np.unique(labels)) <= 1:
        return True

    if depth >= max_depth:
        return True

    if len(labels) < min_samples_split:
        return True

    return False


def leaf_prediction(labels):
    """Return the majority class label."""
    values, counts = np.unique(labels, return_counts=True)
    return int(values[np.argmax(counts)])


def build_tree(
    features,
    labels,
    max_depth=10,
    min_samples_split=2,
    feature_subset=None,
    depth=0,
):
    # Stop growing and create a leaf when the stopping conditions are met.
    if should_stop(labels, depth, max_depth, min_samples_split):
        return {
            "leaf": True,
            "prediction": leaf_prediction(labels),
        }

    # If no feature subset is specified, all columns are candidates.
    if feature_subset is None:
        feature_indices = list(range(features.shape[1]))
    else:
        feature_indices = list(feature_subset)

    # Find the best available split.
    split = best_split(features, labels, feature_indices)

    # If no useful split exists, make this node a leaf.
    if split["feature_index"] is None or split["score"] <= 0.0:
        return {
            "leaf": True,
            "prediction": leaf_prediction(labels),
        }

    feature_index = split["feature_index"]
    threshold = split["threshold"]

    # Partition the data using the selected split.
    left_features, left_labels, right_features, right_labels = split_dataset(
        features, labels, feature_index, threshold
    )

    # Recursively build the left and right subtrees.
    left_node = build_tree(
        left_features,
        left_labels,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        feature_subset=feature_subset,
        depth=depth + 1,
    )

    right_node = build_tree(
        right_features,
        right_labels,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        feature_subset=feature_subset,
        depth=depth + 1,
    )

    # Return the internal node.
    return {
        "leaf": False,
        "feature_index": int(feature_index),
        "threshold": float(threshold),
        "left": left_node,
        "right": right_node,
    }

# Step 8 - predict_example_tree
def predict_example_tree(tree, example):
    # Keep following the tree until a leaf node is reached.
    while not tree["leaf"]:
        feature_index = tree["feature_index"]
        threshold = tree["threshold"]

        # Values at or below the threshold go left;
        # values above the threshold go right.
        if example[feature_index] <= threshold:
            tree = tree["left"]
        else:
            tree = tree["right"]

    # Return the stored leaf prediction as a plain Python int.
    return int(tree["prediction"])

# Step 9 - predict_tree
def predict_example_tree(tree, example):
    # Walk the example down the tree until a leaf is reached.
    while not tree["leaf"]:
        feature_index = tree["feature_index"]
        threshold = tree["threshold"]

        if example[feature_index] <= threshold:
            tree = tree["left"]
        else:
            tree = tree["right"]

    return int(tree["prediction"])


def predict_tree(tree, features):
    """Predict class labels for every row of `features` using a fitted decision tree.

    tree: dict returned by build_tree
    features: np.ndarray of shape (n, d)
    returns: np.ndarray of shape (n,) with integer class labels
    """
    # Predict each example independently using the fitted tree.
    predictions = [
        predict_example_tree(tree, example)
        for example in features
    ]

    return np.asarray(predictions, dtype=int)

# Step 10 - bootstrap_sample
def bootstrap_sample(features, labels, rng):
    # Number of training examples.
    n_samples = len(features)

    # Draw n_samples row indices uniformly with replacement.
    indices = rng.integers(0, n_samples, size=n_samples)

    # Use the same indices for features and labels to preserve alignment.
    sampled_features = features[indices]
    sampled_labels = labels[indices]

    return sampled_features, sampled_labels

# Step 11 - feature_subset
def feature_subset(num_features, num_to_pick, rng):
    # Randomly choose distinct feature indices without replacement.
    return rng.choice(
        num_features,
        size=num_to_pick,
        replace=False
    ).astype(int)

# Step 12 - train_forest
def train_forest(
    features,
    labels,
    num_trees=10,
    max_depth=10,
    min_samples_split=2,
    num_features_per_split=None,
    random_state=0,
):
    # Create a reproducible random number generator.
    rng = np.random.default_rng(random_state)

    num_features = features.shape[1]

    # Default to round(sqrt(d)), with a minimum of 1 feature.
    if num_features_per_split is None:
        num_features_per_split = max(1, round(np.sqrt(num_features)))

    # Ensure the requested number of features is valid.
    num_features_per_split = min(num_features_per_split, num_features)

    forest = []

    for _ in range(num_trees):
        # Bootstrap the training rows with replacement.
        sampled_features, sampled_labels = bootstrap_sample(
            features, labels, rng
        )

        # Select a distinct random subset of features for this tree.
        selected_features = feature_subset(
            num_features,
            num_features_per_split,
            rng,
        )

        # Grow a decision tree using the bootstrap sample and
        # the selected feature subset.
        tree = build_tree(
            sampled_features,
            sampled_labels,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            feature_subset=selected_features,
        )

        forest.append(
            {
                "tree": tree,
                "feature_indices": selected_features,
            }
        )

    return forest

# Step 13 - combine_predictions
def combine_predictions(tree_predictions):
    # Majority vote across trees for each example.
    num_examples = tree_predictions.shape[1]
    predictions = np.empty(num_examples, dtype=int)

    for i in range(num_examples):
        votes = tree_predictions[:, i]

        # Count the votes for each class.
        classes, counts = np.unique(votes, return_counts=True)

        # Select the class with the most votes.
        # np.unique sorts classes, so ties are resolved
        # deterministically in favor of the smaller class label.
        predictions[i] = classes[np.argmax(counts)]

    return predictions

# Step 14 - predict_forest
def predict_forest(forest, features):
    # Collect predictions from every tree in the forest.
    tree_predictions = []

    for entry in forest:
        tree = entry["tree"]
        predictions = predict_tree(tree, features)
        tree_predictions.append(predictions)

    # Convert the list of per-tree predictions into a 2D array:
    # shape = (num_trees, num_examples)
    tree_predictions = np.asarray(tree_predictions, dtype=int)

    # Combine the trees' votes using majority voting.
    return combine_predictions(tree_predictions)

# Step 15 - accuracy
def accuracy(predictions, labels):
    # Compare each prediction with the corresponding true label.
    correct = np.sum(predictions == labels)

    # Return the fraction of correct predictions as a Python float.
    return float(correct / len(labels))

