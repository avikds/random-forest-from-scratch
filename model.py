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

# Step 4 - best_split (not yet solved)
# TODO: implement

# Step 5 - should_stop (not yet solved)
# TODO: implement

# Step 6 - leaf_prediction (not yet solved)
# TODO: implement

# Step 7 - build_tree (not yet solved)
# TODO: implement

# Step 8 - predict_example_tree (not yet solved)
# TODO: implement

# Step 9 - predict_tree (not yet solved)
# TODO: implement

# Step 10 - bootstrap_sample (not yet solved)
# TODO: implement

# Step 11 - feature_subset (not yet solved)
# TODO: implement

# Step 12 - train_forest (not yet solved)
# TODO: implement

# Step 13 - combine_predictions (not yet solved)
# TODO: implement

# Step 14 - predict_forest (not yet solved)
# TODO: implement

# Step 15 - accuracy (not yet solved)
# TODO: implement

