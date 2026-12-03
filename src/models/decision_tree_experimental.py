import json
from pathlib import Path

import numpy as np

from .decision_tree import DecisionTreeC45, Split


class ExperimentalDecisionTreeC45(DecisionTreeC45):
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 min_gain=0.0, prune=True, confidence_factor=0.25,
                 numeric_selection="gain_ratio", probability_alpha=0.0, mdl_correction=False):
        super().__init__(max_depth, min_samples_split, min_samples_leaf,
                         min_gain, prune, confidence_factor)
        if numeric_selection not in ("gain_ratio", "gain"):
            raise ValueError("Pilihan batas numerik harus gain atau gain_ratio.")
        if not np.isfinite(probability_alpha) or probability_alpha < 0:
            raise ValueError("Nilai smoothing harus nonnegatif dan berhingga.")
        self.numeric_selection = numeric_selection
        self.probability_alpha = float(probability_alpha)
        self.mdl_correction = bool(mdl_correction)
        if self.mdl_correction and numeric_selection != "gain":
            raise ValueError("Koreksi MDL memakai pemilihan threshold dengan gain.")

    # Pemilihan threshold dengan information gain: https://arxiv.org/pdf/cs/9603103 bagian 3.
    # Koreksi MDL opsional memakai log2(jumlah threshold) dibagi total bobot node.
    def _numeric_split(self, column, labels, weights, index):
        if self.numeric_selection == "gain_ratio":
            return super()._numeric_split(column, labels, weights, index)
        values = np.asarray(column, dtype=float)
        known = np.isfinite(values)
        if known.sum() < 2:
            return None
        order = np.argsort(values[known], kind="stable")
        sorted_values = values[known][order]
        sorted_labels = labels[known][order]
        sorted_weights = weights[known][order]
        class_weights = np.eye(len(self.classes_))[sorted_labels] * sorted_weights[:, None]
        accumulated = class_weights.cumsum(axis=0)
        positions = np.flatnonzero(sorted_values[:-1] < sorted_values[1:])
        if len(positions) == 0:
            return None
        left_counts = accumulated[positions]
        right_counts = np.maximum(0.0, accumulated[-1] - left_counts)
        left_weights = left_counts.sum(axis=1)
        right_weights = right_counts.sum(axis=1)
        valid = ((left_weights >= self.min_samples_leaf - 1e-12)
                 & (right_weights >= self.min_samples_leaf - 1e-12))
        if not valid.any():
            return None
        threshold_count = len(positions)
        positions = positions[valid]
        left_counts, right_counts = left_counts[valid], right_counts[valid]
        left_weights, right_weights = left_weights[valid], right_weights[valid]
        known_weight = float(sorted_weights.sum())
        total_weight = float(weights.sum())
        known_entropy = float(self._entropy_from_counts(accumulated[-1]))
        remaining = (left_weights * self._entropy_from_counts(left_counts)
                     + right_weights * self._entropy_from_counts(right_counts)) / known_weight
        gains = np.maximum(0.0, known_weight / total_weight * (known_entropy - remaining))
        unknown_weights = np.full(len(positions), max(0.0, total_weight - known_weight))
        split_infos = self._entropy_from_counts(np.column_stack([left_weights, right_weights, unknown_weights]))
        ratios = np.divide(gains, split_infos, out=np.zeros_like(gains), where=split_infos > 1e-12)
        best = int(np.argmax(gains))
        if self.mdl_correction:
            gains = np.maximum(0.0, gains - np.log2(threshold_count) / total_weight)
            ratios = np.divide(gains, split_infos, out=np.zeros_like(gains), where=split_infos > 1e-12)
        lower, upper = sorted_values[positions[best]:positions[best] + 2]
        threshold = float(lower / 2.0 + upper / 2.0)
        if threshold <= lower or threshold > upper:
            threshold = float(upper)
        branches = {"left": known & (values < threshold), "right": known & (values >= threshold)}
        probabilities = {"left": float(left_weights[best] / known_weight),
                         "right": float(right_weights[best] / known_weight)}
        return Split(index, "numeric", float(gains[best]), float(ratios[best]), float(split_infos[best]),
                     threshold, branches, probabilities, ~known)

    # Laplace/additive smoothing: https://weka.sourceforge.io/doc.stable/weka/classifiers/trees/J48.html
    # Adaptasi untuk distribusi leaf, aturan, dan kelas default.
    def _probabilities(self, counts):
        counts = np.asarray(counts, dtype=float) + self.probability_alpha
        return counts / counts.sum()

    def _predict_row(self, node, row):
        if node.is_leaf:
            return self._probabilities(node.class_counts)
        value = row[node.feature_index]
        if not self._is_missing(value):
            branch = ("left" if value < node.threshold else "right") if (
                node.feature_type == "numeric"
            ) else str(value)
            if branch in node.children:
                return self._predict_row(node.children[branch], row)
        probability = np.zeros(len(self.classes_))
        for branch, child in node.children.items():
            probability += node.branch_probabilities[branch] * self._predict_row(child, row)
        return probability

    def predict_proba(self, features):
        if self.probability_alpha == 0:
            return super().predict_proba(features)
        self._check_fitted()
        matrix = self._convert_matrix(self._get_matrix(features))
        probabilities = np.empty((len(matrix), len(self.classes_)))
        remaining = np.ones(len(matrix), dtype=bool)
        for rule in self.rules_:
            matched = remaining & self._rule_matches(rule.conditions, matrix)
            probabilities[matched] = self._probabilities(rule.class_counts)
            remaining[matched] = False
        for index in np.flatnonzero(remaining):
            row = matrix[index]
            unknown = any(self._is_missing(value) or (
                column in self.category_values_ and value not in self.category_values_[column]
            ) for column, value in enumerate(row))
            probability = (self._predict_row(self.root_, row) if not self.prune or unknown
                           else self._probabilities(self.default_counts_))
            probabilities[index] = probability / probability.sum()
        return probabilities

    def save(self, path):
        path = super().save(path)
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["parameters"].update({"numeric_selection": self.numeric_selection,
                                   "probability_alpha": self.probability_alpha,
                                   "mdl_correction": self.mdl_correction})
        path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        return path
