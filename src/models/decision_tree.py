import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist

import numpy as np


@dataclass
class Node:
    class_counts: list
    sample_count: int
    weight_sum: float
    entropy: float
    feature_index: int | None = None
    feature_type: str | None = None
    threshold: float | None = None
    gain: float = 0.0
    gain_ratio: float = 0.0
    split_info: float = 0.0
    branch_probabilities: dict = field(default_factory=dict)
    children: dict = field(default_factory=dict)

    @property
    def is_leaf(self):
        return not self.children


@dataclass
class Split:
    feature_index: int
    feature_type: str
    gain: float
    gain_ratio: float
    split_info: float
    threshold: float | None
    branches: dict
    branch_probabilities: dict
    missing: np.ndarray


@dataclass(frozen=True)
class Condition:
    feature_index: int
    feature_type: str
    threshold: float | None
    branch: str


@dataclass
class Rule:
    conditions: list
    class_index: int
    class_counts: list
    estimated_accuracy: float


# C4.5 dan pemilihan atribut: https://arxiv.org/pdf/cs/9603103
class DecisionTreeC45:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 min_gain=0.0, prune=True, confidence_factor=0.25):
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth tidak boleh negatif.")
        if min_samples_split < 2 or min_samples_leaf < 1:
            raise ValueError("Jumlah sampel minimum tidak valid.")
        if not np.isfinite(min_gain) or min_gain < 0:
            raise ValueError("min_gain harus bernilai nol atau lebih.")
        if not np.isfinite(confidence_factor) or not 0 < confidence_factor < 0.5:
            raise ValueError("confidence_factor harus di antara 0 dan 0.5.")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = float(min_gain)
        self.prune = prune
        self.confidence_factor = float(confidence_factor)
        self.root_ = None

    @staticmethod
    def _is_missing(value):
        if value is None or type(value).__name__ in ("NAType", "NaTType"):
            return True
        if isinstance(value, str):
            return not value.strip()
        try:
            return bool(np.isnan(value)) or bool(np.isinf(value))
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _category_value(value):
        if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
            if value == int(value):
                return str(int(value))
        return str(value)

    @staticmethod
    def _entropy_from_counts(counts):
        counts = np.asarray(counts, dtype=float)
        total = counts.sum(axis=-1, keepdims=True)
        probabilities = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
        logarithms = np.zeros_like(probabilities)
        np.log2(probabilities, out=logarithms, where=probabilities > 0)
        return -(probabilities * logarithms).sum(axis=-1)

    @staticmethod
    def entropy(labels, sample_weight=None):
        labels = np.asarray(labels)
        weights = DecisionTreeC45._get_weights(len(labels), sample_weight, allow_empty=True)
        if len(labels) == 0:
            return 0.0
        _, encoded = np.unique(labels, return_inverse=True)
        counts = np.bincount(encoded, weights=weights)
        return float(DecisionTreeC45._entropy_from_counts(counts))

    @staticmethod
    def _get_weights(size, sample_weight, allow_empty=False):
        weights = np.ones(size) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if weights.ndim != 1 or len(weights) != size:
            raise ValueError("Panjang sample_weight harus sama dengan jumlah baris.")
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Bobot harus berhingga dan nonnegatif.")
        if not (allow_empty and size == 0) and weights.sum() <= 0:
            raise ValueError("Jumlah bobot harus positif.")
        return weights

    # Gain dan split information untuk missing values: https://github.com/Waikato/weka-3.8/blob/master/weka/src/main/java/weka/classifiers/trees/j48/InfoGainSplitCrit.java
    # https://github.com/Waikato/weka-3.8/blob/master/weka/src/main/java/weka/classifiers/trees/j48/GainRatioSplitCrit.java
    @staticmethod
    def _split_scores(branch_counts, total_weight):
        branch_counts = np.asarray(branch_counts, dtype=float)
        branch_weights = branch_counts.sum(axis=-1)
        known_weight = float(branch_weights.sum())
        if known_weight <= 0 or total_weight <= 0:
            return 0.0, 0.0, 0.0
        known_entropy = float(DecisionTreeC45._entropy_from_counts(branch_counts.sum(axis=0)))
        remaining = np.dot(branch_weights, DecisionTreeC45._entropy_from_counts(branch_counts)) / known_weight
        gain = max(0.0, known_weight / total_weight * (known_entropy - remaining))
        split_info = float(DecisionTreeC45._entropy_from_counts(
            np.append(branch_weights, max(0.0, total_weight - known_weight))
        ))
        ratio = gain / split_info if split_info > 1e-12 else 0.0
        return gain, ratio, split_info

    @staticmethod
    def gain_ratio(labels, groups, sample_weight=None):
        labels = np.asarray(labels)
        groups = np.asarray(groups, dtype=object)
        if labels.ndim != 1 or groups.ndim != 1 or len(labels) != len(groups):
            raise ValueError("Label dan kelompok harus satu dimensi dengan panjang sama.")
        weights = DecisionTreeC45._get_weights(len(labels), sample_weight)
        _, encoded_labels = np.unique(labels, return_inverse=True)
        known = np.asarray([not DecisionTreeC45._is_missing(value) for value in groups])
        if not known.any():
            return 0.0
        categories = np.asarray([DecisionTreeC45._category_value(value) for value in groups[known]])
        _, encoded_groups = np.unique(categories, return_inverse=True)
        counts = np.zeros((int(encoded_groups.max()) + 1, int(encoded_labels.max()) + 1))
        np.add.at(counts, (encoded_groups, encoded_labels[known]), weights[known])
        return DecisionTreeC45._split_scores(counts, float(weights.sum()))[1]

    def _get_matrix(self, features, fitting=False):
        matrix = np.asarray(features, dtype=object)
        if matrix.ndim != 2 or matrix.shape[1] == 0:
            raise ValueError("Fitur harus berupa matriks dua dimensi dengan minimal satu kolom.")
        names = None
        if hasattr(features, "columns"):
            names = [str(name) for name in features.columns]
            if len(set(names)) != len(names):
                raise ValueError("Nama fitur tidak boleh berulang.")
        if fitting:
            self.feature_names_in_ = names or [f"fitur_{i}" for i in range(matrix.shape[1])]
            self.n_features_in_ = matrix.shape[1]
        else:
            if matrix.shape[1] != self.n_features_in_:
                raise ValueError("Jumlah fitur berbeda dari data training.")
            if names is not None:
                if set(names) != set(self.feature_names_in_):
                    raise ValueError("Nama fitur berbeda dari data training.")
                matrix = matrix[:, [names.index(name) for name in self.feature_names_in_]]
        return matrix.copy()

    def _get_feature_types(self, matrix, feature_types):
        if feature_types is None:
            result = []
            for column in matrix.T:
                known = [value for value in column if not self._is_missing(value)]
                try:
                    np.asarray(known, dtype=float)
                    result.append("numeric")
                except (TypeError, ValueError):
                    result.append("categorical")
            return result
        if isinstance(feature_types, dict):
            result = [feature_types[name] for name in self.feature_names_in_]
        else:
            result = list(feature_types)
        if len(result) != self.n_features_in_ or any(
            value not in ("numeric", "categorical") for value in result
        ):
            raise ValueError("Periksa jumlah dan tipe fitur.")
        return result

    def _convert_matrix(self, matrix):
        for index, feature_type in enumerate(self.feature_types_):
            for row in range(len(matrix)):
                value = matrix[row, index]
                if self._is_missing(value):
                    matrix[row, index] = np.nan if feature_type == "numeric" else None
                elif feature_type == "numeric":
                    value = float(value)
                    matrix[row, index] = value if np.isfinite(value) else np.nan
                else:
                    matrix[row, index] = self._category_value(value)
        return matrix

    def fit(self, features, labels, feature_types=None, sample_weight=None):
        labels = np.asarray(labels)
        if labels.dtype.kind == "O":
            labels = np.asarray(labels.tolist())
        if labels.ndim != 1:
            raise ValueError("Label harus satu dimensi.")
        if any(self._is_missing(value) for value in labels):
            raise ValueError("Label tidak boleh kosong atau tidak berhingga.")
        matrix = self._get_matrix(features, fitting=True)
        if len(labels) != len(matrix):
            raise ValueError("Jumlah label berbeda dari jumlah baris fitur.")
        weights = self._get_weights(len(labels), sample_weight)
        active = weights > 0
        matrix, labels, weights = matrix[active], labels[active], weights[active]
        self.feature_types_ = self._get_feature_types(matrix, feature_types)
        matrix = self._convert_matrix(matrix)
        self.classes_, encoded_labels = np.unique(labels, return_inverse=True)
        self.category_values_ = {
            index: set(value for value in matrix[:, index] if value is not None)
            for index, feature_type in enumerate(self.feature_types_) if feature_type == "categorical"
        }
        self.root_ = self._grow(matrix, encoded_labels, weights, list(range(self.n_features_in_)), 0)
        self.node_count_, self.leaf_count_, self.tree_depth_ = self._tree_size(self.root_)
        self.rules_ = []
        self.unpruned_rule_count_ = self.leaf_count_
        self.unpruned_condition_count_ = 0
        self.pruned_conditions_ = 0
        self.default_counts_ = np.asarray(self.root_.class_counts, dtype=float)
        if self.prune:
            self._prune_rules(matrix, encoded_labels, weights)
        self.rule_count_ = len(self.rules_)
        self.feature_importances_ = np.zeros(self.n_features_in_)
        queue = [self.root_]
        while queue:
            node = queue.pop()
            if not node.is_leaf:
                self.feature_importances_[node.feature_index] += node.weight_sum * node.gain
                queue.extend(node.children.values())
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self

    def _numeric_split(self, column, labels, weights, index):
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
        valid = (left_weights >= self.min_samples_leaf - 1e-12) & (right_weights >= self.min_samples_leaf - 1e-12)
        if not valid.any():
            return None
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
        best = int(np.argmax(ratios))
        lower, upper = sorted_values[positions[best]:positions[best] + 2]
        threshold = float(lower / 2.0 + upper / 2.0)
        if threshold <= lower or threshold > upper:
            threshold = float(upper)
        branches = {"left": known & (values < threshold), "right": known & (values >= threshold)}
        probabilities = {"left": float(left_weights[best] / known_weight),
                         "right": float(right_weights[best] / known_weight)}
        return Split(index, "numeric", float(gains[best]), float(ratios[best]), float(split_infos[best]),
                     float(threshold), branches, probabilities, ~known)

    def _categorical_split(self, column, labels, weights, index):
        known = np.asarray([value is not None for value in column])
        if not known.any():
            return None
        categories, groups = np.unique(column[known], return_inverse=True)
        if len(categories) < 2:
            return None
        counts = np.zeros((len(categories), len(self.classes_)))
        np.add.at(counts, (groups, labels[known]), weights[known])
        branch_weights = counts.sum(axis=1)
        if np.any(branch_weights < self.min_samples_leaf - 1e-12):
            return None
        gain, ratio, split_info = self._split_scores(counts, float(weights.sum()))
        branches = {str(category): known & (column == category) for category in categories}
        probabilities = {str(category): float(weight / branch_weights.sum())
                         for category, weight in zip(categories, branch_weights)}
        return Split(index, "categorical", gain, ratio, split_info, None, branches, probabilities, ~known)

    @staticmethod
    def _select_split(candidates, min_gain=0.0):
        if not candidates:
            return None
        average_gain = float(np.mean([candidate.gain for candidate in candidates]))
        eligible = [candidate for candidate in candidates if (
            candidate.gain >= average_gain - 1e-12 and candidate.gain > max(1e-12, min_gain)
        )]
        return max(eligible, key=lambda candidate: candidate.gain_ratio) if eligible else None

    def _grow(self, features, labels, weights, available_features, depth):
        counts = np.bincount(labels, weights=weights, minlength=len(self.classes_))
        total_weight = float(weights.sum())
        node = Node(counts.tolist(), len(labels), total_weight, float(self._entropy_from_counts(counts)))
        if (
            np.count_nonzero(counts > 1e-12) <= 1
            or not available_features
            or total_weight < self.min_samples_split - 1e-12
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return node
        candidates = []
        for index in available_features:
            candidate = self._numeric_split(features[:, index], labels, weights, index) if (
                self.feature_types_[index] == "numeric"
            ) else self._categorical_split(features[:, index], labels, weights, index)
            if candidate is not None:
                candidates.append(candidate)
        best = self._select_split(candidates, self.min_gain)
        if best is None:
            return node
        node.feature_index = best.feature_index
        node.feature_type = best.feature_type
        node.threshold = best.threshold
        node.gain = best.gain
        node.gain_ratio = best.gain_ratio
        node.split_info = best.split_info
        node.branch_probabilities = best.branch_probabilities
        remaining = available_features if best.feature_type == "numeric" else [
            index for index in available_features if index != best.feature_index
        ]
        for branch, known_rows in best.branches.items():
            selected = known_rows | best.missing
            child_weights = weights[selected].copy()
            child_weights[best.missing[selected]] *= best.branch_probabilities[branch]
            node.children[branch] = self._grow(features[selected], labels[selected], child_weights, remaining, depth + 1)
        return node

    # Acuan estimasi error: https://github.com/Waikato/weka-3.8/blob/master/weka/src/main/java/weka/classifiers/trees/j48/Stats.java
    # Estimasi error aturan: https://github.com/Waikato/weka-3.8/blob/master/weka/src/main/java/weka/classifiers/trees/j48/Stats.java
    def _error_upper_bound(self, total, errors):
        if total <= 1e-12:
            return 0.0
        errors = float(np.clip(errors, 0.0, total))
        zero_error_bound = -total * np.expm1(np.log(self.confidence_factor) / total)
        if errors == 0:
            return float(zero_error_bound)
        if total <= 1:
            return float(zero_error_bound + errors / total * (total - zero_error_bound))
        if errors < 1:
            return float(zero_error_bound + errors * (self._error_upper_bound(total, 1) - zero_error_bound))
        if errors + 0.5 >= total:
            return float(total)
        z = NormalDist().inv_cdf(1.0 - self.confidence_factor)
        proportion = (errors + 0.5) / total
        center = proportion + z * z / (2.0 * total)
        radius = z * np.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total))
        bound = total * (center + radius) / (1.0 + z * z / total)
        return float(np.clip(bound, errors, total))

    @staticmethod
    def _rule_matches(conditions, features):
        matched = np.ones(len(features), dtype=bool)
        for condition in conditions:
            column = features[:, condition.feature_index]
            if condition.feature_type == "numeric":
                values = np.asarray(column, dtype=float)
                comparison = values < condition.threshold if condition.branch == "left" else values >= condition.threshold
                matched &= np.isfinite(values) & comparison
            else:
                matched &= column == condition.branch
        return matched

    def _rule_statistics(self, conditions, class_index, features, labels, weights):
        matched = self._rule_matches(conditions, features)
        counts = np.bincount(labels[matched], weights=weights[matched], minlength=len(self.classes_))
        total = float(counts.sum())
        if total <= 1e-12:
            return counts, 0.0
        errors = total - counts[class_index]
        return counts, 1.0 - self._error_upper_bound(total, errors) / total

    def _prune_rule(self, conditions, class_index, features, labels, weights):
        conditions = list(conditions)
        counts, accuracy = self._rule_statistics(conditions, class_index, features, labels, weights)
        if counts.sum() <= 1e-12:
            return None
        while conditions:
            best = None
            for index in range(len(conditions)):
                simpler = conditions[:index] + conditions[index + 1:]
                new_counts, new_accuracy = self._rule_statistics(simpler, class_index, features, labels, weights)
                if new_counts.sum() <= 1e-12 or np.argmax(new_counts) != class_index:
                    continue
                if new_accuracy > accuracy + 1e-12 and (best is None or new_accuracy > best[2] + 1e-12):
                    best = simpler, new_counts, new_accuracy
            if best is None:
                break
            conditions, counts, accuracy = best
        if np.argmax(counts) != class_index:
            return None
        return Rule(conditions, class_index, counts.tolist(), float(accuracy))

    def _prune_rules(self, features, labels, weights):
        paths = []

        def visit(node, conditions):
            if node.is_leaf:
                paths.append((conditions, int(np.argmax(node.class_counts))))
                return
            for branch, child in node.children.items():
                condition = Condition(node.feature_index, node.feature_type, node.threshold, branch)
                visit(child, conditions + [condition])

        visit(self.root_, [])
        self.unpruned_condition_count_ = sum(len(conditions) for conditions, _ in paths)
        unique_rules = {}
        for conditions, class_index in paths:
            rule = self._prune_rule(conditions, class_index, features, labels, weights)
            if rule is not None:
                unique_rules[(tuple(rule.conditions), rule.class_index)] = rule
        self.rules_ = sorted(unique_rules.values(), key=lambda rule: (
            -rule.estimated_accuracy, -sum(rule.class_counts), len(rule.conditions), rule.class_index
        ))
        self.pruned_conditions_ = self.unpruned_condition_count_ - sum(len(rule.conditions) for rule in self.rules_)
        covered = np.zeros(len(features), dtype=bool)
        for rule in self.rules_:
            covered |= self._rule_matches(rule.conditions, features)
        if np.any(~covered):
            self.default_counts_ = np.bincount(labels[~covered], weights=weights[~covered], minlength=len(self.classes_))

    @staticmethod
    def _tree_size(node):
        if node.is_leaf:
            return 1, 1, 0
        sizes = [DecisionTreeC45._tree_size(child) for child in node.children.values()]
        return 1 + sum(size[0] for size in sizes), sum(size[1] for size in sizes), 1 + max(size[2] for size in sizes)

    def _check_fitted(self):
        if self.root_ is None:
            raise ValueError("Model belum dilatih.")

    def _predict_row(self, node, row):
        if node.is_leaf:
            counts = np.asarray(node.class_counts, dtype=float)
            return counts / counts.sum()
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
        self._check_fitted()
        matrix = self._convert_matrix(self._get_matrix(features))
        probabilities = np.empty((len(matrix), len(self.classes_)))
        remaining = np.ones(len(matrix), dtype=bool)
        for rule in self.rules_:
            matched = remaining & self._rule_matches(rule.conditions, matrix)
            counts = np.asarray(rule.class_counts, dtype=float)
            probabilities[matched] = counts / counts.sum()
            remaining[matched] = False
        for index in np.flatnonzero(remaining):
            row = matrix[index]
            unknown = any(self._is_missing(value) or (
                column in self.category_values_ and value not in self.category_values_[column]
            ) for column, value in enumerate(row))
            probability = self._predict_row(self.root_, row) if not self.prune or unknown else self.default_counts_
            probabilities[index] = probability / probability.sum()
        return probabilities

    def predict(self, features):
        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]

    @staticmethod
    def _node_to_dict(node):
        return {
            "class_counts": node.class_counts,
            "sample_count": node.sample_count,
            "weight_sum": node.weight_sum,
            "entropy": node.entropy,
            "feature_index": node.feature_index,
            "feature_type": node.feature_type,
            "threshold": node.threshold,
            "gain": node.gain,
            "gain_ratio": node.gain_ratio,
            "split_info": node.split_info,
            "branch_probabilities": node.branch_probabilities,
            "children": {branch: DecisionTreeC45._node_to_dict(child) for branch, child in node.children.items()},
        }

    @staticmethod
    def _node_from_dict(data):
        values = dict(data)
        values["children"] = {branch: DecisionTreeC45._node_from_dict(child) for branch, child in values["children"].items()}
        return Node(**values)

    def save(self, path):
        self._check_fitted()
        data = {
            "format": "decision-tree-c45-v3",
            "parameters": {name: getattr(self, name) for name in (
                "max_depth", "min_samples_split", "min_samples_leaf", "min_gain", "prune", "confidence_factor"
            )},
            "classes": self.classes_.tolist(),
            "class_dtype": str(self.classes_.dtype),
            "feature_names": self.feature_names_in_,
            "feature_types": self.feature_types_,
            "feature_importances": self.feature_importances_.tolist(),
            "category_values": {str(index): sorted(values) for index, values in self.category_values_.items()},
            "default_counts": self.default_counts_.tolist(),
            "unpruned_condition_count": self.unpruned_condition_count_,
            "pruned_conditions": self.pruned_conditions_,
            "rules": [{
                "conditions": [vars(condition) for condition in rule.conditions],
                "class_index": rule.class_index,
                "class_counts": rule.class_counts,
                "estimated_accuracy": rule.estimated_accuracy,
            } for rule in self.rules_],
            "root": self._node_to_dict(self.root_),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != "decision-tree-c45-v3":
            raise ValueError("Format model berbeda. Model versi lama perlu dilatih ulang.")
        model = cls(**data["parameters"])
        model.classes_ = np.asarray(data["classes"], dtype=data["class_dtype"])
        model.feature_names_in_ = data["feature_names"]
        model.feature_types_ = data["feature_types"]
        model.n_features_in_ = len(model.feature_names_in_)
        model.feature_importances_ = np.asarray(data["feature_importances"], dtype=float)
        model.root_ = cls._node_from_dict(data["root"])
        model.node_count_, model.leaf_count_, model.tree_depth_ = cls._tree_size(model.root_)
        model.category_values_ = {int(index): set(values) for index, values in data["category_values"].items()}
        model.default_counts_ = np.asarray(data["default_counts"], dtype=float)
        model.rules_ = [Rule(
            [Condition(**condition) for condition in rule["conditions"]], rule["class_index"],
            rule["class_counts"], rule["estimated_accuracy"]
        ) for rule in data["rules"]]
        model.rule_count_ = len(model.rules_)
        model.unpruned_rule_count_ = model.leaf_count_
        model.unpruned_condition_count_ = data["unpruned_condition_count"]
        model.pruned_conditions_ = data["pruned_conditions"]
        return model

    def to_dot(self, top_n=None):
        self._check_fitted()
        queue = deque([(self.root_, 0)])
        lines = ["digraph DecisionTree {", "node [shape=box];"]
        expanded, next_id = 0, 1
        while queue:
            node, node_id = queue.popleft()
            majority = self.classes_[np.argmax(node.class_counts)]
            label = f"bobot={node.weight_sum:.4g}, entropy={node.entropy:.3f}\nkelas={majority}"
            can_expand = not node.is_leaf and (top_n is None or expanded < top_n)
            if not node.is_leaf:
                name = self.feature_names_in_[node.feature_index]
                question = f"{name} < {node.threshold:.6g}" if node.feature_type == "numeric" else name
                label = question + f"\ngain ratio={node.gain_ratio:.3f}\n" + label
                if not can_expand:
                    label += "\n..."
            lines.append(f"n{node_id} [label={json.dumps(label, ensure_ascii=False)}];")
            if can_expand:
                expanded += 1
                for branch, child in node.children.items():
                    edge = {"left": "<", "right": ">="}.get(branch, branch) if node.feature_type == "numeric" else branch
                    edge += f" (p={node.branch_probabilities[branch]:.3f})"
                    lines.append(f"n{node_id} -> n{next_id} [label={json.dumps(edge, ensure_ascii=False)}];")
                    queue.append((child, next_id))
                    next_id += 1
        return "\n".join(lines + ["}"])

    def rules_to_text(self):
        self._check_fitted()
        lines = []
        for number, rule in enumerate(self.rules_, 1):
            conditions = []
            for condition in rule.conditions:
                name = self.feature_names_in_[condition.feature_index]
                if condition.feature_type == "numeric":
                    operator = "<" if condition.branch == "left" else ">="
                    conditions.append(f"{name} {operator} {condition.threshold:.12g}")
                else:
                    conditions.append(f"{name} = {condition.branch!r}")
            premise = " AND ".join(conditions) or "TRUE"
            label = self.classes_[rule.class_index]
            lines.append(f"{number}. IF {premise} THEN kelas={label} (estimasi akurasi={rule.estimated_accuracy:.4f})")
        default = self.classes_[np.argmax(self.default_counts_)]
        lines.append(f"DEFAULT kelas={default}")
        return "\n".join(lines)
