import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух соседних (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    thresholds, ginis = _split_scores(feature_vector, target_vector)
    if thresholds.size == 0:
        return thresholds, ginis, None, None
    best = _best_index(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


def _best_index(scores):
    # Считаем совпадающими оценки, различающиеся лишь округлением.
    return np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-15))[0]


def _split_scores(feature_vector, target_vector, min_leaf=1):
    values = np.asarray(feature_vector, dtype=float)
    target = np.asarray(target_vector)
    order = np.argsort(values, kind="stable")
    values = values[order]

    left_sizes = np.flatnonzero(values[:-1] < values[1:]) + 1
    right_sizes = values.size - left_sizes
    valid = (left_sizes >= min_leaf) & (right_sizes >= min_leaf)
    left_sizes, right_sizes = left_sizes[valid], right_sizes[valid]
    if left_sizes.size == 0:
        return np.array([]), np.array([])

    left_values, right_values = values[left_sizes - 1], values[left_sizes]
    thresholds = left_values / 2 + right_values / 2
    thresholds = np.where(thresholds > left_values, thresholds, right_values)

    positives = np.cumsum(target[order] == 1)
    left_pos = positives[left_sizes - 1]
    right_pos = positives[-1] - left_pos
    # H = 2 p (1 - p) для бинарной классификации.
    left_impurity = left_pos * ((left_sizes - left_pos) / left_sizes)
    right_impurity = right_pos * ((right_sizes - right_pos) / right_sizes)
    ginis = -2 * (left_impurity + right_impurity) / values.size
    return thresholds, ginis


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if any(kind not in ("real", "categorical") for kind in feature_types):
            raise ValueError("There is unknown feature type")
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self._tree = {}

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        majority = np.argmax(np.bincount(sub_y))
        node.update(type="terminal", **{"class": self.classes_[majority]})
        if (np.all(sub_y == sub_y[0])
                or (self.max_depth is not None and depth >= self.max_depth)
                or len(sub_y) < self._min_split
                or len(sub_y) < 2 * self._min_leaf):
            return

        best_gini = -np.inf
        best_split = None
        for feature, kind in enumerate(self.feature_types):
            values = sub_X[:, feature]
            categories = None
            if kind == "categorical":
                counts = Counter(values)
                positives = Counter(values[sub_y == 1])
                categories = sorted(counts, key=lambda key: positives[key] / counts[key])
                ranks = {key: rank for rank, key in enumerate(categories)}
                values = np.fromiter((ranks[key] for key in values), dtype=int, count=len(values))
            else:
                values = values.astype(float, copy=False)

            thresholds, scores = _split_scores(values, sub_y, self._min_leaf)
            if not scores.size:
                continue
            best = _best_index(scores)
            if scores[best] > best_gini + 1e-15:
                best_gini = scores[best]
                threshold = thresholds[best]
                best_split = values < threshold
                best_feature = feature
                best_rule = (
                    {"threshold": threshold} if categories is None else
                    {"categories_split": set(categories[:int(np.ceil(threshold))]),
                     "known_categories": set(categories)}
                )

        if best_split is None:
            return

        node.update(type="nonterminal", feature_split=best_feature,
                    left_child={}, right_child={}, **best_rule)
        self._fit_node(sub_X[best_split], sub_y[best_split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~best_split], sub_y[~best_split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] == "nonterminal":
            value = x[node["feature_split"]]
            if "threshold" in node:
                goes_left = float(value) < node["threshold"]
            else:
                if value not in node["known_categories"]:
                    return node["class"]
                goes_left = value in node["categories_split"]
            node = node["left_child"] if goes_left else node["right_child"]
        return node["class"]

    @staticmethod
    def _sample_limit(value, default, minimum, n_samples):
        if value is None:
            return default
        if isinstance(value, (int, np.integer)) and value >= minimum:
            return value
        if isinstance(value, (float, np.floating)) and 0 < value <= 1:
            return max(minimum, int(np.ceil(value * n_samples)))
        raise ValueError("Invalid sample limit")

    def fit(self, X, y):
        X = np.asarray(X, dtype=object)
        y = np.asarray(y)
        if (X.ndim != 2 or y.ndim != 1 or len(X) != len(y)
                or not len(y) or X.shape[1] != len(self.feature_types)):
            raise ValueError("X, y and feature_types have incompatible shapes")
        if self.max_depth is not None and (
                not isinstance(self.max_depth, (int, np.integer)) or self.max_depth < 1):
            raise ValueError("max_depth must be a positive integer or None")
        classes, encoded = np.unique(y, return_inverse=True)
        if len(classes) > 2:
            raise ValueError("Only binary classification is supported")
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self._min_split = self._sample_limit(self.min_samples_split, 2, 2, len(y))
        self._min_leaf = self._sample_limit(self.min_samples_leaf, 1, 1, len(y))
        self._tree = {}
        self._fit_node(X, encoded, self._tree)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=object)
        if not self._tree:
            raise ValueError("The tree must be fitted before prediction")
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X has an incompatible shape")
        return np.array([self._predict_node(x, self._tree) for x in X], dtype=self.classes_.dtype)
