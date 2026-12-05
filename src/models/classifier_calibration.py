"""RoFLCCA-inspired classwise calibration using the existing integer SGD loss.

Sections III-B and equations 4-8 motivate prototype aggregation and balanced
synthetic features. Squared one-hot loss is retained in both experiment arms.
The additional updates train fc3 only, with a separate proof profile.
"""

import numpy as np

from src.models.vgg11_fixedpoint import (
    CifarCompactVGG11, INPUT_COUNT, LEARNING_RATE_DENOMINATOR,
    PARAMETER_COUNT, SCALE, SPECS, VGGStepTrace,
    bounded, forward, rescale, vector,
)


CALIBRATION_PROFILE = "cifar10-vgg11-calibration-q65536-v1"
COMPACT_CALIBRATION_PROFILE = "cifar10-vgg11-calibration-compact-q65536-v1"
FEATURE_COUNT = 16
HEAD_START = SPECS[-1][3]
HEAD_BIAS = SPECS[-1][4]


def encoder_features(params, images):
    """Return fc3 inputs, after the fc2 leaky activation."""
    return np.asarray([forward(params, image)[1][-1][1].reshape(-1) for image in images], dtype=np.int64)


def class_prototypes(features, labels):
    features = np.asarray(features, dtype=np.float64) / SCALE
    labels = np.asarray(labels)
    if features.shape != (len(labels), FEATURE_COUNT) or not len(labels):
        raise ValueError("matching nonempty encoder features and labels required")
    return {int(label): features[labels == label].mean(axis=0).tolist() for label in np.unique(labels)}


def aggregate_prototypes(client_prototypes):
    """Paper equations 5-6 average clients containing each class equally."""
    result = {}
    for label in range(10):
        available = [item[label] for item in client_prototypes.values() if label in item]
        if available:
            values = np.asarray(available, dtype=np.float64)
            result[label] = dict(mean=values.mean(axis=0).tolist(), variance=values.var(axis=0).tolist(), clients=len(values))
    return result


def synthetic_features(statistics, per_class, seed):
    """Balanced Gaussian draws, using sqrt(variance) as the standard deviation."""
    if type(per_class) is not int or per_class < 1 or not statistics:
        raise ValueError("positive sample budget and nonempty class statistics required")
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for label, item in sorted(statistics.items()):
        values = rng.normal(item["mean"], np.sqrt(item["variance"]), size=(per_class, FEATURE_COUNT))
        fixed = np.clip(np.rint(values * SCALE), -(1 << 22), (1 << 22) - 1).astype(np.int64)
        padded = np.zeros((per_class, INPUT_COUNT), dtype=np.int64)
        padded[:, :FEATURE_COUNT] = fixed
        images.extend(padded)
        labels.extend([int(label)] * per_class)
    return np.asarray(images, dtype=np.int64), np.asarray(labels, dtype=np.int64)


class CalibrationStepTrace(VGGStepTrace):
    @property
    def loss(self):
        params = np.asarray(self.before_params, dtype=np.int64)
        features = np.asarray(self.input[:FEATURE_COUNT], dtype=np.int64)
        output = rescale(params[HEAD_START:HEAD_BIAS].reshape(10, FEATURE_COUNT) @ features) + params[HEAD_BIAS:]
        output[self.label] -= SCALE
        return float(np.dot(output, output)) / (2 * SCALE * SCALE)


class CalibratedClassifier(CifarCompactVGG11):
    profile = CALIBRATION_PROFILE
    trace_type = CalibrationStepTrace

    def train_step(self, inputs, label, *, sample_id=0, step_index=0):
        x = vector(np.asarray(inputs).reshape(-1), INPUT_COUNT, "synthetic feature input")
        if any(x[FEATURE_COUNT:]) or type(label) not in (int, np.int64, np.int32) or not 0 <= label < 10:
            raise ValueError("calibration expects padded 16-dimensional features and a class label")
        if type(sample_id) is not int or type(step_index) is not int or min(sample_id, step_index) < 0:
            raise ValueError("nonnegative integer sample and step indices required")
        p = np.asarray(self._params, dtype=np.int64)
        features = np.asarray(x[:FEATURE_COUNT])
        output = bounded(rescale(p[HEAD_START:HEAD_BIAS].reshape(10, FEATURE_COUNT) @ features) + p[HEAD_BIAS:])
        error = output.copy()
        error[int(label)] -= SCALE
        g = np.zeros(PARAMETER_COUNT, dtype=np.int64)
        g[HEAD_START:HEAD_BIAS] = rescale(error[:, None] * features[None, :]).reshape(-1)
        g[HEAD_BIAS:] = bounded(error)
        g = np.clip(g, -SCALE, SCALE)
        delta = np.sign(g) * ((np.abs(g) + LEARNING_RATE_DENOMINATOR // 2) // LEARNING_RATE_DENOMINATOR)
        after = vector(p - delta, PARAMETER_COUNT, "calibrated parameters")
        trace = CalibrationStepTrace(step_index, sample_id, self._params, x, int(label), after)
        self.last_gradients = g
        self._params = after
        return trace
