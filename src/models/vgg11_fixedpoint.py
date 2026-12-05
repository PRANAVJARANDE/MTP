"""Reduced-width VGG11 training relation, separately versioned for ZK auditing.

Eight padded convolutions, five max pools and three dense layers on RGB32.
Leaky activations, integer squared loss and clipped SGD are explicit adaptations.
Rescaling has a straight-through derivative; all divisions floor except the
final SGD update, which rounds ties away from zero. No floating training path.
"""
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from numbers import Integral
import numpy as np

PROFILE = "cifar10-vgg11-compact-q65536-v1"
SCALE = 65536
LEARNING_RATE_DENOMINATOR = 128
VALUE_BOUND = 1 << 24
INPUT_COUNT = 3072
CHANNELS = (1, 2, 2, 2, 4, 4, 4, 4)
POOL_AFTER = (0, 1, 3, 5, 7)
SPECS = []
offset, previous = 0, 3
for i, width in enumerate(CHANNELS):
    count = width * previous * 9
    SPECS.append((f"conv{i+1}", previous, width, offset, offset+count, True, i in POOL_AFTER))
    offset += count + width
    previous = width
for i, width in enumerate((16, 16, 10)):
    count = width * previous
    SPECS.append((f"fc{i+1}", previous, width, offset, offset+count, False, False))
    offset += count + width
    previous = width
PARAMETER_COUNT = offset
LAYER_INDICES = {s[0]: tuple(range(s[3], s[4]+s[2])) for s in SPECS}


def bounded(x, name="value", bound=VALUE_BOUND):
    x = np.asarray(x, dtype=np.int64)
    if np.any(x < -bound) or np.any(x >= bound):
        raise ValueError(f"{name} exceeds signed range [-{bound},{bound})")
    return x


def vector(x, count, name):
    result = tuple(x)
    if len(result) != count or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) for v in result):
        raise ValueError(f"{name} requires exactly {count} integers")
    return tuple(int(v) for v in bounded(result, name))


def rescale(x, divisor=SCALE):
    return bounded(bounded(x, "numerator", 1 << 60) // divisor, "quotient")


def patches(x):
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    return windows.transpose(1, 2, 0, 3, 4).reshape(-1, x.shape[0]*9)


def forward(params, inputs):
    p = np.asarray(params, dtype=np.int64)
    a = np.asarray(inputs, dtype=np.int64).reshape(3, 32, 32)
    caches = []
    for layer, (name, nin, nout, start, bias, conv, pool) in enumerate(SPECS):
        shape = a.shape
        x = patches(a) if conv else a.reshape(1, -1)
        w = p[start:bias].reshape(nout, -1)
        pre = bounded(rescale(w @ x.T) + p[bias:bias+nout, None], name)
        if conv:
            pre = pre.reshape(nout, shape[1], shape[2])
        else:
            pre = pre.reshape(nout)
        act = pre if layer == 10 else np.where(pre > 0, pre, pre // 8)
        winner = None
        if pool:
            c, h, _ = act.shape
            cells = act.reshape(c, h//2, 2, h//2, 2).transpose(0, 1, 3, 2, 4).reshape(c, h//2, h//2, 4)
            winner = np.argmax(cells, axis=-1)
            act = np.take_along_axis(cells, winner[..., None], axis=-1)[..., 0]
        caches.append((shape, x, pre, winner))
        a = act
    return a, caches


def gradients(params, inputs, label):
    p = np.asarray(params, dtype=np.int64)
    output, caches = forward(p, inputs)
    upstream = output.copy()
    upstream[label] -= SCALE
    grads = np.zeros(PARAMETER_COUNT, dtype=np.int64)
    for layer in reversed(range(11)):
        name, nin, nout, start, bias, conv, pool = SPECS[layer]
        shape, x, pre, winner = caches[layer]
        if pool:
            c, h, _ = pre.shape
            routed = np.zeros((c, h//2, h//2, 4), dtype=np.int64)
            np.put_along_axis(routed, winner[..., None], upstream[..., None], axis=-1)
            upstream = routed.reshape(c, h//2, h//2, 2, 2).transpose(0, 1, 3, 2, 4).reshape(pre.shape)
        dz = upstream if layer == 10 else np.where(pre > 0, upstream, np.where(pre < 0, upstream // 8, 0))
        bounded(dz, "activation gradient")
        flat = dz.reshape(nout, -1)
        grads[start:bias] = rescale(flat @ x).reshape(-1)
        grads[bias:bias+nout] = bounded(flat.sum(axis=1), "bias gradient")
        if layer:
            w = p[start:bias].reshape(nout, -1)
            dx = w.T @ flat
            if conv:
                _, h, _ = shape
                dx = dx.reshape(nin, 3, 3, h, h)
                accum = np.zeros((nin, h+2, h+2), dtype=np.int64)
                for r in range(3):
                    for c in range(3):
                        accum[:, r:r+h, c:c+h] += dx[:, r, c]
                upstream = rescale(accum[:, 1:-1, 1:-1])
            else:
                upstream = rescale(dx).reshape(shape)
    return np.clip(grads, -SCALE, SCALE), output


@dataclass(frozen=True)
class VGGStepTrace:
    """Private witness for one training step."""

    step_index: int
    sample_id: int
    before_params: tuple[int, ...]
    input: tuple[int, ...]
    label: int
    after_params: tuple[int, ...]

    @property
    def loss(self) -> float:
        outputs = forward(self.before_params, self.input)[0].copy()
        outputs[self.label] -= SCALE
        return float(np.dot(outputs, outputs)) / (2*SCALE*SCALE)

    def to_dict(self) -> dict:
        """Encode a witness for the local prover."""
        return {
            name: list(value) if isinstance(value, tuple) else value
            for name, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, value: Mapping) -> "VGGStepTrace":
        def integer(item: object, name: str) -> int:
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, Integral):
                raise ValueError(f"{name} must contain integers")
            return int(item)

        scalars = {"step_index", "sample_id", "label"}
        decoded = {
            field.name: integer(value[field.name], field.name) if field.name in scalars else tuple(
                integer(item, field.name) for item in value[field.name]
            )
            for field in fields(cls)
        }
        return cls(**decoded)


class CifarCompactVGG11:
    profile = PROFILE
    scale = SCALE
    image_size = 32
    trace_type = VGGStepTrace

    def __init__(self, seed=7, params=None, *, convolution_gain=1.5, head_gain=1.0):
        if params is None:
            rng = np.random.default_rng(seed)
            params = np.zeros(PARAMETER_COUNT, dtype=np.int64)
            for layer, (_, nin, nout, start, bias, conv, _) in enumerate(SPECS):
                fan = nin * (9 if conv else 1)
                std = SCALE * (np.sqrt(2/fan) if layer < 10 else 0.1/np.sqrt(fan))
                params[start:bias] = np.rint(rng.normal(0, std, bias-start)).astype(np.int64)
                if conv:
                    params[start:bias] = np.rint(params[start:bias]*convolution_gain).astype(np.int64)
                elif layer == 10:
                    params[start:bias] = np.rint(params[start:bias]*(head_gain/.1)).astype(np.int64)
                if layer < 10:
                    params[bias:bias+nout] = SCALE//64
        self.set_flat_params(params)
        self.last_gradients = np.zeros(PARAMETER_COUNT, dtype=np.int64)

    @classmethod
    def preprocess(cls, images):
        x = np.asarray(images)
        if x.ndim != 4 or x.shape[1:] != (3, 32, 32) or x.dtype != np.uint8:
            raise ValueError("preprocessing expects uint8 NCHW RGB32 CIFAR images")
        return ((x.astype(np.int64)*2-255)*SCALE//255).reshape(len(x), -1)

    def get_flat_params(self):
        return list(self._params)

    def set_flat_params(self, params):
        self._params = vector(params, PARAMETER_COUNT, "params")

    def train_step(self, inputs, label, *, sample_id=0, step_index=0):
        x = vector(np.asarray(inputs).reshape(-1), INPUT_COUNT, "input")
        if type(label) not in (int, np.int64, np.int32) or not 0 <= label < 10:
            raise ValueError("label must be an integer in [0,10)")
        if type(sample_id) is not int or type(step_index) is not int or min(sample_id, step_index) < 0:
            raise ValueError("nonnegative integer sample and step indices required")
        g, _ = gradients(self._params, x, int(label))
        self.last_gradients = g
        delta = np.sign(g)*((np.abs(g)+LEARNING_RATE_DENOMINATOR//2)//LEARNING_RATE_DENOMINATOR)
        after = vector(np.asarray(self._params)-delta, PARAMETER_COUNT, "updated params")
        trace = VGGStepTrace(step_index, sample_id, self._params, x, int(label), after)
        self._params = after
        return trace

    def predict(self, images):
        return np.asarray([np.argmax(forward(self._params, x)[0]) for x in images])

    def evaluate(self, images, labels):
        if not len(images) or len(images) != len(labels):
            raise ValueError("nonempty matching evaluation data required")
        loss, correct = 0., 0
        for x, label in zip(images, labels):
            y = forward(self._params, x)[0]
            correct += int(np.argmax(y)) == int(label)
            error = y.copy()
            error[int(label)] -= SCALE
            loss += float(np.dot(error, error))/(2*SCALE*SCALE)
        return loss/len(labels), correct/len(labels)

    def activation_diagnostics(self, images):
        features=np.asarray([forward(self._params,x)[1][9][2] for x in images])
        features=np.where(features>0,features,features//8)
        return dict(image_count=len(images),all_zero_feature_images=int(np.sum(np.all(features==0,axis=1))),
                    feature_nonzero_fraction=float(np.mean(features!=0)))
