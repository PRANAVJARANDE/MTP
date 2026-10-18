"""Arithmetic fixtures shared conceptually with the native circuit relation."""

import json
import unittest
from dataclasses import replace

import numpy as np

from src.models.fixedpoint_cnn import (
    SCALE,
    VALUE_BOUND,
    FixedPointCNN,
    StepTrace,
    compute_step,
    quantize_images,
    validate_trace,
    _sgd_delta,
)


class FixedPointCNNTests(unittest.TestCase):
    def test_known_convolution_backward_and_symmetric_nearest_update(self):
        params = [0] * 20
        params[4] = SCALE
        params[10] = SCALE
        params[15] = SCALE
        trace = compute_step(params, [i * 16 for i in range(16)], 0, sample_id=3, step_index=5)
        self.assertEqual(trace.conv_pre, (80, 96, 144, 160))
        self.assertEqual(trace.outputs, (80, 96))
        self.assertEqual(trace.errors, (-176, 96))
        self.assertEqual(trace.grad_activations, (-176, 96, 0, 0))
        self.assertEqual(trace.gradients, (
            6, 1, -4, -14, -19, -24, -34, -39, -44, -80,
            -55, -66, -99, -110, 30, 36, 54, 60, -176, 96,
        ))
        self.assertEqual(trace.after_params, (
            0, 0, 0, 1, 257, 2, 2, 2, 3, 5,
            259, 4, 6, 7, -2, 254, -3, -4, 11, -6,
        ))
        self.assertTrue(validate_trace(trace))

    def test_sgd_rounding_is_symmetric_at_ties_and_range_boundaries(self):
        cases = {0: 0, 1: 0, 7: 0, 8: 1, 9: 1, 15: 1, 16: 1,
                 23: 1, 24: 2, 25: 2, VALUE_BOUND - 1: 65536}
        for gradient, expected in cases.items():
            with self.subTest(gradient=gradient):
                self.assertEqual(_sgd_delta(gradient), expected)
                self.assertEqual(_sgd_delta(-gradient), -expected)
        self.assertEqual(_sgd_delta(-VALUE_BOUND), -65536)
        for gradient in (VALUE_BOUND, -VALUE_BOUND - 1):
            with self.assertRaises(ValueError):
                _sgd_delta(gradient)

    def test_relu_zero_and_negative_pre_activation_block_conv_gradient(self):
        params = [0] * 20
        params[9] = -1
        params[10:18] = [32] * 8
        trace = compute_step(params, [SCALE] * 16, 0)
        self.assertEqual(trace.conv_pre, (-1,) * 4)
        self.assertEqual(trace.grad_conv, (0,) * 4)
        self.assertEqual(trace.gradients[:18], (0,) * 18)
        params[9] = 0
        self.assertEqual(compute_step(params, [SCALE] * 16, 0).grad_conv, (0,) * 4)

    def test_private_trace_roundtrip_and_tampering(self):
        trace = FixedPointCNN(seed=2).train_step([64] * 16, 1)
        restored = StepTrace.from_dict(json.loads(json.dumps(trace.to_dict())))
        self.assertEqual(restored, trace)
        changed = (trace.after_params[0] + 1,) + trace.after_params[1:]
        self.assertFalse(validate_trace(replace(trace, after_params=changed)))
        self.assertFalse(validate_trace(replace(trace, gradients=(1.0,) + trace.gradients[1:])))
        self.assertFalse(validate_trace({"input": []}))

    def test_step_chain_and_repeated_sample_ids(self):
        x = np.asarray([[32] * 16, [-48] * 16], dtype=np.int64)
        first = FixedPointCNN(seed=4)
        second = FixedPointCNN(seed=4)
        traces = first.train(x, np.asarray([0, 1]), epochs=2, rng=np.random.default_rng(8))
        replay = second.train(x, np.asarray([0, 1]), epochs=2, rng=np.random.default_rng(8))
        self.assertEqual(traces, replay)
        self.assertEqual([trace.step_index for trace in traces], list(range(4)))
        for before, after in zip(traces, traces[1:]):
            self.assertEqual(before.after_params, after.before_params)
        self.assertEqual(list(traces[-1].after_params), first.get_flat_params())
        self.assertTrue(all(validate_trace(trace) for trace in traces))
        self.assertEqual(sorted(trace.sample_id for trace in traces), [0, 0, 1, 1])

    def test_parameter_mapping_preserves_class_major_wire_order(self):
        model = FixedPointCNN(params=list(range(20)))
        self.assertEqual(model.get_params()["fc_w"].tolist(), [[10, 14], [11, 15], [12, 16], [13, 17]])
        restored = FixedPointCNN()
        restored.set_params(model.get_params())
        self.assertEqual(restored.get_flat_params(), list(range(20)))

    def test_quantization_is_explicit_and_rejects_nonfinite_images(self):
        images = np.asarray([-2.0, -0.5, 0.0, 0.5 / SCALE, 1.5 / SCALE, 0.5, 2.0])
        self.assertEqual(quantize_images(images).tolist(), [-256, -128, 0, 0, 2, 128, 256])
        with self.assertRaises(ValueError):
            quantize_images(np.asarray([float("nan")]))

    def test_rejects_field_wraparound_and_invalid_values_before_mutation(self):
        model = FixedPointCNN()
        before = model.get_flat_params()
        for inputs, label in (([0] * 15, 0), ([0.0] * 16, 0), ([0] * 16, 2), ([VALUE_BOUND] * 16, 0)):
            with self.assertRaises(ValueError):
                model.train_step(inputs, label)
            self.assertEqual(model.get_flat_params(), before)
        with self.assertRaises(ValueError):
            compute_step([VALUE_BOUND - 1] * 20, [VALUE_BOUND - 1] * 16, 0)


if __name__ == "__main__":
    unittest.main()
