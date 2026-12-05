"""CIFAR format/selection tests use tiny archive fixtures, never the internet."""

from dataclasses import replace
import hashlib
import io
from pathlib import Path
import pickle
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.data.cifar import (
    _SPECS, dirichlet_partition, load_cifar, make_tensor_dataset,
    stratified_indices, training_channel_statistics,
)


class CifarSelectionTests(unittest.TestCase):
    def test_subset_is_exact_balanced_unique_and_reproducible(self):
        labels = np.repeat(np.arange(10), 20)
        chosen = stratified_indices(labels, 57, seed=3)
        np.testing.assert_array_equal(chosen, stratified_indices(labels, 57, seed=3))
        self.assertEqual(len(chosen), 57)
        self.assertEqual(len(np.unique(chosen)), 57)
        counts = np.bincount(labels[chosen], minlength=10)
        self.assertLessEqual(int(counts.max() - counts.min()), 1)
        self.assertFalse(np.array_equal(chosen, stratified_indices(labels, 57, seed=4)))

    def test_selection_retains_all_classes_and_rejects_too_few_samples(self):
        labels = np.repeat(np.arange(5), [1, 2, 3, 4, 5])
        indices = stratified_indices(labels, 5)
        np.testing.assert_array_equal(np.unique(labels[indices]), np.arange(5))
        np.testing.assert_array_equal(stratified_indices(labels, None), np.arange(len(labels)))
        for value in (0, 4, 16, 5.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                stratified_indices(labels, value)

    def test_dirichlet_partition_has_no_dropped_or_duplicated_images(self):
        labels = np.repeat(np.arange(10), 50)
        clients = dirichlet_partition(labels, 20, alpha=0.1, seed=17)
        again = dirichlet_partition(labels, 20, alpha=0.1, seed=17)
        self.assertEqual(len(clients), 20)
        self.assertTrue(all(len(client) for client in clients))
        np.testing.assert_array_equal(np.sort(np.concatenate(clients)), np.arange(len(labels)))
        for one, two in zip(clients, again):
            np.testing.assert_array_equal(one, two)

    def test_empty_client_repair_moves_examples_instead_of_duplicating(self):
        labels = np.zeros(20, dtype=np.int64)
        clients = dirichlet_partition(labels, 20, alpha=0.01, seed=1)
        self.assertEqual([len(indices) for indices in clients], [1] * 20)
        np.testing.assert_array_equal(np.sort(np.concatenate(clients)), np.arange(20))
        for clients_count, alpha in ((0, .1), (21, .1), (2, 0), (2, float("nan"))):
            with self.subTest(clients=clients_count, alpha=alpha), self.assertRaises(ValueError):
                dirichlet_partition(labels, clients_count, alpha)

    def test_training_statistics_and_lazy_normalization(self):
        images = np.zeros((2, 3, 32, 32), dtype=np.uint8)
        images[1] = 255
        mean, std = training_channel_statistics(images)
        np.testing.assert_allclose(mean, (.5, .5, .5))
        np.testing.assert_allclose(std, (.5, .5, .5))
        dataset = make_tensor_dataset(images, np.array([0, 1]), mean, std)
        tensor, label = dataset[0]
        self.assertEqual(tuple(tensor.shape), (3, 32, 32))
        self.assertEqual(label, 0)
        self.assertEqual(float(tensor.max()), -1.0)
        self.assertEqual(float(dataset[1][0].min()), 1.0)
        self.assertEqual(int(images[0].max()), 0)


class CifarArchiveTests(unittest.TestCase):
    def _temporary_directory(self):
        # Workspace paths avoid Windows sandbox restrictions on atomic renames
        # between entries in the sandbox-provided system temp directory.
        return tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "outputs")

    @staticmethod
    def _fixture(directory: Path, name: str):
        original = _SPECS[name]
        train_members = original.train_members[:2]
        train_count = 2 * len(train_members)
        spec = replace(original, classes=2, train_members=train_members,
                       train_count=train_count, test_count=2)
        train = np.zeros((train_count, 3072), dtype=np.uint8)
        train[1::2] = 100
        test = np.full((2, 3072), 255, dtype=np.uint8)
        members = {spec.test_member: {b"data": test, spec.label_key: [0, 1]},
                   spec.meta_member: {spec.names_key: [b"first", b"second"]}}
        for index, member in enumerate(train_members):
            members[member] = {b"data": train[index * 2:index * 2 + 2], spec.label_key: [0, 1]}
        archive_path = directory / spec.filename
        with tarfile.open(archive_path, "w:gz") as archive:
            for member, value in members.items():
                payload = pickle.dumps(value, protocol=2)
                info = tarfile.TarInfo(f"{spec.folder}/{member}")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
        spec = replace(spec, md5=hashlib.md5(archive_path.read_bytes()).hexdigest())
        return spec, archive_path

    def test_offline_load_cache_native_rgb_and_training_only_statistics(self):
        for name in ("cifar10", "cifar100"):
            with self.subTest(name=name), self._temporary_directory() as temporary:
                directory = Path(temporary)
                spec, archive = self._fixture(directory, name)
                with patch.dict(_SPECS, {name: spec}):
                    split = load_cifar(name, directory, download=False)
                    self.assertEqual(split.x_train.shape, (spec.train_count, 3, 32, 32))
                    self.assertEqual(split.x_train.dtype, np.uint8)
                    self.assertEqual(split.class_names, ("first", "second"))
                    np.testing.assert_allclose(split.mean, [50 / 255] * 3)
                    np.testing.assert_allclose(split.std, [50 / 255] * 3)
                    self.assertTrue((split.x_test == 255).all())
                    self.assertFalse((directory / spec.folder).exists())
                    archive.unlink()
                    cached = load_cifar(name, directory, download=False)
                    np.testing.assert_array_equal(cached.x_train, split.x_train)
                    np.testing.assert_array_equal(cached.y_test, split.y_test)

    def test_invalid_archive_is_rejected_before_pickle_decoding(self):
        with self._temporary_directory() as temporary:
            directory = Path(temporary)
            spec, archive = self._fixture(directory, "cifar10")
            archive.write_bytes(b"not the expected archive")
            with patch.dict(_SPECS, {"cifar10": spec}), patch("src.data.cifar.pickle.load") as decode:
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    load_cifar("cifar10", directory, download=False)
                decode.assert_not_called()

    def test_no_download_mode_never_downloads(self):
        with self._temporary_directory() as temporary, patch("src.data.cifar.urllib.request.urlopen") as open_url:
            with self.assertRaises(FileNotFoundError):
                load_cifar("cifar10", temporary, download=False)
            open_url.assert_not_called()


if __name__ == "__main__":
    unittest.main()
