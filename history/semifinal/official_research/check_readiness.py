"""Check local dependencies and validate the interfaces on invented data only."""

import importlib
import importlib.metadata as metadata
import json
import platform
from pathlib import Path
import time
import unittest

import numpy as np

from readiness_tools import conformal_rank, directional_change, nested_mcar_masks, union_status, validate_partition


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class ReadinessTests(unittest.TestCase):
    def test_four_shared_nested_masks_preserve_real_missing(self):
        observed = np.ones((11, 9), dtype=bool)
        observed[0, :3] = False
        observed[6, 3] = False
        rates = (0, .3, .5, .7)
        masks = nested_mcar_masks(observed, rates, seed=1204)
        repeated = nested_mcar_masks(observed, rates, seed=1204)
        prior = np.zeros_like(observed)
        for rate, mask in masks.items():
            self.assertEqual(mask.sum(), int(observed.sum() * rate + .5))
            self.assertFalse(np.any(mask & ~observed))
            self.assertFalse(np.any(prior & ~mask))
            np.testing.assert_array_equal(mask, repeated[rate])
            injected = np.where(~observed | mask, np.nan, 1.0)
            self.assertEqual(np.isnan(injected).sum(), (~observed).sum() + mask.sum())
            prior = mask

    def test_empty_eligible_and_invalid_masks(self):
        self.assertFalse(nested_mcar_masks(np.zeros((2, 2), dtype=bool), [.7], seed=1)[.7].any())
        for bad in [(-.1,), (1.01,), (.5, .5), (float('nan'),)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                nested_mcar_masks(np.ones((2, 2), dtype=bool), bad, seed=1)
        with self.assertRaises(ValueError):
            nested_mcar_masks([[0, 1]], [.5], seed=1)

    def test_product_partitions(self):
        groups = ['product-a', 'product-a', 'product-b', 'product-c']
        validate_partition({'train': [0, 1], 'calibration': [2], 'test': [3]}, 4, groups=groups)
        for parts in [{'train': [0, 2], 'test': [1, 3]}, {'train': [0, 0, 1], 'test': [2, 3]}, {'train': [0, 1], 'test': [2]}]:
            with self.subTest(parts=parts), self.assertRaises(ValueError):
                validate_partition(parts, 4, groups=groups)

    def test_union_preserves_unknown(self):
        self.assertEqual(union_status(['positive', 'unknown'] + ['negative'] * 3), 'positive')
        self.assertEqual(union_status(['unknown'] + ['negative'] * 4), 'unknown')
        self.assertEqual(union_status(['negative'] * 5), 'negative')
        with self.assertRaises(ValueError):
            union_status([])

    def test_finite_conformal_ranks(self):
        self.assertIsNone(conformal_rank(8, .1))
        self.assertEqual(conformal_rank(9, .1), 9)
        self.assertIsNone(conformal_rank(18, .05))
        self.assertEqual(conformal_rank(19, .05), 19)
        self.assertEqual(conformal_rank(399, .1 / 40), 399)
        with self.assertRaises(ValueError):
            conformal_rank(0, .1)

    def test_decline_in_both_directions(self):
        diff, pct = directional_change(.8, .6, higher_is_better=True, relative_floor=.01)
        self.assertAlmostEqual(diff, .2)
        self.assertAlmostEqual(pct, 25)
        diff, pct = directional_change(.2, .3, higher_is_better=False, relative_floor=.01)
        self.assertAlmostEqual(diff, .1)
        self.assertAlmostEqual(pct, 50)
        self.assertIsNone(directional_change(-.1, -.2, higher_is_better=True, relative_floor=.01)[1])
        self.assertIsNone(directional_change(.001, .004, higher_is_better=False, relative_floor=.01)[1])


def check_environment():
    pins = {}
    for line in (ROOT / 'solution/requirements.txt').read_text('utf-8').splitlines():
        item = line.strip()
        if '==' in item and not item.startswith('#'):
            dist, expected = item.split('==')
            pins[dist] = expected
    import_names = {'scikit-learn': 'sklearn', 'pillow': 'PIL', 'python-docx': 'docx', 'pyyaml': 'yaml'}
    packages = {}
    for dist in sorted(set(pins) | {'numpy', 'pandas', 'scipy', 'openpyxl', 'pypdf'}):
        actual = None
        try:
            actual = metadata.version(dist)
            importlib.import_module(import_names.get(dist.lower(), dist.replace('-', '_').lower()))
            error = None
        except (ImportError, metadata.PackageNotFoundError, OSError) as exc:
            error = str(exc)
        packages[dist] = {'installed': actual, 'expected': pins.get(dist), 'import_error': error}
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': packages, 'matches_and_imports': all(
                row['import_error'] is None and row['expected'] in (None, row['installed']) for row in packages.values())}


if __name__ == '__main__':
    started = time.perf_counter()
    environment = check_environment()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ReadinessTests))
    output = {'scope': 'dependency imports and synthetic interface tests', 'tests_run': result.testsRun,
              'failures': len(result.failures), 'errors': len(result.errors), 'environment': environment,
              'elapsed_seconds': round(time.perf_counter() - started, 3)}
    (HERE / 'evidence' / 'ENGINEERING_CHECK.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() and environment['matches_and_imports'] else 1)

