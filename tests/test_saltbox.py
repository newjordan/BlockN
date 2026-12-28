from dataclasses import replace
from itertools import product
import unittest

from core.architecture import BuildRequest, build
from core.architecture.historic import roll_request
from core.architecture.saltbox import MAX_BAY, PLINTH, PRODUCT, SIZE, VARIANTS
from core.architecture.service import compile_document


class SaltboxTests(unittest.TestCase):
    def test_envelopes_have_a_walkable_open_entry_and_a_long_rear_roof(self):
        counts = {}
        for w, h, d in product(*SIZE.values()):
            with self.subTest(width=w, height=h, depth=d):
                result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                            variant=VARIANTS[1], seed=38, detail='concept'))
                self.assertEqual(result.quality.status, 'pass', result.quality.checks)
                self.assertTrue(all(b.mesh.is_volume for b in result.scene.blocks))
                for actual, expected in zip(result.quality.metrics['bounds_size'], (w, h, d)):
                    self.assertAlmostEqual(actual, expected)
                rules = result.document.metadata['saltbox_rules']
                self.assertLess(rules['ridge_z'], 0)
                count = counts[w] = rules['front_bays']
                self.assertLessEqual((w-.36)/count, MAX_BAY)
                self.assertEqual(count % 2, 1)
                for p in result.document.placements:
                    x, y, z = p.position
                    dx, dy, _ = p.dimensions
                    if p.role in {'clapboard', 'trim', 'sash'} and z < -d/4 and abs(x) < dx/2:
                        self.assertFalse(y+dy/2 > PLINTH+.01 and y-dy/2 < 2.45, p.id)
        self.assertGreater(counts[max(counts)], counts[min(counts)])

    def test_reroll_and_geometry_based_checks(self):
        request = roll_request(PRODUCT, 13, detail='concept')
        result = build(request)
        self.assertEqual(result.document.fingerprint(), build(request).document.fingerprint())
        self.assertNotEqual(result.document.fingerprint(), build(roll_request(PRODUCT, 14)).document.fingerprint())
        parts = result.document.placements
        for role, code in [('roof', 'catslide_roof'), ('sash', 'ordered_front')]:
            part = next(p for p in parts if p.role == role)
            damaged = replace(result.document, metadata={}, placements=[p for p in parts if p.id != part.id])
            self.assertIn(f'saltbox.{code}', {c.code for c in compile_document(damaged).quality.checks
                                             if c.status == 'fail'})
