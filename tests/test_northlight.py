from dataclasses import replace
import unittest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.northlight import PRODUCT
from core.architecture.service import compile_document


class NorthLightTests(unittest.TestCase):
    def test_grid_scales_instead_of_stretching_bays(self):
        self.assertEqual(describe_product(PRODUCT)['architect_id'], 'northlight')
        counts = []
        for width, height, depth in ((8, 5, 8), (23.3, 6.7, 19.2), (60, 9, 48)):
            request = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth, detail='concept')
            result = build(request)
            self.assertEqual(result.quality.status, 'pass', [c.code for c in result.quality.checks if c.status == 'fail'])
            self.assertTrue(all(b.mesh.is_watertight and b.mesh.volume > 0 for b in result.scene.blocks))
            for actual, expected in zip(result.quality.metrics['bounds_size'], (width, height, depth)):
                self.assertAlmostEqual(actual, expected, places=5)
            counts.append(sum(p.role == 'north_light' for p in result.document.placements))
        self.assertEqual(counts, sorted(set(counts)))

    def test_roll_replays_and_geometry_check_rejects_missing_or_reversed_parts(self):
        request = roll_request(PRODUCT, 2, detail='concept')
        self.assertEqual(request.to_dict(), roll_request(PRODUCT, 2, detail='concept').to_dict())
        result = build(request)
        self.assertEqual(result.quality.status, 'pass')
        self.assertEqual(result.document.fingerprint(), build(request).document.fingerprint())
        parts = result.document.placements
        light = next(p for p in parts if p.role == 'north_light')
        roof = next(p for p in parts if p.role == 'roof')
        mirror = replace(roof, parameters={**roof.parameters,
                         'vertices': [[x, y, -z] for x, y, z in roof.parameters['vertices']],
                         'faces': [face[::-1] for face in roof.parameters['faces']]})
        for role, placements, code in (
            ('light', [p for p in parts if p.id != light.id], 'daylight_grid'),
            ('roof', [p for p in parts if p.id != roof.id], 'daylight_grid'),
            ('reversed roof', [mirror if p.id == roof.id else p for p in parts], 'north_pitch'),
        ):
            with self.subTest(role=role):
                quality = compile_document(replace(result.document, placements=placements, metadata={})).quality
                self.assertIn(f'northlight.{code}', {c.code for c in quality.checks if c.status == 'fail'})
