import unittest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request, style_for
from core.architecture.streamline import MAX_BAY, PRODUCT, rule_checks


class StreamlineTests(unittest.TestCase):
    def test_scaling_and_solid_geometry(self):
        self.assertEqual(describe_product(PRODUCT)['architect_id'], 'streamline')
        counts = []
        for size in ((16, 4, 7), (38, 8, 13), (96, 11, 22), (16, 5.881, 22), (96, 5.88, 7)):
            with self.subTest(size=size):
                result = build(BuildRequest(product=PRODUCT, width=size[0], height=size[1],
                                            depth=size[2], seed=23, detail='concept'))
                self.assertEqual(result.quality.status, 'pass',
                                 [c.message for c in result.quality.checks if c.status == 'fail'])
                self.assertTrue(all(b.mesh.is_watertight and b.mesh.volume > 0 for b in result.scene.blocks))
                for actual, expected in zip(result.quality.metrics['bounds_size'], size):
                    self.assertAlmostEqual(actual, expected)
                rules = result.document.metadata['streamline_rules']
                self.assertEqual(rules['bays'] % 2, 1)
                self.assertLessEqual(rules['bay_span'], MAX_BAY)
                counts.append(rules['bays'])
        self.assertEqual(counts[:3], sorted(set(counts[:3])))

    def test_replay_and_missing_pier(self):
        request = roll_request(PRODUCT, 19, detail='concept')
        document = build(request).document
        self.assertEqual(document.fingerprint(), build(request).document.fingerprint())
        self.assertNotEqual(document.fingerprint(), build(roll_request(PRODUCT, 20, detail='concept')).document.fingerprint())
        _, form = style_for(PRODUCT)
        document.metadata.clear()
        document.placements.remove(next(p for p in document.placements if p.role == 'pier'))
        self.assertFalse(next(rule_checks(document, form))[1])
