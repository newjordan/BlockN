import unittest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request, style_for
from core.architecture.venetian import MAX_BAY, PRODUCT, rule_checks


class VenetianTests(unittest.TestCase):
    def test_scale_and_silhouette(self):
        self.assertEqual(describe_product(PRODUCT)['architect_id'], 'venetian')
        counts = []
        for w, h, d, variant in ((9, 9, 7, 'open-loggia'), (18.4, 12, 11, 'balustraded-loggia'),
                                 (36, 16, 20, 'balustraded-loggia')):
            with self.subTest(width=w):
                result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                            variant=variant, seed=34, detail='concept'))
                self.assertEqual(result.quality.status, 'pass', [c.message for c in result.quality.checks if c.status == 'fail'])
                self.assertTrue(all(b.mesh.is_watertight and b.mesh.volume > 0 for b in result.scene.blocks))
                for actual, expected in zip(result.quality.metrics['bounds_size'], (w, h, d)):
                    self.assertAlmostEqual(actual, expected, places=5)
                data = result.document.metadata['venetian_rules']
                self.assertEqual(data['arcade_bays'] % 2, 1)
                self.assertLessEqual(data['bay_span'], MAX_BAY)
                counts.append(data['arcade_bays'])
                self.assertEqual(any(p.role == 'rail' for p in result.document.placements), variant == 'balustraded-loggia')
        self.assertEqual(counts, sorted(set(counts)))

    def test_roll_replays_and_a_missing_voussoir_is_detected(self):
        request = roll_request(PRODUCT, 11, detail='concept')
        result = build(request)
        document = result.document
        self.assertEqual(document.fingerprint(), build(roll_request(PRODUCT, 11, detail='concept')).document.fingerprint())
        _, form = style_for(PRODUCT)
        document.metadata.clear()
        part = next(p for p in document.placements if p.role == 'voussoir')
        document.placements.remove(part)
        self.assertFalse(next(rule_checks(document, form))[1])
