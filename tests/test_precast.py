import math
import unittest

from core.architecture import BuildRequest, build
from core.architecture.historic import roll_request
from core.architecture.precast import PRODUCT, VARIANTS, rule_checks


class PrecastTests(unittest.TestCase):
    def test_shifted_pad_leaves_girder_supported_but_exposes_pier_base(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                pad = next(p for p in document.placements if p.role == 'pad')
                x, y, z = pad.position
                pier = next(p for p in document.placements if p.role == 'pier'
                            and p.position[0] == x and p.position[2] == z)
                # 275 mm of offset is fully seated; 300 mm leaves a 25 mm overhang.
                for offset in (.275, .300):
                    pad.position = (x, y, z + offset)
                    checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                    self.assertTrue(checks['end_bearings'][0])
                    expected = (True, []) if offset == .275 else (False, [pier.id])
                    self.assertEqual(checks['pier_seats'], expected)

    def test_girder_requires_full_width_seat_on_pier(self):
        for variant in VARIANTS:
            document = build(BuildRequest(product=PRODUCT, variant=variant)).document
            document.metadata.clear()
            girder = next(p for p in document.placements if p.role == 'girder')
            end = girder.position[0] - girder.dimensions[0] / 2
            pier = next(p for p in document.placements if p.role == 'pier'
                        and abs(p.position[0] - end) < 1e-6
                        and p.position[2] == girder.position[2])
            x, y, z = pier.position
            # A 450 mm pier can shift 25 mm before a 400 mm girder overhangs.
            for offset in (-.026, -.025, .025, .026):
                with self.subTest(variant=variant, offset=offset):
                    pier.position = (x, y, z + offset)
                    checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                    self.assertEqual(checks['pier_seats'], (True, []))
                    self.assertEqual(checks['plank_layout'], (True, []))
                    # Only the girder can fail: the roof planks above it still bear.
                    expected = (True, []) if abs(offset) == .025 else (False, [girder.id])
                    self.assertEqual(checks['end_bearings'], expected)

    def test_shifted_plank_keeps_bearing_but_breaks_roof_layout(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                plank = next(p for p in document.placements if p.role == 'plank')
                baseline = {code: ok for code, ok, _, _, _ in rule_checks(document, None)}
                self.assertTrue(baseline['plank_layout'])

                # Move along the girders, not across the clear span. The plank
                # still bears at both ends but leaves a gap next to its neighbor.
                x, y, z = plank.position
                plank.position = (x + .025, y, z)
                checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                self.assertTrue(checks['end_bearings'][0])
                self.assertFalse(checks['plank_layout'][0])
                self.assertIn(plank.id, checks['plank_layout'][1])

    def test_interior_plank_gap_preserves_end_bearing(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                first = next(p for p in document.placements if p.role == 'plank')
                strip = sorted((p for p in document.placements if p.role == 'plank'
                                and p.position[2] == first.position[2]),
                               key=lambda p: p.position[0])
                plank, neighbor = strip[:2]
                baseline = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                self.assertTrue(all(ok for ok, _ in baseline.values()))

                # Trim only the right edge, so this opens one joint without
                # moving the perimeter, shifting a plank, or adding an overlap.
                x, y, z = plank.position
                width, thickness, span = plank.dimensions
                self.assertAlmostEqual(x + width / 2,
                                       neighbor.position[0] - neighbor.dimensions[0] / 2)
                plank.position = (x - .001, y, z)
                plank.dimensions = (width - .002, thickness, span)
                checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                ok, ids = checks.pop('plank_layout')
                self.assertFalse(ok)
                self.assertIn(neighbor.id, ids)
                baseline.pop('plank_layout')
                self.assertEqual(checks, baseline)

    def test_shifted_shared_plank_joint_breaks_equal_width_module(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                first = next(p for p in document.placements if p.role == 'plank')
                neighbor = min((p for p in document.placements if p.role == 'plank'
                                and p.position[2] == first.position[2]
                                and p.position[0] > first.position[0]),
                               key=lambda p: p.position[0])
                baseline = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                self.assertTrue(all(ok for ok, _ in baseline.values()))
                self.assertAlmostEqual(first.position[0] + first.dimensions[0] / 2,
                                       neighbor.position[0] - neighbor.dimensions[0] / 2)
                # Move only the common edge. Both planks still tile the bay
                # and neither exceeds the maximum stock width.
                for part, delta in ((first, .001), (neighbor, -.001)):
                    x, y, z = part.position
                    width, thickness, span = part.dimensions
                    part.position = (x + .0005, y, z)
                    part.dimensions = (width + delta, thickness, span)
                actual = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                self.assertEqual(actual.get('plank_module'), (False, sorted([first.id, neighbor.id])))
                actual.pop('plank_module')
                baseline.pop('plank_module', None)
                self.assertEqual(actual, baseline)

    def test_thickened_plank_keeps_bearing_and_layout_but_fails_stock_thickness(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                plank = next(p for p in document.placements if p.role == 'plank')
                baseline = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                self.assertTrue(all(ok for ok, _ in baseline.values()))

                # Add 1 mm to the top only: the bearing face and plan stay fixed.
                x, y, z = plank.position
                width, thickness, span = plank.dimensions
                plank.position = (x, y + .0005, z)
                plank.dimensions = (width, thickness + .001, span)

                expected = {**baseline, 'plank_thickness': (False, [plank.id])}
                actual = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                self.assertEqual(actual, expected)

    def test_narrow_center_girder_keeps_bearings_and_roof_layout(self):
        document = build(BuildRequest(product=PRODUCT, variant='double-aisle')).document
        document.metadata.clear()
        girder = next(p for p in document.placements
                      if p.role == 'girder' and p.position[2] == 0.)
        baseline = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
        self.assertTrue(all(ok for ok, _ in baseline.values()))

        # The center row sets the shared plank joint by centerline, not face.
        # Narrowing this beam preserves the joint and still seats both planks.
        length, depth, width = girder.dimensions
        girder.dimensions = (length, depth, width - .001)

        actual = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
        self.assertEqual(actual, {**baseline, 'stock': (False, [girder.id])})

    def test_fractional_plank_width_boundary(self):
        # Construct the exact stock boundary from four bays of three planks.
        boundary = .8 + 4 * (3 * 1.2)
        for variant in VARIANTS:
            aisles = 1 if variant == 'single-aisle' else 2
            cases = ((-.001, 3), (0, 3), (math.ulp(boundary), 3), (.001, 4))
            for offset, per_bay in cases:
                with self.subTest(variant=variant, offset=offset):
                    width = boundary + offset
                    document = build(BuildRequest(product=PRODUCT, variant=variant,
                                                  width=width, parameters={'variation': 0})).document
                    document.metadata.clear()
                    planks = [p for p in document.placements if p.role == 'plank']
                    self.assertEqual(len(planks), aisles * 4 * per_bay)
                    for plank in planks:
                        self.assertAlmostEqual(plank.dimensions[0], (width-.8) / (4 * per_bay))
                    self.assertEqual([code for code, ok, _, _, _ in rule_checks(document, None)
                                      if not ok], [])

    def test_seeded_variants(self):
        for variant in VARIANTS:
            for seed in range(5):
                with self.subTest(variant=variant, seed=seed):
                    result = build(roll_request(PRODUCT, seed, variant=variant))
                    self.assertEqual(result.quality.status, 'pass',
                                     [c.code for c in result.quality.checks if c.status == 'fail'])
                    self.assertTrue(all(b.mesh.is_watertight for b in result.scene.blocks))

    def test_roof_planks_lose_bearing_when_girder_removed(self):
        document = build(BuildRequest(product=PRODUCT, variant='double-aisle')).document
        document.metadata.clear()
        girder = next(p for p in document.placements if p.role == 'girder' and p.position[2] == 0.)
        document.placements.remove(girder)
        checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
        self.assertTrue(checks['pier_seats'][0])
        self.assertFalse(checks['end_bearings'][0])
        self.assertTrue(all('.plank.' in pid for pid in checks['end_bearings'][1]))
