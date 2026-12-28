import unittest
from dataclasses import replace

from core.architecture import BuildRequest, build
from core.architecture.historic import roll_request
from core.architecture.pumphouse import PRODUCT, VARIANTS, rule_checks


class PumpHouseTests(unittest.TestCase):
    def test_seeded_variants_and_catalog_defaults(self):
        for variant in VARIANTS:
            requests = [BuildRequest(product=PRODUCT, variant=variant, depth=5)]
            requests.extend(roll_request(PRODUCT, seed, variant=variant) for seed in range(3))
            for request in requests:
                with self.subTest(variant=variant, seed=request.seed):
                    result = build(request)
                    self.assertEqual(result.quality.status, 'pass',
                                     [c.code for c in result.quality.checks if c.status == 'fail'])

    def test_fractional_brick_module_boundary(self):
        for variant in VARIANTS:
            for size, expected in ((4.724, 4.5), (4.725, 4.725), (4.726, 4.725)):
                with self.subTest(variant=variant, size=size):
                    document = build(BuildRequest(product=PRODUCT, variant=variant,
                                                  width=size, depth=size,
                                                  parameters={'variation': 0})).document
                    bricks = [p for p in document.placements if p.role == 'brick']
                    for axis in (0, 2):
                        low = min(p.position[axis] - p.dimensions[axis]/2 for p in bricks)
                        high = max(p.position[axis] + p.dimensions[axis]/2 for p in bricks)
                        self.assertAlmostEqual(high - low, expected)
                    document.metadata.clear()
                    self.assertEqual([code for code, ok, *_ in rule_checks(document, None)
                                      if not ok], [])

    def test_missing_plate_invalidates_bearings_without_metadata(self):
        document = build(BuildRequest(product=PRODUCT)).document
        document.metadata.clear()
        document.placements.remove(next(p for p in document.placements if p.role == 'plate'))
        checks = {code: ok for code, ok, *_ in rule_checks(document, None)}
        self.assertFalse(checks['span_bearings'])

    def test_partial_lintel_bearing_fails_even_with_contact_at_both_ends(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                lintel = next(p for p in document.placements if p.role == 'lintel')
                x, y, z = lintel.position
                width, height, length = lintel.dimensions
                left = z - length / 2
                bottom = y - height / 2
                # Remove one brick touching the outer edge of the left seat.
                # The remaining bricks still contact both ends of the lintel.
                brick = next(p for p in document.placements if p.role == 'brick'
                             and abs(p.position[1] + p.dimensions[1] / 2 - bottom) < 1e-6
                             and abs(p.position[0] - x) < (width + p.dimensions[0]) / 2 - 1e-6
                             and p.position[2] - p.dimensions[2] / 2 <= left + 1e-6
                             and p.position[2] + p.dimensions[2] / 2 > left + 1e-6)
                document.placements.remove(brick)
                checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                self.assertTrue(checks['span_bearings'][0])
                self.assertTrue(checks['plate_bearings'][0])
                self.assertEqual(checks['lintel_bearings'], (False, [lintel.id]))

    def test_shifted_lintel_loses_jamb_bearing_despite_contact_at_both_ends(self):
        for variant in VARIANTS:
            document = build(BuildRequest(product=PRODUCT, variant=variant)).document
            document.metadata.clear()
            lintel = next(p for p in document.placements if p.role == 'lintel')
            index = document.placements.index(lintel)
            x, y, z = lintel.position
            baseline = {code: ids for code, ok, _, _, ids in rule_checks(document, None) if not ok}
            self.assertEqual(baseline, {})
            for shift in (-.001, .001):
                with self.subTest(variant=variant, shift=shift):
                    # Slide along the span, preserving the stock dimensions and
                    # contact at both ends but leaving one jamb with 224 mm.
                    document.placements[index] = replace(lintel, position=(x, y, z + shift))
                    failures = {code: ids for code, ok, _, _, ids in rule_checks(document, None) if not ok}
                    self.assertEqual(failures, {'lintel_bearings': [lintel.id]})

    def test_off_size_lintel_fails_stock_check_despite_full_jamb_bearing(self):
        for variant in VARIANTS:
            document = build(BuildRequest(product=PRODUCT, variant=variant)).document
            document.metadata.clear()
            lintel = next(p for p in document.placements if p.role == 'lintel')
            index = document.placements.index(lintel)
            x, y, z = lintel.position
            width, height, length = lintel.dimensions
            # Narrow the section or lower its top; keep the underside and ends seated.
            for edit in (replace(lintel, dimensions=(width - .001, height, length)),
                         replace(lintel, position=(x, y - .0005, z),
                                 dimensions=(width, height - .001, length))):
                with self.subTest(variant=variant, dimensions=edit.dimensions):
                    document.placements[index] = edit
                    failures = {code: ids for code, ok, _, _, ids in rule_checks(document, None) if not ok}
                    self.assertEqual(failures, {'lintel_stock': [lintel.id]})

    def test_rebonded_patch_fails_even_with_same_wall_coverage(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                # Replace two adjacent headers with two stretchers occupying
                # exactly the same footprint in the lowest side-wall course.
                bricks = [p for p in document.placements if p.role == 'brick']
                first, second = bricks[4:6]
                x = (first.position[0] + second.position[0]) / 2
                _, y, z = first.position
                dx, dy, dz = first.dimensions
                for brick, sign in zip((first, second), (-1, 1)):
                    index = document.placements.index(brick)
                    document.placements[index] = replace(brick, position=(x, y, z + sign*dx/2),
                                                         dimensions=(dz, dy, dx))
                checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                for code in ('brick_stock', 'span_bearings', 'plate_bearings', 'lintel_bearings'):
                    self.assertTrue(checks[code][0], code)
                self.assertEqual(checks['brick_bond'], (False, [first.id, second.id]))

    def test_plate_splice_rejects_gap_and_overlap_despite_bearing(self):
        for variant in VARIANTS:
            document = build(BuildRequest(product=PRODUCT, variant=variant)).document
            document.metadata.clear()
            plates = [p for p in document.placements if p.role == 'plate']
            first = min(plates, key=lambda p: p.position[0])
            second = min((p for p in plates if p is not first and p.position[2] == first.position[2]),
                         key=lambda p: p.position[0])
            index = document.placements.index(first)
            x, y, z = first.position
            dx, dy, dz = first.dimensions
            for delta in (-.01, .01):
                with self.subTest(variant=variant, delta=delta):
                    # Keep the terminal face fixed; move only the splice face.
                    document.placements[index] = replace(first, position=(x + delta / 2, y, z),
                                                         dimensions=(dx + delta, dy, dz))
                    checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                    self.assertTrue(checks['plate_bearings'][0])
                    self.assertTrue(checks['span_bearings'][0])
                    self.assertEqual(checks['plate_splices'], (False, sorted([first.id, second.id])))

    def test_narrow_plate_fails_splice_check_despite_full_bearing(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                baseline = {code: ok for code, ok, *_ in rule_checks(document, None)}
                self.assertTrue(all(baseline.values()), baseline)
                plates = [p for p in document.placements if p.role == 'plate']
                plate = min(plates, key=lambda p: p.position[0])
                length, height, width = plate.dimensions
                # Keep the centerline, top and splice faces' longitudinal
                # positions fixed. Only the cross-section changes.
                index = document.placements.index(plate)
                document.placements[index] = replace(plate, dimensions=(length, height, width - .010))
                failures = {code: ids for code, ok, _, _, ids in rule_checks(document, None) if not ok}
                self.assertEqual(failures, {'plate_splices': [plate.id]})

    def test_off_module_splice_fails_despite_flush_faces_and_full_bearing(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                plates = [p for p in document.placements if p.role == 'plate']
                first = min(plates, key=lambda p: p.position[0])
                second = min((p for p in plates if p.position[2] == first.position[2]
                              and p.position[0] > first.position[0]), key=lambda p: p.position[0])
                # Move the shared face left by 1 mm without opening a gap or
                # moving the ends of the run. Both pieces remain below the stock limit.
                for plate, delta in ((first, -.001), (second, .001)):
                    x, y, z = plate.position
                    length, height, width = plate.dimensions
                    document.placements[document.placements.index(plate)] = replace(
                        plate, position=(x - .0005, y, z), dimensions=(length + delta, height, width))
                failures = {code: ids for code, ok, _, _, ids in rule_checks(document, None) if not ok}
                self.assertEqual(failures, {'plate_splices': sorted([first.id, second.id])})
