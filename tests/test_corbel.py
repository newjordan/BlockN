import math
import unittest

from core.architecture import BuildRequest, build
from core.architecture.corbel import PRODUCT, VARIANTS, build_document, rule_checks
from core.architecture.historic import roll_request


class CorbelTests(unittest.TestCase):
    def test_seeded_and_maximum_width(self):
        for variant in VARIANTS:
            requests = [roll_request(PRODUCT, seed, variant=variant) for seed in range(3)]
            requests.append(BuildRequest(product=PRODUCT, variant=variant, width=3, depth=8.4))
            for request in requests:
                with self.subTest(request=request):
                    result = build(request)
                    self.assertEqual(result.quality.status, 'pass',
                                     [c.code for c in result.quality.checks if c.status == 'fail'])
                    self.assertTrue(all(b.mesh.is_watertight for b in result.scene.blocks))

    def test_gallery_length_half_module_boundary(self):
        for variant in VARIANTS:
            for boundary, lower_count in ((3.9, 6), (4.5, 7)):
                for depth, count in ((boundary - .001, lower_count),
                                     (math.nextafter(boundary, 0), lower_count + 1),
                                     (boundary, lower_count + 1),
                                     (math.nextafter(boundary, math.inf), lower_count + 1),
                                     (boundary + .001, lower_count + 1)):
                    with self.subTest(variant=variant, depth=depth):
                        doc = build_document(BuildRequest(product=PRODUCT, variant=variant,
                                                          width=2.7, height=3, depth=depth))
                        doc.metadata.clear()
                        wall = [p for p in doc.placements if p.role == 'wall' and p.position[0] > 0]
                        levels = sorted({p.position[1] for p in wall})
                        for level, shifted in zip(levels, (False, True)):
                            run = sorted((p for p in wall if p.position[1] == level),
                                         key=lambda p: p.position[2])
                            pitch = depth / count
                            expected = ([pitch / 2] + [pitch] * (count - 1) + [pitch / 2]
                                        if shifted else [pitch] * count)
                            self.assertEqual(len(run), len(expected))
                            for stone, length in zip(run, expected):
                                self.assertAlmostEqual(stone.dimensions[2], length)
                        self.assertEqual([(code, ids) for code, ok, _, _, ids
                                          in rule_checks(doc, None) if not ok], [])

    def test_outward_step_is_rejected_even_with_same_bearing(self):
        for variant in VARIANTS:
            for side in (-1, 1):
                with self.subTest(variant=variant, side=side):
                    doc = build(BuildRequest(product=PRODUCT, variant=variant)).document
                    doc.metadata.clear()
                    stone = min((p for p in doc.placements
                                 if p.role == 'corbel' and side * p.position[0] > 0),
                                key=lambda p: p.position[1])
                    x, y, z = stone.position
                    # Reverse the 100 mm step relative to the straight wall below.
                    # The 200 mm translation preserves the transverse overlap.
                    stone.position = (x + side * .20, y, z)
                    checks = {code: ids for code, _, _, _, ids in rule_checks(doc, None)}
                    # Stones above the moved stone may lose bearing; it does not.
                    self.assertNotIn(stone.id, checks['course_seats'])
                    self.assertNotIn(stone.id, checks['course_bond'])
                    self.assertIn(stone.id, checks['corbel_inward_step'])

    def test_oversized_stone_is_rejected_without_breaking_bearing_or_bond(self):
        for variant in VARIANTS:
            for role in ('wall', 'corbel'):
                for side in (-1, 1):
                    with self.subTest(variant=variant, role=role, side=side):
                        doc = build(BuildRequest(product=PRODUCT, variant=variant)).document
                        doc.metadata.clear()
                        stone = min((p for p in doc.placements
                                     if p.role == role and side * p.position[0] > 0),
                                    key=lambda p: p.position[1])
                        x, y, z = stone.position
                        width, height, length = stone.dimensions
                        # Add 1 mm on the interior face only. The outer face,
                        # elevations, and longitudinal joint positions are unchanged.
                        stone.dimensions = (width + .001, height, length)
                        stone.position = (x - side * .0005, y, z)
                        checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(doc, None)}
                        for code in ('course_seats', 'course_bond', 'corbel_inward_step'):
                            self.assertTrue(checks[code][0], (code, checks[code][1]))
                        self.assertFalse(checks['stone_stock'][0])
                        self.assertEqual(checks['stone_stock'][1], [stone.id])

    def test_excess_inward_step_is_rejected_with_full_bearing(self):
        for variant in VARIANTS:
            for side in (-1, 1):
                with self.subTest(variant=variant, side=side):
                    doc = build(BuildRequest(product=PRODUCT, variant=variant)).document
                    doc.metadata.clear()
                    corbels = [p for p in doc.placements
                               if p.role == 'corbel' and side * p.position[0] > 0]
                    spring_y = min(p.position[1] for p in corbels)
                    first_course = [p for p in corbels if p.position[1] == spring_y]
                    seat_y = spring_y - first_course[0].dimensions[1] / 2
                    # Move only the supporting course's outer face. The seat
                    # stays 350 mm wide, but the step above it becomes 101 mm.
                    widened = []
                    for wall in doc.placements:
                        wx, wy, wz = wall.position
                        ww, wh, wl = wall.dimensions
                        if (wall.role == 'wall' and side * wx > 0
                                and abs(wy + wh / 2 - seat_y) < 1e-6):
                            wall.dimensions = (ww + .001, wh, wl)
                            wall.position = (wx + side * .0005, wy, wz)
                            widened.append(wall.id)
                    checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(doc, None)}
                    self.assertTrue(widened)
                    self.assertEqual(checks.pop('stone_stock'), (False, widened))
                    self.assertEqual(checks.pop('corbel_inward_step'),
                                     (False, [p.id for p in first_course]))
                    for code, (ok, ids) in checks.items():
                        self.assertTrue(ok, (code, ids))

    def test_cap_detects_missing_seat_with_other_wall_intact(self):
        doc = build(BuildRequest(product=PRODUCT, variant='high-gallery')).document
        doc.metadata.clear()
        seat = max((p for p in doc.placements if p.role == 'corbel' and p.position[0] > 0),
                   key=lambda p: p.position[1])
        doc.placements.remove(seat)
        checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(doc, None)}
        self.assertFalse(checks['course_seats'][0])
        self.assertTrue(all('.cap.' in pid for pid in checks['course_seats'][1]))

    def test_shortened_cap_breaks_run_without_losing_seating(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                doc = build(BuildRequest(product=PRODUCT, variant=variant, depth=8.4)).document
                doc.metadata.clear()
                caps = sorted((p for p in doc.placements if p.role == 'cap'),
                              key=lambda p: p.position[2])
                cap, neighbor = caps[1:3]
                x, y, z = cap.position
                width, height, length = cap.dimensions
                # Retract only the downstream face by 10 mm, opening one joint.
                cap.dimensions = (width, height, length - .010)
                cap.position = (x, y, z - .005)
                checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(doc, None)}
                self.assertEqual(checks.pop('cap_run'), (False, sorted((cap.id, neighbor.id))))
                for code, (ok, ids) in checks.items():
                    self.assertTrue(ok, (code, ids))

    def test_shifted_cap_joint_keeps_run_but_breaks_module(self):
        for variant in VARIANTS:
            for height in (3, 3.2):
                with self.subTest(variant=variant, height=height):
                    doc = build(BuildRequest(product=PRODUCT, variant=variant,
                                             height=height, depth=8.4)).document
                    doc.metadata.clear()
                    caps = sorted((p for p in doc.placements if p.role == 'cap'),
                                  key=lambda p: p.position[2])
                    left, right = caps[1:3]
                    for cap, delta in ((left, .001), (right, -.001)):
                        x, y, z = cap.position
                        width, thickness, length = cap.dimensions
                        cap.dimensions = (width, thickness, length + delta)
                        cap.position = (x, y, z + .0005)
                    checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(doc, None)}
                    ok, ids = checks.pop('cap_module')
                    self.assertFalse(ok)
                    self.assertCountEqual(ids, (left.id, right.id))
                    for code, (ok, ids) in checks.items():
                        self.assertTrue(ok, (code, ids))

    def test_thin_cap_is_rejected_without_losing_seating_or_coverage(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                doc = build(BuildRequest(product=PRODUCT, variant=variant)).document
                doc.metadata.clear()
                caps = sorted((p for p in doc.placements if p.role == 'cap'),
                              key=lambda p: p.position[2])
                cap = caps[len(caps) // 2]
                x, y, z = cap.position
                width, _, length = cap.dimensions
                # Lower only the upper face by 1 mm; the seat and plan stay fixed.
                cap.dimensions = (width, .199, length)
                cap.position = (x, y - .0005, z)
                checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(doc, None)}
                self.assertEqual(checks.pop('cap_thickness'), (False, [cap.id]))
                for code, (ok, ids) in checks.items():
                    self.assertTrue(ok, (code, ids))
