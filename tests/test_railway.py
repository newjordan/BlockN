import unittest
import numpy as np

from core.architecture import BuildRequest, build
from core.architecture.historic import roll_request
from core.architecture.railway import PRODUCT, VARIANTS, _bearing_faces, rule_checks


class RailwayTests(unittest.TestCase):
    def test_seeded_canopies_respect_stock_and_bearings(self):
        for variant in VARIANTS:
            for seed in range(4):
                with self.subTest(variant=variant, seed=seed):
                    request = roll_request(PRODUCT, seed, variant=variant)
                    result = build(request)
                    self.assertEqual(result.quality.status, 'pass',
                                     [c.code for c in result.quality.checks if c.status == 'fail'])
                    self.assertTrue(all(b.mesh.is_watertight for b in result.scene.blocks))

    def test_roof_modules_at_fractional_bay_boundaries(self):
        for variant, rise in zip(VARIANTS, (.85, 1.35)):
            for offset, columns, intervals in ((-.001, 30, 20), (0., 30, 20), (.001, 31, 21)):
                with self.subTest(variant=variant, offset=offset):
                    # Width crosses both stock limits; sloped length crosses
                    # seventeen 300 mm courses at the same time.
                    depth = ((5.1 + offset)**2 - rise**2)**.5
                    document = build(BuildRequest(product=PRODUCT, variant=variant,
                                                  width=12 + offset, depth=depth, bays=4,
                                                  parameters={"variation": 0})).document
                    document.metadata.clear()
                    courses = 17 + (offset > 0)
                    roles = [p.role for p in document.placements]
                    self.assertEqual(roles.count('tile'), columns * courses)
                    self.assertEqual(roles.count('rafter'), intervals + 1)
                    self.assertEqual(roles.count('batten'), courses * ((intervals + 4) // 5))
                    self.assertEqual([code for code, passed, *_ in rule_checks(document, None)
                                      if not passed], [])

    def test_missing_bearings_detected_without_build_metadata(self):
        document = build(BuildRequest(product=PRODUCT)).document
        document.metadata.clear()
        for role, check in [('post', 'frame_bearings'), ('purlin_stand', 'purlin_bearings')]:
            with self.subTest(role=role):
                removed = next(p for p in document.placements if p.role == role)
                document.placements.remove(removed)
                checks = {code: passed for code, passed, *_ in rule_checks(document, None)}
                self.assertFalse(checks[check])

    def test_wrong_purlin_slope_with_same_bounds_is_detected(self):
        document = build(BuildRequest(product=PRODUCT)).document
        document.metadata.clear()
        purlin = next(p for p in document.placements if p.role == 'purlin')
        # Reflect the mesh in Z and reverse winding; bounds and stand seats
        # remain unchanged, but the actual top face slopes the wrong way.
        for vertex in purlin.parameters['vertices']:
            vertex[2] *= -1
        for face in purlin.parameters['faces']:
            face.reverse()
        checks = {code: (passed, ids) for code, passed, _, _, ids in rule_checks(document, None)}
        self.assertTrue(checks['purlin_bearings'][0])
        self.assertFalse(checks['rafter_seating'][0])
        self.assertTrue(checks['rafter_seating'][1])

    def test_batten_removal_and_lifted_tile_detected_without_metadata(self):
        document = build(BuildRequest(product=PRODUCT)).document
        document.metadata.clear()
        batten = next(p for p in document.placements if p.role == 'batten')
        document.placements.remove(batten)
        checks = {code: (passed, ids) for code, passed, _, _, ids in rule_checks(document, None)}
        self.assertTrue(checks['rafter_seating'][0])
        self.assertFalse(checks['tile_seating'][0])
        self.assertTrue(checks['tile_seating'][1])
        document.placements.append(batten)
        tile = next(p for p in document.placements if p.role == 'tile')
        x, y, z = tile.position
        tile.position = (x, y + .005, z)
        checks = {code: (passed, ids) for code, passed, _, _, ids in rule_checks(document, None)}
        self.assertTrue(checks['batten_seating'][0])
        self.assertEqual(checks['tile_seating'], (False, [tile.id]))

    def test_shifted_and_missing_tile_fail_layout_independently_of_bearing(self):
        document = build(BuildRequest(product=PRODUCT)).document
        document.metadata.clear()
        tile = next(p for p in document.placements if p.role == 'tile')
        x, y, z = tile.position
        tile.position = (x + .01, y, z)
        checks = {code: (passed, ids) for code, passed, _, _, ids in rule_checks(document, None)}
        self.assertTrue(checks['tile_seating'][0])
        self.assertEqual(checks['tile_layout'], (False, [tile.id]))
        document.placements.remove(tile)
        checks = {code: passed for code, passed, *_ in rule_checks(document, None)}
        self.assertTrue(checks['tile_seating'])
        self.assertFalse(checks['tile_layout'])

    def test_shifted_batten_splice_fails_while_both_ends_still_bear(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                first = next(p for p in document.placements if p.role == 'batten')
                row = sorted((p for p in document.placements if p.role == 'batten'
                              and abs(p.position[2] - first.position[2]) < 1e-6),
                             key=lambda p: p.position[0])
                a, b = row[:2]
                x, y, z = a.position
                a.position = (x + .01, y, z)
                checks = {code: (passed, ids) for code, passed, _, _, ids in
                          rule_checks(document, None)}
                self.assertTrue(checks['batten_seating'][0])
                self.assertTrue(checks['tile_seating'][0])
                passed, ids = checks['batten_splices']
                self.assertFalse(passed)
                self.assertCountEqual(ids, [a.id, b.id])

    def test_edge_rafter_overhang_fails_while_battens_still_bear(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                rafter = min((p for p in document.placements if p.role == 'rafter'),
                             key=lambda p: p.position[0])
                x, y, z = rafter.position
                # X translation preserves coplanarity and 70 mm of the 80 mm seat.
                rafter.position = (x - .01, y, z)
                checks = {code: (passed, ids) for code, passed, _, _, ids in
                          rule_checks(document, None)}
                self.assertTrue(checks['purlin_bearings'][0])
                self.assertTrue(checks['batten_seating'][0])
                self.assertEqual(checks['rafter_seating'], (False, [rafter.id]))

    def test_post_footprint_must_fit_on_its_pad(self):
        for variant in VARIANTS:
            document = build(BuildRequest(product=PRODUCT, variant=variant)).document
            document.metadata.clear()
            post = next(p for p in document.placements if p.role == 'post')
            pad = next(p for p in document.placements if p.role == 'pad'
                       and p.position[::2] == post.position[::2])
            origin = pad.position
            for axis in (0, 2):
                for shift in (.190, .191):
                    with self.subTest(variant=variant, axis=axis, shift=shift):
                        position = list(origin)
                        position[axis] += shift
                        pad.position = tuple(position)
                        checks = {code: (passed, ids) for code, passed, _, _, ids in
                                  rule_checks(document, None)}
                        expected = (True, []) if shift == .190 else (False, [post.id])
                        self.assertEqual(checks.pop('frame_bearings'), expected)
                        self.assertTrue(all(passed for passed, _ in checks.values()), checks)

    def test_shifted_splice_stand_leaves_purlin_ends_partly_seated(self):
        for variant in VARIANTS:
            document = build(BuildRequest(product=PRODUCT, variant=variant)).document
            document.metadata.clear()
            row = sorted((p for p in document.placements if p.role == 'purlin'
                          and abs(p.position[2]) < 1e-6), key=lambda p: p.position[0])
            left, right = row[:2]
            joint = left.position[0] + left.dimensions[0] / 2
            stand = next(p for p in document.placements if p.role == 'purlin_stand'
                         and abs(p.position[0] - joint) < 1e-6 and abs(p.position[2]) < 1e-6)
            x, y, z = stand.position
            for shift in (-.001, .001):
                with self.subTest(variant=variant, shift=shift):
                    # Still on the tie, but 1 mm of both purlin ends overhangs.
                    stand.position = (x, y, z + shift)
                    checks = {code: (passed, ids) for code, passed, _, _, ids in
                              rule_checks(document, None)}
                    passed, ids = checks.pop('purlin_bearings')
                    self.assertFalse(passed)
                    self.assertCountEqual(ids, [left.id, right.id])
                    self.assertTrue(all(passed for passed, _ in checks.values()), checks)

    def test_off_size_batten_keeps_bearing_and_splices(self):
        for variant in VARIANTS:
            document = build(BuildRequest(product=PRODUCT, variant=variant)).document
            document.metadata.clear()
            batten = next(p for p in document.placements if p.role == 'batten')
            dimensions = np.asarray(batten.dimensions)
            vertices = dimensions * batten.parameters['vertices']
            across = np.cross((1., 0., 0.), _bearing_faces(batten, 1)[0][1])
            for width in (.049, .051):
                with self.subTest(variant=variant, width=width):
                    # Change only the width in the roof plane, not either seat plane.
                    edited = vertices + np.outer(vertices @ across * (width / .05 - 1), across)
                    batten.dimensions = tuple(np.ptp(edited, axis=0))
                    batten.parameters['vertices'] = (edited / batten.dimensions).tolist()
                    checks = {code: (passed, ids) for code, passed, _, _, ids in
                              rule_checks(document, None)}
                    self.assertEqual(checks.pop('batten_stock'), (False, [batten.id]))
                    self.assertTrue(all(passed for passed, _ in checks.values()), checks)

    def test_narrow_purlin_keeps_stand_and_rafter_bearing(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                purlin = next(p for p in document.placements if p.role == 'purlin')
                vertices = np.asarray(purlin.dimensions) * purlin.parameters['vertices']
                normal = _bearing_faces(purlin, 1)[0][1]
                top = vertices[:, 1] > vertices[:, 1].min() + .01
                # Trim both edges symmetrically and preserve the sloping seat plane.
                dz = np.where(vertices[:, 2] > 0, -.0005, .0005)
                vertices[:, 2] += dz
                vertices[top, 1] -= dz[top] * normal[2] / normal[1]
                lo, hi = vertices.min(axis=0), vertices.max(axis=0)
                center = (lo + hi) / 2
                purlin.position = tuple(np.asarray(purlin.position) + center)
                purlin.dimensions = tuple(hi - lo)
                purlin.parameters['vertices'] = ((vertices - center) / (hi - lo)).tolist()
                checks = {code: (passed, ids) for code, passed, _, _, ids in
                          rule_checks(document, None)}
                self.assertEqual(checks.pop('purlin_stock'), (False, [purlin.id]))
                self.assertTrue(all(passed for passed, _ in checks.values()), checks)
