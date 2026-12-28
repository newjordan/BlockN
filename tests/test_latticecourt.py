import unittest
from dataclasses import replace

from core.architecture import BuildRequest, build
from core.architecture.historic import roll_request
from core.architecture.latticecourt import PRODUCT, VARIANTS, rule_checks


class LatticeCourtTests(unittest.TestCase):
    def test_seeded_and_boundary_builds(self):
        for variant in VARIANTS:
            requests = [roll_request(PRODUCT, seed, variant=variant) for seed in range(4)]
            requests.extend(BuildRequest(product=PRODUCT, variant=variant, width=w, height=h, depth=d)
                            for w, h, d in ((6, 3, 4), (15, 5, 7), (9, 4, 4.22), (9, 4, 4.31)))
            for request in requests:
                with self.subTest(request=request.to_dict()):
                    result = build(request)
                    self.assertEqual(result.quality.status, 'pass',
                                     [c.code for c in result.quality.checks if c.status == 'fail'])
                    self.assertTrue(all(b.mesh.is_watertight for b in result.scene.blocks))

    def test_missing_middle_joist_is_detected_without_metadata(self):
        document = build(BuildRequest(product=PRODUCT, variant='open-court')).document
        document.metadata.clear()
        louver = next(p for p in document.placements if p.role == 'louver')
        middle = next(p for p in document.placements if p.role == 'joist'
                      and abs(p.position[0]-louver.position[0]) < 1e-6)
        document.placements.remove(middle)
        checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
        self.assertFalse(checks['lattice_bearings'][0])
        self.assertIn(louver.id, checks['lattice_bearings'][1])
        self.assertTrue(checks['lattice_stock'][0])

    def test_shifted_louver_retains_bearing_but_breaks_course_alignment(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                louver = min((p for p in document.placements if p.role == 'louver'),
                             key=lambda p: abs(p.position[2]))
                x, y, z = louver.position
                louver.position = (x, y, z + .01)
                checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                self.assertTrue(checks['lattice_bearings'][0])
                self.assertTrue(checks['lattice_shared_joist_seat'][0])
                self.assertEqual(checks['lattice_louver_layout'], (False, [louver.id]))

    def test_split_center_header_preserves_bearing_but_breaks_shared_seat(self):
        document = build(BuildRequest(product=PRODUCT, variant='double-walk')).document
        document.metadata.clear()
        header = next(p for p in document.placements
                      if p.role == 'header' and p.position[2] == 0)
        x, y, z = header.position
        length, height, width = header.dimensions
        joists = [p for p in document.placements if p.role == 'joist'
                  and x-length/2 < p.position[0] < x+length/2]
        self.assertEqual(len(joists), 6)
        self.assertTrue(all(ok for _, ok, _, _, _ in rule_checks(document, None)))

        # Rip one center header along its length. The two halves exactly
        # fill the original footprint but give each aisle its own 80 mm seat.
        document.placements.remove(header)
        document.placements.extend(
            replace(header, id=f'{header.id}-half-{side}',
                    position=(x, y, z+side*width/4), dimensions=(length, height, width/2))
            for side in (-1, 1)
        )
        failures = {code: sorted(ids) for code, ok, _, _, ids in rule_checks(document, None)
                    if not ok}
        self.assertEqual(failures, {
            'lattice_shared_joist_seat': sorted(p.id for p in joists),
            'lattice_stock': sorted(f'{header.id}-half-{side}' for side in (-1, 1)),
        })

    def test_post_requires_full_actual_footprint_on_one_pad(self):
        for variant in VARIANTS:
            for axis in (0, 2):
                with self.subTest(variant=variant, axis=axis):
                    document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                    document.metadata.clear()
                    post = next(p for p in document.placements if p.role == 'post')
                    pad = next(p for p in document.placements if p.role == 'pad'
                               and p.position[::2] == post.position[::2])
                    # A 242 mm post fits exactly at 229 mm eccentricity. One
                    # more millimetre leaves 241 mm of the seat, above the old
                    # 240 mm threshold, without touching the upper framing.
                    size = list(post.dimensions)
                    size[axis] = .242
                    post.dimensions = tuple(size)
                    original = pad.position
                    for shift, expected in ((.229, {}), (.230, {'lattice_bearings': [post.id]})):
                        position = list(original)
                        position[axis] += shift
                        pad.position = tuple(position)
                        failures = {code: ids for code, ok, _, _, ids in rule_checks(document, None)
                                    if not ok}
                        self.assertEqual(failures, expected)

    def test_wider_header_overhangs_post_without_unseating_joists(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                header = min((p for p in document.placements if p.role == 'header'),
                             key=lambda p: (p.position[0], p.position[2]))
                x, _, z = header.position
                end = x - header.dimensions[0]/2
                post = next(p for p in document.placements if p.role == 'post'
                            and abs(p.position[0]-end) < 1e-6 and abs(p.position[2]-z) < 1e-6)
                px, py, pz = post.position
                post.position = (px, py, pz + .04)
                def bearings():
                    return next((ok, ids) for code, ok, _, _, ids in rule_checks(document, None)
                                if code == 'lattice_bearings')
                # The nominal 160 mm header still sits flush on the shifted post.
                self.assertEqual(bearings(), (True, []))
                length, height, _ = header.dimensions
                header.dimensions = (length, height, .18)
                # Widening produces a 10 mm overhang at one end; every other
                # bearing, including joist seating and post-to-pad contact, holds.
                self.assertEqual(bearings(), (False, [header.id]))

    def test_header_splice_requires_flush_ends_even_with_adequate_bearing(self):
        for variant in VARIANTS:
            for delta in (-.002, .002):
                with self.subTest(variant=variant, delta=delta):
                    document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                    document.metadata.clear()
                    headers = [p for p in document.placements if p.role == 'header']
                    z = min(p.position[2] for p in headers)
                    a, b = sorted((p for p in headers if p.position[2] == z),
                                  key=lambda p: p.position[0])[:2]
                    x, y, z = a.position
                    length, height, width = a.dimensions
                    if delta < 0:
                        # A wider post preserves the 120 mm minimum under the shortened end.
                        post = next(p for p in document.placements if p.role == 'post'
                                    and abs(p.position[0] - (x + length/2)) < 1e-6
                                    and p.position[2] == z)
                        post.dimensions = (.244, *post.dimensions[1:])
                    a.position = (x + delta/2, y, z)
                    a.dimensions = (length + delta, height, width)
                    checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                    self.assertEqual(checks['lattice_bearings'], (True, []))
                    self.assertEqual(checks['lattice_header_splices'], (False, sorted([a.id, b.id])))

    def test_off_size_louver_preserves_bearing_and_course_layout(self):
        for variant in VARIANTS:
            for axis in (1, 2):
                for delta in (-.001, .001):
                    with self.subTest(variant=variant, axis=axis, delta=delta):
                        document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                        document.metadata.clear()
                        louver = next(p for p in document.placements if p.role == 'louver')
                        size = list(louver.dimensions)
                        size[axis] += delta
                        louver.dimensions = tuple(size)
                        if axis == 1:
                            x, y, z = louver.position
                            # Keep the underside on the joists; change only the top face.
                            louver.position = (x, y + delta/2, z)
                        failures = {code: ids for code, ok, _, _, ids in rule_checks(document, None)
                                    if not ok}
                        self.assertEqual(failures, {'lattice_stock': [louver.id]})

    def test_wider_header_preserves_bearing_and_splices(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                header = next(p for p in document.placements if p.role == 'header')
                length, depth, width = header.dimensions
                self.assertAlmostEqual(width, .160)
                # Keep both ends and both bearing elevations fixed. The
                # wider section still fits on the 240 mm posts.
                header.dimensions = (length, depth, width + .001)
                failures = {code: ids for code, ok, _, _, ids in rule_checks(document, None)
                            if not ok}
                self.assertEqual(failures, {'lattice_stock': [header.id]})
