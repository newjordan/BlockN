import math
import unittest

from core.architecture import BuildRequest, build
from core.architecture.boardwalk import (DECK_GAP, MAX_BOARD, PRODUCT, VARIANTS,
                                         build_document, rule_checks)
from core.architecture.historic import roll_request


class BoardwalkTests(unittest.TestCase):
    def test_deck_board_count_at_stock_width_boundary(self):
        # Seed 2 keeps four bays; each fits exactly fifteen stock boards
        # at the nominal threshold, including the drainage allowance.
        boundary = .50 + 4 * 15 * (MAX_BOARD + DECK_GAP)
        for variant in VARIANTS:
            for width, count in ((boundary - .001, 15),
                                 (math.nextafter(boundary, 0), 15),
                                 (boundary, 15),
                                 (math.nextafter(boundary, math.inf), 15),
                                 (boundary + .001, 16)):
                with self.subTest(variant=variant, width=width):
                    doc = build_document(BuildRequest(product=PRODUCT, variant=variant,
                                                      width=width, seed=2))
                    doc.metadata.clear()
                    rows = sorted({p.position[0] for p in doc.placements if p.role == 'cap'})
                    self.assertEqual(len(rows), 5)
                    boards = [p for p in doc.placements if p.role == 'board']
                    for a, b in zip(rows, rows[1:]):
                        bay = [p for p in boards if a < p.position[0] < b]
                        self.assertEqual(len(bay), count)
                        for board in bay:
                            self.assertAlmostEqual(board.dimensions[0], (b-a)/count-DECK_GAP)
                    self.assertEqual([code for code, ok, _, _, _ in rule_checks(doc, None)
                                      if not ok], [])

    def test_seeded_variants_and_size_limits(self):
        for variant in VARIANTS:
            requests = [roll_request(PRODUCT, seed, variant=variant) for seed in range(5)]
            requests.extend(BuildRequest(product=PRODUCT, variant=variant, width=w, height=h, depth=d)
                            for w, h, d in ((6, 1, 1.2), (18, 2.4, 3.6)))
            for req in requests:
                with self.subTest(variant=variant, request=req.to_dict()):
                    result = build(req)
                    self.assertEqual(result.quality.status, 'pass',
                                     [c.code for c in result.quality.checks if c.status == 'fail'])
                    self.assertTrue(all(b.mesh.is_watertight for b in result.scene.blocks))

    def test_missing_central_stringer_fails_with_outer_bearings_intact(self):
        document = build(BuildRequest(product=PRODUCT, variant='wide-deck')).document
        document.metadata.clear()
        stringer = next(p for p in document.placements if p.role == 'stringer' and p.position[2] == 0.)
        document.placements.remove(stringer)
        checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
        self.assertTrue(checks['boardwalk_stock'][0])
        expected = [p.id for p in document.placements if p.role == 'board'
                    and abs(p.position[0]-stringer.position[0]) < stringer.dimensions[0]/2]
        self.assertTrue(expected)
        self.assertEqual(checks['boardwalk_bearings'], (False, expected))

    def test_missing_center_post_fails_crosshead_row_support_only(self):
        document = build(BuildRequest(product=PRODUCT, variant='wide-deck')).document
        document.metadata.clear()
        crossheads = sorted((p for p in document.placements if p.role == 'cap'),
                            key=lambda p: p.position[0])
        cap = crossheads[1]
        post = next(p for p in document.placements if p.role == 'post'
                    and p.position[0] == cap.position[0] and p.position[2] == 0.)
        document.placements.remove(post)
        checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
        self.assertEqual(checks.pop('boardwalk_crosshead_rows'), (False, [cap.id]))
        self.assertTrue(all(ok for ok, _ in checks.values()), checks)

    def test_crosshead_requires_full_post_seat(self):
        for variant in VARIANTS:
            document = build(BuildRequest(product=PRODUCT, variant=variant)).document
            document.metadata.clear()
            cap = sorted((p for p in document.placements if p.role == 'cap'),
                         key=lambda p: p.position[0])[1]
            post = min((p for p in document.placements if p.role == 'post'
                        and p.position[0] == cap.position[0]), key=lambda p: p.position[2])
            x, y, z = post.position
            # A 300 mm cap fully covers a 200 mm post up to a 50 mm offset.
            for shift, ok in ((-.051, False), (-.050, True), (.050, True), (.051, False)):
                with self.subTest(variant=variant, shift=shift):
                    post.position = (x + shift, y, z)
                    checks = {code: (passed, ids) for code, passed, _, _, ids
                              in rule_checks(document, None)}
                    expected = (ok, [] if ok else [cap.id])
                    self.assertEqual(checks.pop('boardwalk_bearings'), expected)
                    self.assertEqual(checks.pop('boardwalk_crosshead_rows'), expected)
                    self.assertTrue(all(passed for passed, _ in checks.values()), checks)

    def test_shifted_board_fails_spacing_without_losing_bearing(self):
        for variant in VARIANTS:
            document = build(BuildRequest(product=PRODUCT, variant=variant)).document
            document.metadata.clear()
            boards = sorted((p for p in document.placements if p.role == 'board'),
                            key=lambda p: p.position[0])
            left, board, right = boards[1:4]
            x, y, z = board.position
            for shift in (.004, .008):
                with self.subTest(variant=variant, shift=shift):
                    # One joint widens; the other narrows (or overlaps).
                    board.position = (x + shift, y, z)
                    checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                    self.assertEqual(checks['boardwalk_bearings'], (True, []))
                    ok, ids = checks['boardwalk_deck_gaps']
                    self.assertFalse(ok)
                    self.assertCountEqual(ids, [left.id, board.id, right.id])

    def test_stringer_splice_gap_with_both_ends_still_seated(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                cap = sorted((p for p in document.placements if p.role == 'cap'),
                             key=lambda p: p.position[0])[1]
                row = min(p.position[2] for p in document.placements if p.role == 'stringer')
                left, right = sorted((p for p in document.placements
                                      if p.role == 'stringer' and p.position[2] == row),
                                     key=lambda p: p.position[0])[:2]

                def checks():
                    return {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}

                # Give the splice 5 mm of extra seat on each side so it can
                # open without falling below the required 150 mm bearing.
                length, height, width = cap.dimensions
                cap.dimensions = (length + .010, height, width)
                baseline = checks()
                self.assertTrue(all(ok for ok, _ in baseline.values()), baseline)

                # Trim only the end at the splice, within the 3 mm setback
                # of the deck board, so all deck boards remain fully seated.
                x, y, z = left.position
                length, height, width = left.dimensions
                left.position = (x - .001, y, z)
                left.dimensions = (length - .002, height, width)
                mutated = checks()
                ok, ids = mutated.pop('boardwalk_splices')
                self.assertFalse(ok)
                self.assertCountEqual(ids, [left.id, right.id])
                self.assertTrue(all(ok for ok, _ in mutated.values()), mutated)

    def test_thin_board_fails_stock_without_losing_seat_or_spacing(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant)).document
                document.metadata.clear()
                board = next(p for p in document.placements if p.role == 'board')
                x, y, z = board.position
                length, height, width = board.dimensions
                # Lower only the top face; keep the underside and plan fixed.
                board.position = (x, y - .0005, z)
                board.dimensions = (length, height - .001, width)
                checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                self.assertEqual(checks.pop('boardwalk_stock'), (False, [board.id]))
                self.assertTrue(all(ok for ok, _ in checks.values()), checks)

    def test_board_width_limit_with_bearing_and_gaps_unchanged(self):
        from core.architecture.boardwalk import MAX_BOARD

        for variant in VARIANTS:
            document = build(BuildRequest(product=PRODUCT, variant=variant)).document
            document.metadata.clear()
            boards = sorted((p for p in document.placements if p.role == 'board'),
                            key=lambda p: p.position[0])
            # The first two boards share a bay. Move their joint without
            # changing its gap or either outer edge of the pair.
            first, second = boards[:2]
            x1, y1, z1 = first.position
            x2, y2, z2 = second.position
            w1, h1, d1 = first.dimensions
            w2, h2, d2 = second.dimensions
            for width, ok in ((MAX_BOARD, True), (MAX_BOARD + .001, False)):
                with self.subTest(variant=variant, width=width):
                    shift = width - w1
                    first.position = (x1 + shift/2, y1, z1)
                    first.dimensions = (width, h1, d1)
                    second.position = (x2 + shift/2, y2, z2)
                    second.dimensions = (w2 - shift, h2, d2)
                    checks = {code: (passed, ids) for code, passed, _, _, ids
                              in rule_checks(document, None)}
                    self.assertEqual(checks.pop('boardwalk_stock'),
                                     (ok, [] if ok else [first.id]))
                    self.assertEqual(checks.pop('boardwalk_board_module'),
                                     (False, [first.id, second.id]))
                    self.assertTrue(all(passed for passed, _ in checks.values()), checks)

    def test_shared_joint_stays_under_stock_limit_but_breaks_bay_module(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                document = build(BuildRequest(product=PRODUCT, variant=variant, width=6)).document
                document.metadata.clear()
                first, second = sorted((p for p in document.placements if p.role == 'board'),
                                       key=lambda p: p.position[0])[:2]
                baseline = list(rule_checks(document, None))
                self.assertTrue(all(ok for _, ok, _, _, _ in baseline), baseline)
                # Move both faces of the joint together; keep the outer
                # edges, 6 mm gap, and board undersides unchanged.
                for board, delta in ((first, .001), (second, -.001)):
                    x, y, z = board.position
                    w, h, d = board.dimensions
                    board.position = (x+.0005, y, z)
                    board.dimensions = (w+delta, h, d)
                checks = {code: (ok, ids) for code, ok, _, _, ids in rule_checks(document, None)}
                self.assertEqual(checks.pop('boardwalk_board_module'), (False, [first.id, second.id]))
                self.assertTrue(all(ok for ok, _ in checks.values()), checks)
