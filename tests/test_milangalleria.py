from collections import Counter
from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.milangalleria import FRAMES, PRODUCT, VARIANTS, rule_checks
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def galleria(frame=FRAMES[0], finish=VARIANTS[0], seed=41, **size):
    return author_document(BuildRequest(product=PRODUCT, parameters={'frame': frame},
                                        variant=finish, seed=seed, **size))


@pytest.mark.parametrize('frame,finish', list(product(FRAMES, VARIANTS)))
def test_finish_and_frame_are_independent(frame, finish):
    doc = galleria(frame, finish)
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((14, 13, 28))
    assert all(c.status == 'pass' for c in historic_checks(doc))
    assert any(p.role == 'tie' for p in doc.placements) == (frame == FRAMES[1])
    pane = next(p for p in doc.placements if p.role == 'glazing')
    assert pane.substance == 'window-glass'
    assert pane.material == ((161, 212, 198, 105) if finish == VARIANTS[0] else (170, 202, 228, 105))


def test_scale_and_seed():
    counts = []
    for size in ((10, 10, 16), (22, 19, 68)):
        doc = galleria(FRAMES[1], width=size[0], height=size[1], depth=size[2])
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        assert all(c.status == 'pass' for c in historic_checks(doc))
        assert min(p.position[1]-p.dimensions[1]/2 for p in doc.placements
                   if p.role == 'lintel')-.14 == pytest.approx(3.36)
        counts.append(Counter(p.role for p in doc.placements))
    assert all(counts[1][r] > counts[0][r] for r in ('pier', 'frieze', 'rib', 'glazing', 'tie'))
    assert roll_request(PRODUCT, 19) == roll_request(PRODUCT, 19)
    assert galleria(seed=19).placements == galleria(seed=19).placements
    assert galleria(seed=19).placements != galleria(seed=20).placements


def test_checks_detect_intrusion_and_missing_glass():
    doc = galleria()
    pier = next(p for p in doc.placements if p.role == 'pier')
    pier.position = (0., *pier.position[1:])
    doc.placements.remove(next(p for p in doc.placements if p.role == 'glazing'))
    results = {row[0]: row for row in rule_checks(doc, None)}
    assert not results['open_passage'][1] and pier.id in results['open_passage'][-1]
    assert not results['glazing_layout'][1]
