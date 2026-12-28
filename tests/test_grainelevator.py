from itertools import product

import pytest

from core.architecture.grainelevator import DOOR, DRIVES, HEAD, PRODUCT, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


@pytest.mark.parametrize('drive,finish', list(product(DRIVES, VARIANTS)))
def test_receiving_layout_and_finish(drive, finish):
    doc = author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish,
                                       parameters={'receiving-drive': drive}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((10, 17, 14))
    assert not [c for c in historic_checks(doc) if c.status != 'pass']
    west = [p for p in doc.placements if p.parameters.get('receiving') == 'west']
    low = [p for p in west if p.position[1] < .16+HEAD]
    gaps = sorted((p.position[2]-p.dimensions[2]/2, p.position[2]+p.dimensions[2]/2) for p in low)
    assert max(b[0]-a[1] for a, b in zip(gaps, gaps[1:])) == pytest.approx(DOOR)
    assert max(p.position[1]+p.dimensions[1]/2 for p in low) == pytest.approx(.16+HEAD)


def test_scaling_and_seed():
    counts = []
    for width, height, depth in ((8, 14, 11), (13, 23, 19)):
        doc = author_document(BuildRequest(product=PRODUCT, seed=92, width=width, height=height, depth=depth))
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx((width, height, depth))
        assert not [c for c in historic_checks(doc) if c.status != 'pass']
        counts.append(sum(p.role == 'rafter' for p in doc.placements))
    assert counts[1] > counts[0]
    assert roll_request(PRODUCT, 92) == roll_request(PRODUCT, 92)
