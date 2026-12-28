from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.roundhouse import DOOR, FLOOR, GAUGE, HEAD, PITCHES, PRODUCT, VARIANTS
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(pitch, variant, size=(30., 7., 10.)):
    return author_document(BuildRequest(product=PRODUCT, seed=41, variant=variant,
                                        width=size[0], height=size[1], depth=size[2],
                                        parameters={'pitch': pitch}))


def vertices(p):
    return np.asarray(p.parameters['vertices'])*p.dimensions+p.position


@pytest.mark.parametrize('pitch,variant', list(product(PITCHES, VARIANTS)))
def test_pitch_and_routes(pitch, variant):
    doc = build(pitch, variant)
    assert not [c for c in historic_checks(doc) if c.status != 'pass']
    axes, centres = [], []
    for bay in sorted({p.parameters['bay'] for p in doc.placements if p.role == 'rail'}):
        rails = [p for p in doc.placements if p.role == 'rail' and p.parameters['bay'] == bay]
        tracks = [vertices(p)[:, [0, 2]] for p in rails]
        across = np.diff([p.position for p in rails], axis=0)[0, [0, 2]]
        across /= np.linalg.norm(across)
        assert (tracks[1]@across).min()-(tracks[0]@across).max() == pytest.approx(GAUGE)
        axes.append(across)
        centre = np.mean([p.position for p in rails], axis=0)[[0, 2]]
        centres.append(centre)

        sill_course = [vertices(p) for p in doc.placements if p.role == 'pier'
                       and p.parameters['bay'] == bay and abs(vertices(p)[:, 1].min()-FLOOR) < 1e-7]
        projected = np.vstack(sill_course)[:, [0, 2]]@across-centre@across
        assert projected[projected > 0].min()-projected[projected < 0].max() == pytest.approx(DOOR)
        lintel = next(p for p in doc.placements if p.role == 'lintel' and p.parameters['bay'] == bay)
        assert vertices(lintel)[:, 1].min() == pytest.approx(FLOOR+HEAD)
        slate = np.vstack([vertices(p) for p in doc.placements if p.role == 'slate'
                           and p.parameters['bay'] == bay])
        radial = np.array([-across[1], across[0]])
        radial_dist = slate[:, [0, 2]]@radial
        assert bool(np.corrcoef(radial_dist, slate[:, 1])[0, 1] > 0) == (pitch == PITCHES[1])
    matrix = np.array(axes)
    rhs = np.sum(matrix*centres, axis=1)
    turntable = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    assert matrix@turntable == pytest.approx(rhs, abs=1e-6)
    assert turntable[1] < -doc.request.depth/2
    first = next(p for p in doc.placements if p.role == 'rail')
    doc.placements.remove(first)
    assert next(c for c in historic_checks(doc) if c.code.endswith('service_roads')).status == 'fail'


def test_envelope_and_growth():
    counts = []
    for size in ((25., 6.4, 12.), (26.001, 6.4, 12.), (49., 9., 8.)):
        doc = build(PITCHES[1], VARIANTS[0], size)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        counts.append(sum(p.role == 'rail' for p in doc.placements))
        assert not [c for c in historic_checks(doc) if c.status != 'pass']
    assert counts[0] == counts[1] < counts[2]


def test_seeded_roll():
    request = roll_request(PRODUCT, 41)
    assert request == roll_request(PRODUCT, 41)
    first = author_document(request)
    assert first.placements == author_document(request).placements
    other = author_document(replace(request, seed=42))
    assert first.placements != other.placements
