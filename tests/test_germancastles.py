import pytest

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA, EIFEL, SWABIA


@pytest.mark.parametrize('product,turrets,signature', [
    (BAVARIA, 3, 'gate'), (EIFEL, 5, 'framing'), (SWABIA, 11, 'curtain'),
])
def test_castle_studies(product, turrets, signature):
    result = build(BuildRequest(product=product, seed=41, parameters={'roofline': 'dormered-ridge'}))
    assert result.quality.status == 'pass'
    parts = result.document.placements
    assert any(p.role == 'casement' and p.substance == 'oak' for p in parts)
    assert any(p.role == 'light' and p.parameters.get('casement_id') for p in parts)
    assert any(c.code == 'germancastles.window_fit' and c.status == 'pass' for c in result.quality.checks)
    assert sum(p.role == 'pinnacle' for p in parts) == turrets
    assert any(p.role == signature for p in parts)

    if product == BAVARIA:
        # The stair towers flank the bent Palas; the square watchtower is across
        # the ward, not a third corner turret on the same building.
        tips = sorted((p.position[1]+p.dimensions[1]/2, p.position[0], p.position[2])
                      for p in parts if p.role == 'pinnacle')
        assert [t[0] for t in tips] == pytest.approx([62.8, 71, 90])
        assert tips[0][1] > 30 and tips[1][1] < -40 and tips[2][1] < -40
        assert tips[1][2] > 0 > tips[2][2]
        assert min(p.position[0] for p in parts if p.role=='gate') > 55
