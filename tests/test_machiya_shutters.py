from dataclasses import replace

import pytest

from core.architecture import BuildRequest, build
from core.architecture.machiya import PRODUCT, SHUTTERS, build_document, rule_checks


@pytest.mark.parametrize('state,width', [('open', 4.8), ('closed', 8)])
def test_shopfront(state, width):
    result = build(BuildRequest(product=PRODUCT, width=width, parameters={'shutters': state}))
    assert result.quality.status == 'pass', result.quality
    parts = result.document.placements
    assert any(p.role == 'shutter' for p in parts) == (state == 'closed')


@pytest.mark.parametrize('role', SHUTTERS)
def test_lost_or_unseated(role):
    doc = build_document(BuildRequest(product=PRODUCT, parameters={'shutters': 'closed'}))
    part = next(p for p in doc.placements if p.role == role)
    x, y, z = part.position
    rest = [p for p in doc.placements if p != part]
    for parts in (rest, rest+[replace(part, position=(x,y+.15,z))]):
        checks = rule_checks(replace(doc, placements=parts), None)
        assert any(code == 'shutter_frame' and not ok for code, ok, *_ in checks)
