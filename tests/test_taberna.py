from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.historic import roll_request
from core.architecture.io import export_mesh_artifact
from core.architecture.taberna import FLOOR, PRODUCT, SIZE, VARIANTS, Taberna, build_document, rule_checks


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                seed=23, detail='concept', variant=VARIANTS[depth == 9]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth), abs=1e-5)
    assert result.document.metadata['taberna_rules']['shops'] == (2 if width == 7 else 9)


def test_replay_damage_and_export(tmp_path):
    result = build(BuildRequest(product=PRODUCT, width=10.2, height=4.8, depth=5.6, seed=23))
    doc = result.document
    assert result.quality.status == 'pass'
    assert doc.fingerprint() == build_document(doc.request).fingerprint()
    assert Taberna(doc.request).levels() != Taberna(replace(doc.request, seed=2)).levels()
    assert all(Taberna(roll_request(PRODUCT, seed)).layout() for seed in range(20))
    a, b = Taberna(doc.request).layout()[0]
    joist = next(p for p in doc.placements if p.role == 'joist')
    plug = replace(joist, id='plug', role='masonry', position=((a+b)/2, FLOOR+.5, -2.6),
                   dimensions=(.2,.2,.2))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != joist.id] + [plug])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'taberna_members', 'taberna_open_fronts'}
    path = export_mesh_artifact(result.scene, tmp_path / 'taberna.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((10.2, 4.8, 5.6), abs=1e-5)
