from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.castellum import (Castellum, PRODUCT, SIZE, VARIANTS,
                                         build_document, rule_checks)
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                seed=23, detail='concept', variant=VARIANTS[width == 12]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth), abs=1e-5)
    rules = result.document.metadata['castellum_rules']
    assert rules['inlet_sill'] > rules['outlet_sill']
    assert len(rules['outlets']) == 3
    assert sum(p.role == 'race_bed' for p in result.document.placements) == 4


def test_replay_damage_and_export(tmp_path):
    result = build(BuildRequest(product=PRODUCT, width=7.6, height=2.65, depth=12.8, seed=23))
    doc = result.document
    assert result.quality.status == 'pass'
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    assert Castellum(doc.request).layout() != Castellum(replace(doc.request, seed=0)).layout()
    _, front, _, _, _, outlets = Castellum(doc.request).layout()
    lintel = next(p for p in doc.placements if p.role == 'lintel')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != lintel.id] + [
        replace(lintel, id='plug', position=(outlets[1], .66, front-.24)),
        replace(lintel, id='basin-obstruction', position=(0, .66, 0))])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'castellum_lintels', 'castellum_open_races', 'castellum_open_basin'}
    path = export_mesh_artifact(result.scene, tmp_path / 'castellum.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((7.6, 2.65, 12.8), abs=1e-5)
