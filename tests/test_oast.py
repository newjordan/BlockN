from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.oast import Oast, PRODUCT, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_oast_envelope(width, height, depth):
    request = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                           seed=19, variant=VARIANTS[width > 5])
    doc = build_document(request)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    for axis, size in enumerate((width, height, depth)):
        lo = min(p.position[axis] - p.dimensions[axis]/2 for p in doc.placements)
        hi = max(p.position[axis] + p.dimensions[axis]/2 for p in doc.placements)
        assert hi - lo == pytest.approx(size, abs=1e-5)
    if max(width, depth) > 5:
        assert Oast(request).layout()[-1] > Oast(replace(request, width=5, depth=5)).layout()[-1]


def test_oast_replay_damage_and_export(tmp_path):
    result = build(BuildRequest(product=PRODUCT, seed=17, variant=VARIANTS[1]))
    assert result.quality.status == 'pass'
    doc = result.document
    assert doc.fingerprint() == build_document(doc.request).fingerprint()
    assert Oast(doc.request).layout() != Oast(replace(doc.request, seed=12)).layout()
    assert {p.substance for p in doc.placements if p.role == 'tile'} == {'slate'}
    rafter = next(p for p in doc.placements if p.role == 'rafter')
    _, _, neck, _ = Oast(doc.request).layout()
    blocker = replace(rafter, id='blocked-exhaust', position=(0, neck+.14, 0))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != rafter.id] + [blocker])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {'open_exhaust'}
    missing = replace(damaged, placements=damaged.placements[:-1])
    assert {code for code, ok, *_ in rule_checks(missing, None) if not ok} == {'radial_roof_frame'}
    path = export_mesh_artifact(result.scene, tmp_path / 'oast.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((6, 8.5, 6), abs=1e-5)
