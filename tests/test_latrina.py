from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.latrina import (
    Latrina, PRODUCT, SIZE, VARIANTS, build_document, rule_checks, seat_slab,
)


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_latrina_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                detail='concept', variant=VARIANTS[int(w == 8)]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d))


def test_latrina_replay_growth_damage_and_glb(tmp_path):
    request = BuildRequest(product=PRODUCT, width=5.5, height=2.9, depth=7.4,
                           seed=23, variant=VARIANTS[1])
    result = build(request)
    assert result.quality.status == 'pass'
    doc = result.document
    assert doc.fingerprint() == build_document(doc.request).fingerprint()
    centers, seats = Latrina(request).layout()
    assert Latrina(replace(request, depth=12)).layout()[0] == centers
    assert len(Latrina(replace(request, depth=12)).layout()[1]) > len(seats)
    assert any(Latrina(replace(request, seed=seed)).layout()[1] != seats for seed in range(8))
    mesh = seat_slab(centers[0], *seats[0])
    assert mesh.is_volume and mesh.euler_number == 0  # watertight slab with one through-hole
    removed = next(p for p in doc.placements if p.role == 'seat')
    assert removed.substance == 'sandstone'
    brick = next(p for p in doc.placements if p.role == 'wall')
    plugs = [replace(brick, id='drain-plug', position=(centers[0], .43, request.depth/2-.12)),
             replace(brick, id='aisle-plug', position=(0, .55, 0))]
    damaged = replace(doc, placements=[p for p in doc.placements if p != removed]+plugs)
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'latrina_seats', 'latrina_drains', 'latrina_aisle'}
    path = export_mesh_artifact(result.scene, tmp_path/'latrina.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((5.5,2.9,7.4), abs=1e-5)
