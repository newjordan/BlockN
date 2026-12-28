from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.bellframe import PEALS, PRODUCT, SIZE, BellFrame, rule_checks


@pytest.mark.parametrize('w,h,d,peal', list(product(*SIZE.values(), PEALS)))
def test_envelope(w, h, d, peal):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'peal-layout': peal}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_bay_growth_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'peal-layout': 'graded-peal'})
    model = BellFrame(request)
    document = model.compose()
    frames, axle, radii = model.layout()
    assert document.fingerprint() == BellFrame(request).compose().fingerprint()
    assert radii != BellFrame(replace(request, seed=24)).layout()[2]
    assert len(BellFrame(replace(request, width=8.4)).layout()[2]) > len(radii)
    assert BellFrame(replace(request, height=4.8)).layout()[2] == radii
    assert all(a > b for a, b in zip(radii, radii[1:]))
    assert len(set(BellFrame(replace(request, parameters={'peal-layout': 'even-peal'})).layout()[2])) == 1

    def failures(placements):
        return {code for code, ok, *_ in rule_checks(replace(document, placements=placements), None) if not ok}

    for role, code in (('bearing', 'bellframe_trestles'), ('journal', 'bellframe_hangings')):
        part = next(p for p in document.placements if p.role == role)
        assert failures([p for p in document.placements if p != part]) == {code}
    bell = next(p for p in document.placements if p.role == 'bell')
    moved = replace(bell, position=(frames[0], *bell.position[1:]))
    assert failures([moved if p == bell else p for p in document.placements]) == {'bellframe_static_clearance'}
    # The lip is an annulus, not a disk covering the casting's mouth.
    vertices = trimesh.Trimesh(vertices=bell.parameters['vertices'],
                              faces=bell.parameters['faces'], process=False)
    assert vertices.is_watertight
    assert vertices.volume > 0
    lip = vertices.vertices[vertices.vertices[:, 1] < vertices.bounds[0, 1]+1e-6]
    assert (lip[:, 0]**2+lip[:, 2]**2).min() == pytest.approx((.82/2)**2)


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'sandstone-and-dark-oak', '--param', 'peal-layout=graded-peal',
                          '--bundle', str(tmp_path/'bell-frame'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((5.8, 3.6, 3.2), abs=1e-5)
