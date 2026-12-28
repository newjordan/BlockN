from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.triforium import PRODUCT, PROFILES, SIZE, Triforium, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'arch-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_grammar():
    req = BuildRequest(product=PRODUCT, seed=23)
    gallery = Triforium(req)
    doc = gallery.compose()
    assert doc.fingerprint() == Triforium(req).compose().fingerprint()
    assert gallery.layout()[1] != Triforium(replace(req, seed=24)).layout()[1]
    assert len(Triforium(replace(req, width=14)).layout()[0]) > len(gallery.layout()[0])
    assert gallery.layout() == Triforium(replace(req, depth=3.1, height=5)).layout()
    assert Triforium(replace(req, parameters={'arch-profile': 'lancet'})).layout()[2] > gallery.layout()[2]
    assert describe_product(PRODUCT)['architect_id'] == 'triforium'
    assert roll_request(PRODUCT, 41) == roll_request(PRODUCT, 41)
    stone = next(p for p in doc.placements if p.role == 'voussoir')
    missing = replace(doc, placements=[p for p in doc.placements if p.id != stone.id])
    assert {code for code, ok, *_ in rule_checks(missing, None) if not ok} == {'triforium_complete_bond'}
    for z in (-1, 0):
        obstruction = replace(stone, id='plug', role='obstruction', position=(gallery.layout()[0][0], 1, z))
        blocked = replace(doc, placements=[*doc.placements, obstruction])
        assert {code for code, ok, *_ in rule_checks(blocked, None) if not ok} == {'triforium_open_gallery'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'red-sandstone', '--param', 'arch-profile=lancet',
                          '--bundle', str(tmp_path/'triforium'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert not run.stderr
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((8.4, 3.8, 2.2), abs=1e-5)
