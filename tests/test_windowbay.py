from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.windowbay import PRODUCT, PROFILES, SIZE, WindowBay, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES))
                         + [(4.2, 3.4, 1.85, p) for p in PROFILES])
def test_envelope(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'reveal-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_grammar():
    req = BuildRequest(product=PRODUCT, seed=23)
    gallery = WindowBay(req)
    doc = gallery.compose()
    assert doc.fingerprint() == WindowBay(req).compose().fingerprint()
    assert gallery.layout()[0] != WindowBay(replace(req, seed=24)).layout()[0]
    larger = WindowBay(replace(req, width=6.2, depth=2.65, height=4.8))
    assert gallery.layout() == larger.layout()
    assert len(larger.compose().placements) > len(doc.placements)
    assert WindowBay(replace(req, parameters={'reveal-profile': 'wide-splay'})).layout()[1] > gallery.layout()[1]
    assert describe_product(PRODUCT)['architect_id'] == 'windowbay'
    assert roll_request(PRODUCT, 41) == roll_request(PRODUCT, 41)
    bench = next(p for p in doc.placements if p.role == 'bench')
    assert bench.block_type == 'MESH'
    missing = replace(doc, placements=[p for p in doc.placements if p.id != bench.id])
    assert {code for code, ok, *_ in rule_checks(missing, None) if not ok} == {'windowbay_fitted_members'}
    for y, z in ((1.6, -.8), (.5, .8)):
        obstruction = replace(bench, id='plug', role='obstruction', position=(0, y, z))
        blocked = replace(doc, placements=[*doc.placements, obstruction])
        assert {code for code, ok, *_ in rule_checks(blocked, None) if not ok} == {'windowbay_open_light'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'red-sandstone', '--param', 'reveal-profile=wide-splay',
                          '--bundle', str(tmp_path/'windowbay'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert not run.stderr
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((4.2, 3.4, 1.85), abs=1e-5)
