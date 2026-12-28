from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.prostyle import FRONTS, PRODUCT, SIZE, Prostyle, rule_checks


@pytest.mark.parametrize('w,h,d,order', list(product(*SIZE.values(), FRONTS)))
def test_envelope(w, h, d, order):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'front-order': order}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    assert sum(p.role == 'shaft' and p.parameters['course'] == 0
               for p in result.document.placements) == (4 if order == FRONTS[0] else 6)


def test_grammar_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'front-order': 'hexastyle'})
    doc = Prostyle(req).compose()
    assert doc.fingerprint() == Prostyle(req).compose().fingerprint()
    assert len({Prostyle(replace(req, seed=i)).layout()[3] for i in range(8)}) > 1
    assert describe_product(PRODUCT)['architect_id'] == 'prostyle'
    assert roll_request(PRODUCT, 12) == roll_request(PRODUCT, 12)
    for role, field, size in [('tile', 'width', 10.8), ('shaft', 'height', 8.4), ('rafter', 'depth', 14)]:
        expanded = Prostyle(replace(req, **{field: size})).compose()
        assert sum(p.role == role for p in expanded.placements) > sum(p.role == role for p in doc.placements)
    shaft = next(p for p in doc.placements if p.role == 'shaft')
    plug = replace(shaft, id='plug', role='cella', position=(0, 1.7, -2.8), dimensions=(.4, 1, .4))
    for placements, code in (([p for p in doc.placements if p != shaft], 'prostyle_order'),
                             ([*doc.placements, plug], 'prostyle_axis')):
        assert {c for c, ok, *_ in rule_checks(replace(doc, placements=placements), None) if not ok} == {code}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'marble-and-clay', '--param', 'front-order=hexastyle',
                          '--bundle', str(tmp_path/'temple'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((8, 6.8, 10), abs=1e-5)
