from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.lavabo import BOWLS, PRODUCT, SIZE, Lavabo, rule_checks


@pytest.mark.parametrize('w,h,d,bowl', list(product(*SIZE.values(), BOWLS)))
def test_envelope(w, h, d, bowl):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'bowl-plan': bowl}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d), abs=1e-5)


def test_grammar():
    req = BuildRequest(product=PRODUCT, seed=23, width=4.6, depth=4.6)
    model = Lavabo(req)
    doc = model.compose()
    assert doc.fingerprint() == model.__class__(req).compose().fingerprint()
    assert model.layout()[2] != Lavabo(replace(req, seed=24)).layout()[2]
    assert model.layout() == Lavabo(replace(req, depth=8)).layout()
    larger = Lavabo(replace(req, width=8, depth=8)).compose()
    for role in ('tile', 'rafter', 'flag'):
        assert sum(p.role == role for p in larger.placements) > sum(p.role == role for p in doc.placements)
    assert describe_product(PRODUCT)['architect_id'] == 'lavabo'
    assert roll_request(PRODUCT, 37) == roll_request(PRODUCT, 37)
    for role, code in (('knee','lavabo_frame'), ('bowl','lavabo_bowl')):
        piece = next(p for p in doc.placements if p.role == role)
        edited = replace(doc, placements=[p for p in doc.placements if p.id != piece.id])
        assert {c for c, ok, *_ in rule_checks(edited, None) if not ok} == {code}
    plug = replace(piece, id='plug', role='obstruction', position=(1.3, .9, 0))
    edited = replace(doc, placements=[*doc.placements, plug])
    assert {c for c, ok, *_ in rule_checks(edited, None) if not ok} == {'lavabo_access'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'sandstone-and-clay', '--param', 'bowl-plan=twelve-sided',
                          '--bundle', str(tmp_path/'lavabo'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert not run.stderr
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((5.6,4.8,6.2), abs=1e-5)
