from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.icehouse import WELLS, PRODUCT, SIZE, Icehouse, rule_checks


@pytest.mark.parametrize('w,h,d,well', list(product(*SIZE.values(), WELLS)))
def test_envelope(w, h, d, well):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'well-profile': well}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d), abs=1e-5)


def test_grammar():
    req = BuildRequest(product=PRODUCT, seed=23, width=5, depth=11,
                       parameters={'well-profile': WELLS[0]})
    model = Icehouse(req)
    doc = model.compose()
    assert doc.fingerprint() == Icehouse(req).compose().fingerprint()
    assert model.layout()[0] != Icehouse(replace(req, seed=24)).layout()[0]
    tapered = Icehouse(replace(req, parameters={'well-profile': WELLS[1]}))
    assert tapered.layout()[4] < model.layout()[4] == model.layout()[0]
    larger = Icehouse(replace(req, width=9)).compose()
    rings = lambda d: {p.parameters['ring_index'] for p in d.placements if p.role == 'corbel'}
    assert len(rings(larger)) > len(rings(doc))
    assert describe_product(PRODUCT)['architect_id'] == 'icehouse'
    assert roll_request(PRODUCT, 37) == roll_request(PRODUCT, 37)
    cap = next(p for p in doc.placements if p.role == 'coping')
    edited = replace(doc, placements=[p for p in doc.placements if p.id != cap.id])
    assert {c for c, ok, *_ in rule_checks(edited, None) if not ok} == {'icehouse_cap'}
    plug = replace(cap, id='plug', role='obstruction', position=(0, model.layout()[2]+1, 5.2))
    edited = replace(doc, placements=[*doc.placements, plug])
    assert {c for c, ok, *_ in rule_checks(edited, None) if not ok} == {'icehouse_entry'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'buff-brick-and-sandstone', '--param', 'well-profile=tapered-well',
                          '--bundle', str(tmp_path/'icehouse'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert not run.stderr
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((6.4,6.2,7.8), abs=1e-5)
