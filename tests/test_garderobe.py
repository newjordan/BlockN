from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.garderobe import Garderobe, PRODUCT, PROFILES, SIZE, rule_checks
from core.architecture.historic import roll_request


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'corbel-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_grammar_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'corbel-profile': 'three-offsets'})
    arch = Garderobe(req)
    doc = arch.compose()
    assert doc.fingerprint() == Garderobe(req).compose().fingerprint()
    assert arch.layout()[0] != Garderobe(replace(req, seed=24)).layout()[0]
    assert arch.layout()[1] == 3
    four = Garderobe(replace(req, parameters={'corbel-profile': 'four-offsets'})).compose()
    assert sum(p.role == 'corbel' for p in four.placements) == 8
    taller = Garderobe(replace(req, height=8.2)).compose()
    assert sum(p.role == 'host_wall' for p in taller.placements) > sum(p.role == 'host_wall' for p in doc.placements)
    assert describe_product(PRODUCT)['architect_id'] == 'garderobe'
    assert roll_request(PRODUCT, 41) == roll_request(PRODUCT, 41)

    corbel = next(p for p in doc.placements if p.role == 'corbel')
    missing = replace(doc, placements=[p for p in doc.placements if p.id != corbel.id])
    assert {code for code, ok, *_ in rule_checks(missing, None) if not ok} == {'garderobe_fitted_members'}
    floor = arch.h-2.58
    for y, z in ((floor-.4, -arch.d/2+.53), (floor+1, 0), (floor+1.4, -arch.d/2+.15)):
        plug = replace(corbel, id='plug', role='obstruction', dimensions=(.1, .1, .1), position=(0, y, z))
        blocked = replace(doc, placements=[*doc.placements, plug])
        assert {code for code, ok, *_ in rule_checks(blocked, None) if not ok} == {'garderobe_openings'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'red-sandstone', '--param', 'corbel-profile=four-offsets',
                          '--bundle', str(tmp_path/'garderobe'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert not run.stderr
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((4.2, 5.6, 3.8), abs=1e-5)
