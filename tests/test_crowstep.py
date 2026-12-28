from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.crowstep import Crowstep, PRODUCT, SIZE, rule_checks


@pytest.mark.parametrize('w,h,d,rhythm', list(product(*SIZE.values(), ('broad', 'fine'))))
def test_gable_envelope(w, h, d, rhythm):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'step-rhythm': rhythm}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_steps_and_clearance():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'step-rhythm': 'fine'})
    arch = Crowstep(req)
    count, eaves, lights = arch.layout()
    assert Crowstep(replace(req, width=12)).layout()[0] > count
    assert Crowstep(replace(req, parameters={'step-rhythm': 'broad'})).layout()[0] < count
    assert len({len(Crowstep(replace(req, seed=i, width=9)).layout()[2]) for i in range(16)}) > 1
    doc = arch.compose()
    assert doc.fingerprint() == Crowstep(req).compose().fingerprint()
    caps = [p for p in doc.placements if p.role == 'coping']
    assert len(caps) == 2*count+1
    for i in range(count):
        left, right = [p for p in caps if p.parameters['tier'] == i]
        assert left.position == pytest.approx((-right.position[0], *right.position[1:]))
        assert left.position[1] == pytest.approx(eaves+(i+1)*(arch.h-eaves)/(count+1)-.13/2)
    plug = replace(caps[0], id='plug', role='brickwork',
                   position=(lights[0][0], eaves-1.5, 0), dimensions=(.2, .2, .2))
    for placements, code in (([p for p in doc.placements if p != caps[0]], 'crowstep_caps'),
                             ([*doc.placements, plug], 'clear_gable_lights')):
        assert {c for c, ok, *_ in rule_checks(replace(doc, placements=placements), None) if not ok} == {code}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'buff-brick-and-sandstone', '--param', 'step-rhythm=fine',
                          '--bundle', str(tmp_path/'gable'),
                          '--json-summary'], capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((7.2, 8.4, .68), abs=1e-5)
