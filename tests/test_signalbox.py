from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.historic import extent
from core.architecture.members import oversized
from core.architecture.signalbox import (
    GOING, LEVEL, PRODUCT, PROFILES, RISERS, SIZE, VARIANTS, SignalBox, rule_checks,
)


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope_and_regular_stair(w, h, d, profile):
    box = SignalBox(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                 seed=37, parameters={'stair': profile}))
    doc = box.compose()
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((w,h,d))
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    sign = 1 if profile == 'left-hand' else -1
    treads = sorted((p for p in doc.placements if p.role == 'tread'), key=lambda p: sign*p.position[0])
    assert len(treads) == RISERS-1
    landing, = [p for p in doc.placements if p.role == 'landing']
    assert [p.position[1]+p.dimensions[1]/2 for p in [*treads, landing]] == pytest.approx(
        [LEVEL*i/RISERS for i in range(1,RISERS+1)])
    assert all(p.dimensions[0] == pytest.approx(GOING) for p in treads)
    assert sign*(landing.position[0]-treads[-1].position[0]) == pytest.approx(
        (GOING+landing.dimensions[0])/2)


def test_seed_bay_growth_and_damage_detection():
    request = BuildRequest(product=PRODUCT, seed=37, parameters={'stair': PROFILES[0]})
    box = SignalBox(request)
    doc = box.compose()
    assert doc.fingerprint() == SignalBox(request).compose().fingerprint()
    def glazing(req):
        return list(SignalBox(req).glazing())
    assert glazing(request) != glazing(replace(request, seed=13))
    assert len(glazing(replace(request, width=10))) > len(glazing(replace(request, width=5.8)))
    tread = next(p for p in doc.placements if p.role == 'tread')
    glass = next(p for p in doc.placements if p.role == 'glass')
    _,end,front,sign = box.stair()
    moved = replace(glass, position=(sign*(end-.5),3.35,front+.075))
    changed = replace(doc, placements=[p for p in doc.placements if p.id not in {tread.id,glass.id}]+[moved])
    assert {code for code, ok, *_ in rule_checks(changed, None) if not ok} == {
        'complete_external_stair', 'operating_cabin_sashes', 'clear_landing_door'}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable,'-m','blockn','make',PRODUCT,'--seed','37',
                          '--variant',VARIANTS[1],'--param','stair=right-hand',
                          '--bundle',str(tmp_path/'signalbox'),'--json-summary'],
                         capture_output=True,text=True,check=True,timeout=30)
    report = json.loads(run.stdout)
    assert not run.stderr and report['quality'] == 'pass' and report['architect'] == 'signalbox'
    artifacts = report['artifacts']
    assert set(artifacts) == {'glb','architecture','quality','construction','manifest','physics'}
    assert all(Path(p).stat().st_size for p in artifacts.values())
    assert trimesh.load_scene(artifacts['glb']).extents == pytest.approx((7.4,5.7,4.7), abs=1e-5)
