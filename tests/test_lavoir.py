from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.lavoir import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.members import oversized


def request(profile=PROFILES[0], variant=VARIANTS[0], size=(13., 4.2, 7.)):
    w,h,d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                        variant=variant, parameters={'banks': profile})


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('size', tuple(product(*SIZE.values())))
def test_envelope_and_clearance(size, profile, variant):
    w,h,d = size
    doc = build_document(request(profile, variant, size))
    lo,hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2,0,-d/2), abs=1e-6)
    assert hi == pytest.approx((w/2,h,d/2), abs=1e-6)
    assert not oversized(doc.placements)
    assert all(ok for _,ok,*_ in rule_checks(doc,None))
    assert {p.position[2] > 0 for p in doc.placements if p.role == 'washstone'} == (
        {True} if profile == PROFILES[0] else {True,False})


def test_growth_seed_and_damage():
    req = request()
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert build_document(replace(req, width=18.)).metadata['lavoir_rules']['bays'] > doc.metadata['lavoir_rules']['bays']
    assert build_document(replace(req, seed=19)).metadata['lavoir_rules']['shed_pitch'] != doc.metadata['lavoir_rules']['shed_pitch']
    for seed in range(4):
        assert all(ok for _,ok,*_ in rule_checks(build_document(roll_request(PRODUCT, seed)), None))
    block = next(p for p in doc.placements if p.role == 'basin')
    relocated = replace(block, position=(0,1,2.2))
    damaged = replace(doc, placements=[p if p.id != block.id else relocated for p in doc.placements])
    assert {code for code,ok,*_ in rule_checks(damaged,None) if not ok} == {'continuous_basin','clear_washhouse'}


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
def test_cli_bundle(tmp_path, profile, variant):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '71',
                          '--param', f'banks={profile}', '--variant', variant,
                          '--bundle', str(tmp_path/PRODUCT), '--json-summary'],
                         capture_output=True, text=True, timeout=30)
    assert run.returncode == 0 and not run.stderr, run.stdout + run.stderr
    summary = json.loads(run.stdout)
    assert (summary['quality'], summary['architect']) == ('pass','lavoir')
    paths = summary['artifacts']
    assert set(paths) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((13.,4.2,7.), abs=1e-5)
