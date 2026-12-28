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
from core.architecture.yatsuhashi import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.members import oversized


def request(profile=PROFILES[0], variant=VARIANTS[0], size=(4.4, 1.15, 15.)):
    w,h,d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                        variant=variant, parameters={'crossing': profile})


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
    assert doc.metadata['yatsuhashi_rules']['flights'] == (3 if profile == PROFILES[0] else 5)
    assert doc.metadata['yatsuhashi_rules']['clear_width'] > .75
    assert {p.substance for p in doc.placements if p.role == 'footing'} == {
        'granite' if variant == VARIANTS[0] else 'basalt'}


def test_growth_seed_and_damage():
    req = request(size=(4.4, 1.15, 11.))
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    longer = build_document(replace(req, depth=19.))
    assert longer.metadata['yatsuhashi_rules']['bearing_bays'] > doc.metadata['yatsuhashi_rules']['bearing_bays']
    assert sum(p.role == 'board' for p in longer.placements) > sum(p.role == 'board' for p in doc.placements)
    assert build_document(replace(req, seed=19)).fingerprint() != doc.fingerprint()
    for seed in range(4):
        assert all(ok for _,ok,*_ in rule_checks(build_document(roll_request(PRODUCT, seed)), None))
    for role in ('board', 'cap'):
        member = next(p for p in doc.placements if p.role == role)
        damaged = replace(doc, placements=[p for p in doc.placements if p.id != member.id])
        assert {code for code,ok,*_ in rule_checks(damaged,None) if not ok} == {'continuous_supported_crossing'}



@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
def test_cli_bundle(tmp_path, profile, variant):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '71',
                          '--param', f'crossing={profile}', '--variant', variant,
                          '--bundle', str(tmp_path/PRODUCT), '--json-summary'],
                         capture_output=True, text=True, timeout=30)
    assert run.returncode == 0 and not run.stderr, run.stdout + run.stderr
    summary = json.loads(run.stdout)
    assert (summary['quality'], summary['architect']) == ('pass','yatsuhashi')
    paths = summary['artifacts']
    assert set(paths) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((4.4,1.15,15.), abs=1e-5)
