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
from core.architecture.gujaratvav import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.members import oversized


def request(profile=PROFILES[0], variant=VARIANTS[0], size=(8.5, 4.4, 20.)):
    w,h,d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                        variant=variant, parameters={'descent': profile})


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
    rules = doc.metadata['gujaratvav_rules']
    assert rules['terraces'] == PROFILES.index(profile)+2
    assert 0 < rules['rise'] <= .17
    assert rules['going'] >= .285
    assert {p.substance for p in doc.placements} == {'sandstone'}
    column = [p for p in doc.placements if p.position[1]-p.dimensions[1]/2 > .21
              and abs(p.position[0]) < p.dimensions[0]/2
              and abs(p.position[2]-rules['shaft_center']) < p.dimensions[2]/2]
    assert not column  # empty vertical sight line down to the paved bottom



def test_growth_seed_and_damage():
    req = request(size=(7., 3.2, 16.))
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    taller = build_document(replace(req, height=5.2))
    assert taller.metadata['gujaratvav_rules']['risers'] > doc.metadata['gujaratvav_rules']['risers']
    longer = build_document(replace(req, depth=24.))
    assert sum(p.role == 'landing' for p in longer.placements) > sum(p.role == 'landing' for p in doc.placements)
    assert build_document(replace(req, seed=19)).fingerprint() != doc.fingerprint()
    for seed in range(2):
        rolled = roll_request(PRODUCT, seed)
        assert not oversized(build_document(rolled).placements)
    for role in ('tread', 'well_ring'):
        member = next(p for p in doc.placements if p.role == role)
        damaged = replace(doc, placements=[p for p in doc.placements if p.id != member.id])
        assert {code for code,ok,*_ in rule_checks(damaged,None) if not ok} == {'continuous_vav_masonry'}



@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
def test_cli_bundle(tmp_path, profile, variant):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '71',
                          '--param', f'descent={profile}', '--variant', variant,
                          '--bundle', str(tmp_path/PRODUCT), '--json-summary'],
                         capture_output=True, text=True, timeout=30)
    assert run.returncode == 0 and not run.stderr, run.stdout + run.stderr
    summary = json.loads(run.stdout)
    assert (summary['quality'], summary['architect']) == ('pass','gujaratvav')
    paths = summary['artifacts']
    assert set(paths) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((8.5,4.4,20.), abs=1e-5)
