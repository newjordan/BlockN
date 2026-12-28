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
from core.architecture.agadir import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.members import oversized


def request(profile=PROFILES[0], variant=VARIANTS[0], size=(10., 6.4, 16.)):
    w,h,d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                        variant=variant, parameters={'cells': profile})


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
    rules = doc.metadata['agadir_rules']
    assert rules['storeys'] == PROFILES.index(profile)+2
    assert rules['cell_count'] == 2*rules['storeys']*rules['bays_per_bank']
    assert {p.substance for p in doc.placements} == {'cedar', ('sandstone' if variant == VARIANTS[0] else 'limestone')}
    # Clear 1.6 m approach from the gate through the open court to the rear.
    assert not [p for p in doc.placements if abs(p.position[0])-p.dimensions[0]/2 < .79
                and p.position[1]-p.dimensions[1]/2 < 2.29
                and p.position[1]+p.dimensions[1]/2 > .201
                and p.position[2]-p.dimensions[2]/2 < d/2-.501]
    cell_lintels = [p for p in doc.placements if p.role == 'lintel' and 'storey' in p.parameters]
    assert len(cell_lintels) == rules['cell_count']
    for lintel in cell_lintels:
        tags = lintel.parameters
        sill = .20 + tags['storey']*rules['storey_height']
        head = lintel.position[1] - lintel.dimensions[1]/2
        assert head-sill >= 1.27 - 1e-9
        assert not [p for p in doc.placements if p.role in ('frontage', 'step')
                    and abs(p.position[0]-lintel.position[0]) < p.dimensions[0]/2
                    and abs(p.position[2]-lintel.position[2])-p.dimensions[2]/2 < .349
                    and p.position[1]+p.dimensions[1]/2 > sill+1e-6
                    and p.position[1]-p.dimensions[1]/2 < head-1e-6]


def test_growth_seed_and_damage():
    req = request(size=(8., 5.8, 12.))
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    longer = build_document(replace(req, depth=20.))
    assert longer.metadata['agadir_rules']['cell_count'] > doc.metadata['agadir_rules']['cell_count']
    assert build_document(replace(req, seed=19)).fingerprint() != doc.fingerprint()
    for seed in range(2):
        assert not oversized(build_document(roll_request(PRODUCT, seed)).placements)
    for role in ('step', 'partition', 'joist'):
        member = next(p for p in doc.placements if p.role == role)
        damaged = replace(doc, placements=[p for p in doc.placements if p.id != member.id])
        assert {code for code,ok,*_ in rule_checks(damaged,None) if not ok} == {'agadir_cell_assembly'}


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
def test_cli_bundle(tmp_path, profile, variant):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '71',
                          '--param', f'cells={profile}', '--variant', variant,
                          '--bundle', str(tmp_path/PRODUCT), '--json-summary'],
                         capture_output=True, text=True, timeout=30)
    assert run.returncode == 0 and not run.stderr, run.stdout + run.stderr
    summary = json.loads(run.stdout)
    assert (summary['quality'], summary['architect']) == ('pass','agadir')
    paths = summary['artifacts']
    assert set(paths) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((10.,6.4,16.), abs=1e-5)
