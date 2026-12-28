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
from core.architecture.members import oversized
from core.architecture.sfbay import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


def request(profile, variant, size=(8.6, 10.4, 11.)):
    w,h,d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                        variant=variant, parameters={'bay-profile': profile})


@pytest.mark.parametrize('size', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', tuple(product(PROFILES, VARIANTS)))
def test_rows(size, profile, variant):
    doc = build_document(request(profile, variant, size))
    w,h,d = size
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    rules = doc.metadata['sfbay_rules']
    assert rules['projection'] == (.55 if profile == PROFILES[0] else .82)
    groups = {}
    for p in doc.placements:
        if p.role == 'glass' and 'bay' in p.parameters:
            key = tuple(p.parameters[k] for k in ('storey', 'bay', 'face'))
            groups.setdefault(key, []).append(p)
    assert set(groups) == set(product(range(2 if h < 9.5 else 3),
                                      range(1 if w < 7.8 else 2), range(3)))
    for (_, _, face), panes in groups.items():
        assert len(panes) == 2
        assert all(p.block_type == ('CUBE' if face == 1 else 'MESH') for p in panes)
    steps = sorted((p for p in doc.placements if p.role == 'step'), key=lambda p:p.parameters['tread'])
    assert len(steps) == 4
    door = next(p for p in doc.placements if p.role == 'door')
    assert steps[-1].position[1]+steps[-1].dimensions[1]/2 == pytest.approx(door.position[1]-door.dimensions[1]/2)
    assert steps[-1].position[0] == door.position[0]


def test_growth_seed_and_damage():
    req = request(PROFILES[0], VARIANTS[0])
    doc = build_document(req)
    assert build_document(req).fingerprint() == doc.fingerprint()
    different = build_document(replace(req, seed=331))
    assert different.metadata['sfbay_rules']['bay_width'] != doc.metadata['sfbay_rules']['bay_width']
    deeper = build_document(replace(req, depth=15.))
    assert sum(p.role == 'joist' for p in deeper.placements) > sum(p.role == 'joist' for p in doc.placements)
    assert not oversized(build_document(roll_request(PRODUCT, 9)).placements)
    assert all(ok for _,ok,*_ in rule_checks(doc,None))
    pane = next(p for p in doc.placements if p.role == 'glass')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != pane.id])
    assert [(code, ids) for code,ok,_,_,ids in rule_checks(damaged,None) if not ok] == [('italianate_bay_assembly', [pane.id])]


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
def test_cli_bundle(tmp_path, profile, variant):
    run = subprocess.run([sys.executable,'-m','blockn','make',PRODUCT,'--seed','71',
                          '--param',f'bay-profile={profile}','--variant',variant,
                          '--bundle',str(tmp_path/PRODUCT),'--json-summary'],
                         capture_output=True,text=True,timeout=30)
    assert run.returncode == 0 and not run.stderr, run.stdout+run.stderr
    summary = json.loads(run.stdout)
    assert (summary['quality'],summary['architect']) == ('pass','sfbay')
    paths = summary['artifacts']
    assert set(paths) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((8.6,10.4,11.),abs=1e-5)
