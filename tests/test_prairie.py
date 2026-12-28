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
from core.architecture.prairie import PRODUCT, PROFILES, SIZE, VARIANTS, RibbonHouse, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_hip_and_ribbon_at_size_limits(w, h, d, profile):
    house = RibbonHouse(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=19,
                                    parameters={'eaves': profile}))
    doc = house.compose()
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((w,h,d), abs=1e-6)
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    corners = [p for p in doc.placements if p.role == 'tile' and p.parameters['face'] == 'end']
    assert max(p.position[1]+p.dimensions[1]/2 for p in corners) == pytest.approx(h)
    assert house.w/2-house.layout()[0] == pytest.approx(1.12 if profile == PROFILES[1] else .73)


def test_seed_damage_and_bay_growth():
    request = BuildRequest(product=PRODUCT, seed=19, parameters={'eaves': PROFILES[0]})
    house = RibbonHouse(request)
    doc = house.compose()
    assert doc.fingerprint() == RibbonHouse(request).compose().fingerprint()
    assert house.layout() != RibbonHouse(replace(request, seed=29)).layout()
    assert sum(role == 'glazing' for role, _ in RibbonHouse(replace(request, depth=22)).ribbon()) > sum(
        role == 'glazing' for role, _ in RibbonHouse(replace(request, depth=12)).ribbon())
    tile = next(p for p in doc.placements if p.role == 'tile')
    glazing = next(p for p in doc.placements if p.role == 'glazing')
    blocked = replace(glazing, position=(0., 1.3, -house.layout()[1]))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id not in {tile.id, glazing.id}] + [blocked])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'ribbon_bays', 'hip_courses', 'open_entry'}


@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_cli_export(tmp_path, profile, variant):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '19',
                          '--variant', variant, '--param', f'eaves={profile}',
                          '--bundle', str(tmp_path/'house'), '--json-summary'],
                         capture_output=True, text=True, check=True, timeout=30)
    report = json.loads(run.stdout)
    assert not run.stderr and report['quality'] == 'pass'
    artifacts = report['artifacts']
    assert set(artifacts) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size > 0 for path in artifacts.values())
    assert trimesh.load_scene(artifacts['glb']).extents == pytest.approx((8, 4.8, 16), abs=1e-5)
