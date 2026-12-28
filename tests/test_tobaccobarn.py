from collections import Counter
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
from core.architecture.tobaccobarn import CuringBarn, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks


def request(w=6.4, h=6.6, d=12, profile=PROFILES[0], variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                        variant=variant, parameters={'ventilation': profile})


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_structure(w,h,d,profile,variant):
    barn = CuringBarn(request(w,h,d,profile,variant))
    doc = barn.compose()
    lo,hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2,0,-d/2))
    assert hi == pytest.approx((w/2,h,d/2))
    assert not oversized(doc.placements)
    assert all(ok for _,ok,*_ in rule_checks(doc, None))
    counts = Counter(p.role for p in doc.placements)
    assert counts['rafter'] == 2*len(barn.layout()[1])
    assert counts['vent'] >= 2*(len(barn.layout()[1])-1)


def test_growth_and_damage():
    req = request()
    doc = CuringBarn(req).compose()
    assert doc.fingerprint() == CuringBarn(req).compose().fingerprint()
    count = lambda r, role: sum(p.role == role for p in CuringBarn(r).compose().placements)
    assert count(replace(req, depth=18), 'vent') > count(req, 'vent')
    assert count(replace(req, height=8), 'tier') > count(req, 'tier')
    assert len({roll_request(PRODUCT, i).depth for i in range(6)}) > 1
    vent = next(p for p in doc.placements if p.role == 'vent')
    assert CuringBarn(request(profile=PROFILES[1])).layout()[-1] > CuringBarn(req).layout()[-1]
    missing = replace(doc, placements=[p for p in doc.placements if p.id != vent.id])
    assert [code for code,ok,*_ in rule_checks(missing, None) if not ok] == ['curing_vent_leaves']
    _, grid, _, _ = CuringBarn(req).layout()
    displaced = replace(vent, position=(0,1.,grid[0]))
    blocked = replace(missing, placements=[*missing.placements, displaced])
    assert {code for code,ok,*_ in rule_checks(blocked, None) if not ok} == {
        'curing_vent_leaves', 'curing_air_and_loading'}


def test_bundle(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                             '--variant', VARIANTS[1], '--param', 'ventilation=wide-open-vents',
                             '--bundle', str(tmp_path/'barn'), '--json-summary'],
                            check=True, capture_output=True, text=True, timeout=40)
    assert not result.stderr
    summary = json.loads(result.stdout)
    assert summary['quality'] == 'pass' and summary['architect'] == 'tobaccobarn'
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((6.4,6.6,12), abs=1e-5)
