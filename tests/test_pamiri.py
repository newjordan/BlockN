from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.pamiri import Pamiri, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request


def request(w=8., h=4.4, d=7., profile=PROFILES[0], variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                        variant=variant, parameters={'crown': profile})


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_envelope(w,h,d,profile,variant):
    doc = Pamiri(request(w,h,d,profile,variant)).compose()
    lo,hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2,0,-d/2))
    assert hi == pytest.approx((w/2,h,d/2))
    assert all(ok for _,ok,*_ in rule_checks(doc, None))
    assert sum(p.role == 'ring' for p in doc.placements) == 4*(3+PROFILES.index(profile))
    from core.architecture.members import oversized
    assert not oversized(doc.placements)


def test_growth_and_damage():
    req = request()
    doc = Pamiri(req).compose()
    assert doc.fingerprint() == Pamiri(req).compose().fingerprint()
    assert Pamiri(req).layout() != Pamiri(replace(req, seed=7)).layout()
    role_count = lambda model, role: sum(p.role == role for p in model.compose().placements)
    assert role_count(Pamiri(request(w=11)), 'wall') > role_count(Pamiri(req), 'wall')
    assert role_count(Pamiri(request(d=10)), 'joist') > role_count(Pamiri(req), 'joist')
    assert len({roll_request(PRODUCT, i).width for i in range(10)}) > 1
    ring = next(p for p in doc.placements if p.role == 'ring')
    deck = next(p for p in doc.placements if p.role == 'deck')
    moved = replace(deck, position=(0.,deck.position[1],0.))
    damaged = replace(doc, placements=[moved if p.id == deck.id else p
                                        for p in doc.placements if p.id != ring.id])
    assert {code for code,ok,*_ in rule_checks(damaged, None) if not ok} == {'nested_crown','clear_openings'}


def test_bundle(tmp_path):
    result = subprocess.run([sys.executable,'-m','blockn','make',PRODUCT,'--seed','23',
                             '--variant',VARIANTS[1],'--param','crown=four-tiers',
                             '--bundle',str(tmp_path/'pamiri'),'--json-summary'],
                            check=True,capture_output=True,text=True,timeout=30)
    assert not result.stderr
    summary = json.loads(result.stdout)
    assert (summary['quality'], summary['architect']) == ('pass','pamiri')
    paths = summary['artifacts']
    assert set(paths) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((8,4.4,7),abs=1e-5)
