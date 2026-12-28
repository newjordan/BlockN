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
from core.architecture.trabucco import PRODUCT, PROFILES, SIZE, VARIANTS, Trabucco, rule_checks


def request(w=8., h=6.5, d=12., rig=PROFILES[0], variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                        variant=variant, parameters={'rig': rig})


@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('rig,variant', tuple(zip(PROFILES, VARIANTS)))
def test_envelope(w,h,d,rig,variant):
    doc = Trabucco(request(w,h,d,rig,variant)).compose()
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2,0,-d/2))
    assert high == pytest.approx((w/2,h,d/2))
    assert not oversized(doc.placements)
    assert all(ok for _,ok,*_ in rule_checks(doc, None))
    assert sum(p.role == 'lift' for p in doc.placements) == 4
    assert min(p.position[1]-p.dimensions[1]/2 for p in doc.placements if p.role == 'twine') > 0


def test_growth_profiles_and_damage():
    req = request()
    compose = lambda r: Trabucco(r).compose()
    doc = compose(req)
    assert doc.fingerprint() == compose(req).fingerprint()
    assert doc.fingerprint() != compose(replace(req, seed=17)).fingerprint()
    assert len({roll_request(PRODUCT, i).depth for i in range(10)}) > 1
    rules = lambda r: compose(r).metadata['trabucco_rules']
    assert rules(request(w=10))['bays'] > rules(request(w=5))['bays']
    assert rules(request(d=14))['net_cells'][1] > rules(request(d=9))['net_cells'][1]
    deep = compose(request(rig=PROFILES[1]))
    assert deep.metadata['trabucco_rules']['net_sag'] > doc.metadata['trabucco_rules']['net_sag']
    assert [p for p in doc.placements if p.role == 'lift'] == [p for p in deep.placements if p.role == 'lift']
    stay = next(p for p in doc.placements if p.role == 'stay')
    moved = replace(stay, position=(0.,1.,0.))
    damaged = replace(doc, placements=[moved if p.id == stay.id else p for p in doc.placements])
    assert [(code, ids) for code,ok,_,_,ids in rule_checks(damaged, None) if not ok] == [
        ('lift_net_rig', [stay.id])]


def test_bundle(tmp_path):
    result = subprocess.run([sys.executable,'-m','blockn','make',PRODUCT,'--seed','23',
                             '--variant',VARIANTS[1],'--param','rig=deep-net',
                             '--bundle',str(tmp_path/'stage'),'--json-summary'],
                            check=True,capture_output=True,text=True,timeout=30)
    assert not result.stderr
    summary = json.loads(result.stdout)
    assert (summary['quality'], summary['architect']) == ('pass','trabucco')
    paths = summary['artifacts']
    assert set(paths) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((8,6.5,12),abs=1e-5)
