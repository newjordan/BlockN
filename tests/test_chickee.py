from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.chickee import Chickee, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request


def request(w=9., h=5.4, d=4.5, profile=PROFILES[0], variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                        variant=variant, parameters={'platform': profile})


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_envelope(w,h,d,profile,variant):
    doc = Chickee(request(w,h,d,profile,variant)).compose()
    lo,hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2,0,-d/2))
    assert hi == pytest.approx((w/2,h,d/2))
    assert all(ok for _,ok,*_ in rule_checks(doc, None))
    assert {p.parameters['face'] for p in doc.placements if p.role == 'thatch'} == {
        'side-1', 'side1', 'end-1', 'end1'}


def test_growth_and_damage():
    req = request()
    house = Chickee(req)
    doc = house.compose()
    assert doc.fingerprint() == Chickee(req).compose().fingerprint()
    assert house.layout() != Chickee(replace(req, seed=7)).layout()
    assert len(Chickee(request(w=13)).layout()[0]) > len(house.layout()[0])
    assert len({roll_request(PRODUCT, i).width for i in range(10)}) > 1
    post = next(p for p in doc.placements if p.role == 'post')
    moved = replace(post, position=(sum(house.layout()[0][:2])/2,post.position[1],0.))
    damaged = replace(doc, placements=[moved if p.id == post.id else p for p in doc.placements])
    assert {code for code,ok,*_ in rule_checks(damaged, None) if not ok} == {'paired_bents','open_platform'}


def test_bundle(tmp_path):
    result = subprocess.run([sys.executable,'-m','blockn','make',PRODUCT,'--seed','23',
                             '--variant',VARIANTS[1],'--param','platform=high-platform',
                             '--bundle',str(tmp_path/'chickee'),'--json-summary'],
                            check=True,capture_output=True,text=True,timeout=30)
    assert not result.stderr
    summary = json.loads(result.stdout)
    assert (summary['quality'], summary['architect']) == ('pass','chickee')
    paths = summary['artifacts']
    assert set(paths) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((9,5.4,4.5),abs=1e-5)
