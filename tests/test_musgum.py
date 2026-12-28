from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.musgum import DOOR, PRODUCT, PROFILES, SIZE, VARIANTS, ShellHouse, rule_checks


def request(w=6, h=7.5, profile=PROFILES[0], variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=w, seed=23,
                        variant=variant, parameters={'rib-spacing': profile})


@pytest.mark.parametrize('w,h', list(product(SIZE['width'], SIZE['height'])))
@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_shell(w,h,profile,variant):
    house = ShellHouse(request(w,h,profile,variant))
    doc = house.compose()
    lo,hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2,0,-w/2))
    assert hi == pytest.approx((w/2,h,w/2))
    assert all(ok for _,ok,*_ in rule_checks(doc, None))
    shell = trimesh.util.concatenate([mesh for *_,mesh in house.envelope()])
    # Below the spring, the entry is the only gap through the ring. Above
    # the head it closes, but the middle of the room is still hollow.
    for height, closed in ((1.2,False),(2.3,True)):
        lines = trimesh.intersections.mesh_plane(shell, (0,1,0), (0,height,0))
        radial = np.array((np.cos(DOOR),0,np.sin(DOOR)))
        across = np.array((-radial[2],0,radial[0]))
        front = lines[np.all(lines @ radial > 0, axis=1)]
        offsets = front @ across
        spans_center = np.any((offsets.min(axis=1) <= 1e-9) & (offsets.max(axis=1) >= -1e-9))
        assert bool(spans_center) == closed
        assert np.linalg.norm(lines[:,:,[0,2]],axis=2).min() > 1.


def test_growth_and_damage():
    req = request()
    house = ShellHouse(req)
    doc = house.compose()
    assert doc.fingerprint() == ShellHouse(req).compose().fingerprint()
    assert house.radius(3) != ShellHouse(replace(req, seed=7)).radius(3)
    assert ShellHouse(request(w=7)).layout()[2] > house.layout()[2]
    assert len(ShellHouse(request(h=9)).layout()[0]) > len(house.layout()[0])
    assert len(ShellHouse(request(profile=PROFILES[1])).layout()[1]) > len(house.layout()[1])
    assert len({roll_request(PRODUCT, i).width for i in range(10)}) > 1
    lip = next(p for p in doc.placements if p.role == 'vent_lip')
    placed = replace(lip, position=(0., lip.position[1], 0.))
    damaged = replace(doc, placements=[placed if p.id == lip.id else p for p in doc.placements])
    assert {code for code,ok,*_ in rule_checks(damaged, None) if not ok} == {'fitted_profile','open_crown'}
    with pytest.raises(ValueError, match='depth/width'):
        ShellHouse(replace(req,depth=5)).layout()


def test_bundle(tmp_path):
    result = subprocess.run([sys.executable,'-m','blockn','make',PRODUCT,'--seed','23',
                             '--variant',VARIANTS[1],'--param','rib-spacing=close-ribs',
                             '--bundle',str(tmp_path/'shell'),'--json-summary'],
                            check=True,capture_output=True,text=True,timeout=40)
    assert not result.stderr
    summary = json.loads(result.stdout)
    assert (summary['quality'], summary['architect']) == ('pass','musgum')
    paths = summary['artifacts']
    assert set(paths) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((6,7.5,6),abs=1e-5)
