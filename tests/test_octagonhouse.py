from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.octagonhouse import OctagonHouse, PRODUCT, PROFILES, VARIANTS, rule_checks


def request(w=12., h=9., d=12., profile=PROFILES[0], variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                        variant=variant, parameters={'veranda': profile})


@pytest.mark.parametrize('w,d', [(10,10), (16,16), (10,11.9), (16,13.44), (13.5,16)])
@pytest.mark.parametrize('h', [8,11])
@pytest.mark.parametrize('profile,variant', list(zip(PROFILES,VARIANTS)))
def test_limits(w,h,d,profile,variant):
    doc = OctagonHouse(request(w,h,d,profile,variant)).compose()
    lo,hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2,0,-d/2))
    assert hi == pytest.approx((w/2,h,d/2))
    assert not oversized(doc.placements)
    assert all(ok for _,ok,*_ in rule_checks(doc,None))


def test_growth_controls_and_damage():
    req = request()
    doc = OctagonHouse(req).compose()
    key = 'octagonhouse_rules'
    assert OctagonHouse(req).compose().fingerprint() == doc.fingerprint()
    assert OctagonHouse(replace(req,seed=79)).compose().fingerprint() != doc.fingerprint()
    assert sum(OctagonHouse(request(16,9,16)).compose().metadata[key]['bays']) > sum(doc.metadata[key]['bays'])
    assert OctagonHouse(request(profile=PROFILES[1])).compose().metadata[key]['wall_scale'] < doc.metadata[key]['wall_scale']
    for seed in range(8):
        OctagonHouse(roll_request(PRODUCT,seed)).layout()
    with pytest.raises(ValueError,match='depth/width'):
        OctagonHouse(request(16,9,10)).compose()
    sash = next(p for p in doc.placements if p.role == 'lantern_sash')
    damage = replace(doc,placements=[p for p in doc.placements if p.id != sash.id])
    assert [code for code,ok,*_ in rule_checks(damage,None) if not ok] == ['octagon_lantern_sash']
    block = replace(sash,position=(0,1.5,-5.5),dimensions=(.9,1,.2))
    assert [code for code,ok,*_ in rule_checks(replace(doc,placements=[*doc.placements,block]),None)
            if not ok] == ['octagon_entry']


def test_cli_bundle(tmp_path):
    result = subprocess.run([sys.executable,'-m','blockn','make',PRODUCT,'--seed','23',
                             '--variant',VARIANTS[1],'--param',f'veranda={PROFILES[1]}','--bundle',
                             str(tmp_path/PRODUCT),'--json-summary'],check=True,capture_output=True,
                            text=True,timeout=30)
    assert not result.stderr
    summary = json.loads(result.stdout)
    assert (summary['quality'],summary['architect']) == ('pass','octagonhouse')
    paths = summary['artifacts']
    assert set(paths) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((12,9,12),abs=1e-5)
