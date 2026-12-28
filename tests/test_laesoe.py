from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.laesoe import Laesoe, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request


def request(w=12., h=5.8, d=6., profile=PROFILES[0], variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                        variant=variant, parameters={'eaves': profile})


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_envelope(w,h,d,profile,variant):
    doc = Laesoe(request(w,h,d,profile,variant)).compose()
    lo,hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2,0,-d/2))
    assert hi == pytest.approx((w/2,h,d/2))
    assert all(ok for _,ok,*_ in rule_checks(doc, None))
    assert doc.metadata['laesoe_rules']['bays'] % 2 == 1
    from core.architecture.members import oversized
    assert not oversized(doc.placements)


def test_growth_and_damage():
    req = request()
    doc = Laesoe(req).compose()
    assert doc.fingerprint() == Laesoe(req).compose().fingerprint()
    assert Laesoe(req).layout() != Laesoe(replace(req, seed=7)).layout()
    role_count = lambda model, role: sum(p.role == role for p in model.compose().placements)
    assert role_count(Laesoe(request(w=16)), 'tie') > role_count(Laesoe(req), 'tie')
    assert role_count(Laesoe(request(d=8)), 'grass') > role_count(Laesoe(req), 'grass')
    assert len({roll_request(PRODUCT, i).width for i in range(10)}) > 1
    roll = next(p for p in doc.placements if p.role == 'roll')
    panel = next(p for p in doc.placements if p.role == 'panel')
    side = Laesoe(req).layout()[1]
    moved = replace(panel, position=(0.,1.,-side+.08))
    damaged = replace(doc, placements=[moved if p.id == panel.id else p
                                        for p in doc.placements if p.id != roll.id])
    assert {code for code,ok,*_ in rule_checks(damaged, None) if not ok} == {'eelgrass_eaves','clear_entry'}


def test_bundle(tmp_path):
    result = subprocess.run([sys.executable,'-m','blockn','make',PRODUCT,'--seed','23',
                             '--variant',VARIANTS[1],'--param','eaves=deep-eaves',
                             '--bundle',str(tmp_path/'laesoe'),'--json-summary'],
                            check=True,capture_output=True,text=True,timeout=30)
    assert not result.stderr
    summary = json.loads(result.stdout)
    assert (summary['quality'], summary['architect']) == ('pass','laesoe')
    paths = summary['artifacts']
    assert set(paths) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((12,5.8,6),abs=1e-5)
