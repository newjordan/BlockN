from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.bankbarn import BankBarn, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized


def request(profile=PROFILES[0], variant=VARIANTS[0], size=(16,9,10)):
    w,h,d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                        variant=variant, parameters={'forebay': profile})


@pytest.mark.parametrize('size', list(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_envelope(profile, variant, size):
    w,h,d = size
    doc = BankBarn(request(profile,variant,size)).compose()
    lo,hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2,0,-d/2))
    assert hi == pytest.approx((w/2,h,d/2))
    assert not oversized(doc.placements)
    assert all(ok for _,ok,*_ in rule_checks(doc,None))


def test_growth_and_damage():
    req = request()
    doc = BankBarn(req).compose()
    assert BankBarn(req).compose().fingerprint() == doc.fingerprint()
    assert BankBarn(replace(req,seed=39)).compose().fingerprint() != doc.fingerprint()
    key = 'bankbarn_rules'
    assert BankBarn(request(PROFILES[1])).compose().metadata[key]['projection'] > doc.metadata[key]['projection']
    assert BankBarn(replace(req,width=22)).compose().metadata[key]['bays'] > doc.metadata[key]['bays']
    for seed in range(8):
        BankBarn(roll_request(PRODUCT,seed)).compose()
    lintel = next(p for p in doc.placements if p.role == 'lintel')
    moved = replace(lintel,position=(0,3.5,4.62))
    damage = replace(doc,placements=[moved if p.id == lintel.id else p for p in doc.placements])
    assert {code for code,ok,*_ in rule_checks(damage,None) if not ok} == {'stable_lintels','wagon_entry'}


def test_cli_bundle(tmp_path):
    result = subprocess.run([sys.executable,'-m','blockn','make',PRODUCT,'--seed','71',
                             '--variant',VARIANTS[1],'--param',f'forebay={PROFILES[1]}','--bundle',
                             str(tmp_path/PRODUCT),'--json-summary'],check=True,capture_output=True,
                            text=True,timeout=30)
    assert not result.stderr
    summary = json.loads(result.stdout)
    assert (summary['quality'],summary['architect']) == ('pass','bankbarn')
    paths = summary['artifacts']
    assert set(paths) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((16,9,10),abs=1e-5)
