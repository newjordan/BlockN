from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.ger import Ger, PRODUCT, PROFILES, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized


def request(w=6., h=3.4, d=6., profile=PROFILES[0], variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                        variant=variant, parameters={'crown': profile})


@pytest.mark.parametrize('w,d', [(4.5,4.5), (4.5,5.625), (5.625,4.5), (6.4,8),
                                (8,6.4), (8,8)])
@pytest.mark.parametrize('h', [2.8,4.4])
@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
def test_limits(w, h, d, profile, variant):
    doc = Ger(request(w,h,d,profile,variant)).compose()
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2,0,-d/2))
    assert hi == pytest.approx((w/2,h,d/2))
    assert not oversized(doc.placements)
    meta = doc.metadata['ger_rules']
    roles = Counter(p.role for p in doc.placements)
    assert roles['lattice'] == 6*meta['wall_bays']
    assert roles['pole'] == roles['crown'] == roles['roof_felt'] == meta['roof_bays']
    # The front entry and central vertical smoke path are both actual voids.
    for p in doc.placements:
        x,y,z = p.position
        dx,dy,dz = (v/2 for v in p.dimensions)
        assert not (abs(x) < dx+.30 and y-dy < meta['door_height']-.01 and z-dz < -d/2+.35)
        assert not (abs(x) < dx+.10 and abs(z) < dz+.10 and y+dy > meta['eave_height'])


def test_growth_determinism_and_damage():
    req = request()
    doc = Ger(req).compose()
    meta = doc.metadata['ger_rules']
    assert Ger(req).compose().fingerprint() == doc.fingerprint()
    assert Ger(replace(req, seed=13)).compose().fingerprint() != doc.fingerprint()
    assert Ger(request(8,3.4,8)).compose().metadata['ger_rules']['wall_bays'] > meta['wall_bays']
    assert Ger(request(profile=PROFILES[1])).compose().metadata['ger_rules']['crown_scale'] > meta['crown_scale']
    for seed in range(8):
        rolled = roll_request(PRODUCT, seed)
        assert .8 <= rolled.depth/rolled.width <= 1.25
    with pytest.raises(ValueError, match='depth/width'):
        Ger(request(4.5,3.4,8)).compose()
    pole = next(p for p in doc.placements if p.role == 'pole')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != pole.id])
    assert [(code, ids) for code, ok, _, _, ids in rule_checks(damaged, None) if not ok] == [
        ('ger_lattice_and_crown', [pole.id])]


def test_cli_bundle(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                             '--variant',VARIANTS[1],'--param','crown=wide-crown','--bundle',
                             str(tmp_path/PRODUCT),'--json-summary'], check=True,
                            capture_output=True,text=True,timeout=30)
    assert not result.stderr
    summary = json.loads(result.stdout)
    assert (summary['quality'],summary['architect']) == ('pass','ger')
    paths = summary['artifacts']
    assert set(paths) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((6,3.4,6), abs=1e-5)
