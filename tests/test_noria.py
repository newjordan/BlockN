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
from core.architecture.noria import PRODUCT, PROFILES, SIZE, VARIANTS, Noria, rule_checks


def request(w=4.2, h=6., d=7., profile=PROFILES[0], variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                        variant=variant, parameters={'scoops': profile})


@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
def test_limits(w, h, d, profile, variant):
    doc = Noria(request(w, h, d, profile, variant)).compose()
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    count = doc.metadata['noria_rules']['stations']
    roles = Counter(p.role for p in doc.placements)
    assert roles['rim'] == 2*count
    assert roles['scoop'] == 3*count
    assert roles['paddle'] == count//2
    assert roles['rung'] == roles['spoke'] == count
    assert max(p.position[0]+p.dimensions[0]/2 for p in doc.placements if p.role == 'scoop') < .70


def test_growth_and_damage():
    compose = lambda r: Noria(r).compose()
    req = request()
    doc = compose(req)
    assert doc.fingerprint() == compose(req).fingerprint()
    assert doc.fingerprint() != compose(replace(req, seed=5)).fingerprint()
    assert len({roll_request(PRODUCT, i).height for i in range(10)}) > 1
    stations = lambda r: compose(r).metadata['noria_rules']['stations']
    assert stations(request(h=7, d=9)) > stations(request(h=5, d=5))
    assert stations(req) > stations(request(profile=PROFILES[1]))
    rim = next(p for p in doc.placements if p.role == 'rim')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != rim.id])
    assert [(code, ids) for code, ok, _, _, ids in rule_checks(damaged, None) if not ok] == [
        ('noria_lift_path', [rim.id])]


def test_cli_bundle(tmp_path):
    path = tmp_path / PRODUCT
    result = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                             '--variant', VARIANTS[1], '--param', 'scoops=wide-scoops',
                             '--bundle', str(path), '--json-summary'], check=True,
                            capture_output=True, text=True, timeout=30)
    assert not result.stderr
    summary = json.loads(result.stdout)
    assert (summary['quality'], summary['architect']) == ('pass', 'noria')
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((4.2, 6, 7), abs=1e-5)
