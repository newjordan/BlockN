from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.fronton import Fronton, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized


def request(profile=PROFILES[0], variant=VARIANTS[0], size=(14, 8, 30)):
    w, h, d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                        variant=variant, parameters={'court': profile})


@pytest.mark.parametrize('size', list(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_envelope(profile, variant, size):
    w, h, d = size
    doc = Fronton(request(profile, variant, size)).compose()
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    side = [p for p in doc.placements if p.role == 'return_wall']
    assert bool(side) == (profile == 'left-wall')
    assert all(p.substance == 'sandstone' for p in side)


def test_growth_and_damage():
    req = request()
    doc = Fronton(req).compose()
    assert Fronton(req).compose().fingerprint() == doc.fingerprint()
    assert Fronton(replace(req, seed=39)).compose().fingerprint() != doc.fingerprint()
    grown = Fronton(replace(req, width=19, depth=42)).compose().metadata['fronton_rules']
    base = doc.metadata['fronton_rules']
    assert grown['pier_bays'] > base['pier_bays']
    assert grown['terrace_bays'] > base['terrace_bays']
    assert len(grown['marks']) > len(base['marks'])
    for seed in range(6):
        rolled = Fronton(roll_request(PRODUCT, seed)).compose()
        assert all(ok for _, ok, *_ in rule_checks(rolled, None))
    lift = next(p for p in doc.placements if p.role == 'play_wall')
    moved = replace(lift, position=(lift.position[0], lift.position[1], 0))
    damage = replace(doc, placements=[moved if p.id == lift.id else p for p in doc.placements])
    assert {code for code, ok, *_ in rule_checks(damage, None) if not ok} == {
        'clear_play_run', 'continuous_striking_wall'}


def test_cli_bundle(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '71',
                             '--variant', VARIANTS[1], '--param', 'court=left-wall', '--bundle',
                             str(tmp_path/PRODUCT), '--json-summary'], check=True, capture_output=True,
                            text=True, timeout=30)
    assert not result.stderr
    summary = json.loads(result.stdout)
    assert (summary['quality'], summary['architect']) == ('pass', 'fronton')
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((14, 8, 30), abs=1e-5)
