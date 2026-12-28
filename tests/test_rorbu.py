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
from core.architecture.rorbu import PRODUCT, PROFILES, SIZE, VARIANTS, Rorbu, rule_checks


def request(width=5, height=5.8, depth=9, profile=PROFILES[0], variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                        seed=23, variant=variant, parameters={'shore': profile})


@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
def test_bounds_and_clearance(width, height, depth, profile, variant):
    model = Rorbu(request(width, height, depth, profile, variant))
    doc = model.compose()
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-width/2, 0, -depth/2), abs=1e-6)
    assert hi == pytest.approx((width/2, height, depth/2), abs=1e-6)
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    counts = Counter(p.role for p in doc.placements)
    station_count = len(model.layout()[1])
    assert counts['foot'] == counts['pile'] == counts['brace'] == 2*station_count
    assert counts['glass'] == 2*(station_count-1)


def test_growth_seed_and_damage():
    model = Rorbu(request())
    doc = model.compose()
    assert doc.fingerprint() == Rorbu(request()).compose().fingerprint()
    assert len(Rorbu(request(depth=14)).layout()[1]) > len(Rorbu(request(depth=6)).layout()[1])
    assert Rorbu(request(profile=PROFILES[1])).layout()[2] > model.layout()[2]
    assert len({Rorbu(replace(request(), seed=i)).layout()[3] for i in range(10)}) > 1
    shuffled = [roll_request(PRODUCT, i) for i in range(6)]
    assert len({(r.width, r.height, r.depth) for r in shuffled}) > 1
    pile = next(p for p in doc.placements if p.role == 'pile')
    moved = replace(pile, position=(0, 2.8, model.layout()[1][-1]))
    damaged = replace(doc, placements=[moved if p.id == pile.id else p for p in doc.placements])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'rorbu_pile_bearings', 'rorbu_landing_clearance'}


def test_cli_bundle(tmp_path):
    bundle = tmp_path/'rorbu'
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', VARIANTS[1], '--param', 'shore=steep-shore',
                          '--bundle', str(bundle), '--json-summary'], capture_output=True, text=True, timeout=40)
    assert run.returncode == 0, run.stdout + run.stderr
    report = json.loads(run.stdout)
    assert not run.stderr and report['quality'] == 'pass' and report['architect'] == 'rorbu'
    files = report['artifacts']
    assert set(files) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    assert all(Path(p).stat().st_size for p in files.values())
    assert trimesh.load_scene(files['glb']).extents == pytest.approx((5, 5.8, 9), abs=1e-5)
