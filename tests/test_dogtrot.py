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
from core.architecture.dogtrot import PRODUCT, PROFILES, SIZE, VARIANTS, Dogtrot, rule_checks


def request(width=11, height=5.1, depth=5.5, profile=PROFILES[0], variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                        seed=23, variant=variant, parameters={'passage': profile})


@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
def test_bounds_and_clearance(width, height, depth, profile, variant):
    model = Dogtrot(request(width, height, depth, profile, variant))
    doc = model.compose()
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-width/2, 0, -depth/2), abs=1e-6)
    assert hi == pytest.approx((width/2, height, depth/2), abs=1e-6)
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    assert len([p for p in doc.placements if p.role == 'glass']) == 2
    assert doc.metadata['dogtrot_rules']['passage_width'] == pytest.approx(
        1.6 if profile == PROFILES[0] else 2.3)


def test_growth_seed_and_damage():
    doc = Dogtrot(request()).compose()
    assert doc.fingerprint() == Dogtrot(request()).compose().fingerprint()
    assert len(Dogtrot(request(width=14)).compose().placements) > len(doc.placements)
    assert len({Dogtrot(replace(request(), seed=i)).layout()[3] for i in range(10)}) > 1
    assert len({roll_request(PRODUCT, i).width for i in range(6)}) > 1
    plate = next(p for p in doc.placements if p.role == 'plate' and p.position[0] == 0)
    moved = replace(plate, position=(0, 2., 0))
    damaged = replace(doc, placements=[moved if p.id == plate.id else p for p in doc.placements])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'dogtrot_spanning_plates', 'dogtrot_through_passage'}


def test_cli_bundle(tmp_path):
    bundle = tmp_path/'dogtrot'
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', VARIANTS[1], '--param', 'passage=wide-passage',
                          '--bundle', str(bundle), '--json-summary'], capture_output=True, text=True, timeout=40)
    assert run.returncode == 0, run.stdout + run.stderr
    report = json.loads(run.stdout)
    assert not run.stderr and report['quality'] == 'pass' and report['architect'] == 'dogtrot'
    files = report['artifacts']
    assert set(files) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    assert all(Path(p).stat().st_size for p in files.values())
    assert trimesh.load_scene(files['glb']).extents == pytest.approx((11, 5.1, 5.5), abs=1e-5)
