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
from core.architecture.pati import PRODUCT, PROFILES, SIZE, VARIANTS, Pati, rule_checks


def request(width=8, height=4.2, depth=4, profile=PROFILES[0], variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                        seed=23, variant=variant, parameters={'colonnade': profile})


@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
def test_bounds_and_clearance(width, height, depth, profile, variant):
    model = Pati(request(width, height, depth, profile, variant))
    doc = model.compose()
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-width/2, 0, -depth/2), abs=1e-6)
    assert hi == pytest.approx((width/2, height, depth/2), abs=1e-6)
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    counts = Counter(p.role for p in doc.placements)
    assert counts['post'] == counts['post_foot'] == counts['capital'] == counts['tie']
    assert counts['bench'] == counts['post']-1


def test_growth_seed_and_damage():
    model = Pati(request())
    doc = model.compose()
    assert doc.fingerprint() == Pati(request()).compose().fingerprint()
    assert len(Pati(request(width=13)).layout()[0]) > len(Pati(request(width=5)).layout()[0])
    assert len(Pati(request(profile=PROFILES[1])).layout()[0]) < len(model.layout()[0])
    assert len({Pati(replace(request(), seed=i)).layout()[4] for i in range(10)}) > 1
    shuffled = [roll_request(PRODUCT, i) for i in range(6)]
    assert len({(r.width, r.height, r.depth) for r in shuffled}) > 1
    post = next(p for p in doc.placements if p.role == 'post')
    x = sum(model.layout()[0][:2])/2
    moved = replace(post, position=(x, post.position[1], post.position[2]))
    damaged = replace(doc, placements=[moved if p.id == post.id else p for p in doc.placements])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'pati_post_stations', 'pati_open_bays'}


def test_cli_bundle(tmp_path):
    bundle = tmp_path/'resthouse'
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', VARIANTS[1], '--param', 'colonnade=wide-bays',
                          '--bundle', str(bundle), '--json-summary'], capture_output=True, text=True, timeout=40)
    assert run.returncode == 0, run.stdout + run.stderr
    report = json.loads(run.stdout)
    assert not run.stderr and report['quality'] == 'pass' and report['architect'] == 'pati'
    files = report['artifacts']
    assert set(files) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    assert all(Path(p).stat().st_size for p in files.values())
    assert trimesh.load_scene(files['glb']).extents == pytest.approx((8, 4.2, 4), abs=1e-5)
