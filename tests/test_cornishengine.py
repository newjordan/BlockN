from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.cornishengine import (PRODUCT, PROFILES, SIZE, VARIANTS,
                                              build_document, rule_checks)
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized


def request(profile=PROFILES[0], variant=VARIANTS[0], size=(7.2, 10.5, 9.)):
    w, h, d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                        variant=variant, parameters={'chimney': profile})


@pytest.mark.parametrize('size', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
def test_size_limits(size, profile, variant):
    w, h, d = size
    doc = build_document(request(profile, variant, size))
    lo, hi = extent(doc.placements)
    assert lo[1:] == pytest.approx((0, -d/2), abs=2e-6)
    assert hi[1:] == pytest.approx((h, d/2), abs=2e-6)
    assert (lo[0], hi[0]) == pytest.approx(((-w/2, w/2-.73) if profile == PROFILES[0]
                                            else (-w/2+.73, w/2)), abs=2e-6)
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))


def test_growth_seed_and_damage():
    req = request()
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    altered = build_document(replace(req, seed=43))
    assert max(p.position[1] for p in doc.placements if p.role == 'slate') != max(
        p.position[1] for p in altered.placements if p.role == 'slate')
    rules = doc.metadata['cornishengine_rules']
    long = build_document(replace(req, depth=12.))
    assert long.metadata['cornishengine_rules']['window_bays'] > rules['window_bays']
    for seed in range(4):
        sample = build_document(roll_request(PRODUCT, seed))
        assert all(ok for _, ok, *_ in rule_checks(sample, None))
    wall = next(p for p in doc.placements if p.role == 'bob_wall')
    shifted = replace(wall, position=(0, rules['pivot_level']+.36, -req.depth/2+2.4))
    damaged = replace(doc, placements=[p for p in doc.placements if p.role != 'rod' and p.id != wall.id]+[shifted])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'aligned_pump', 'clear_working_openings'}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '71',
                          '--param', 'chimney=right-stack', '--variant', VARIANTS[1],
                          '--bundle', str(tmp_path/PRODUCT), '--json-summary'], check=False,
                         capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stdout + run.stderr
    assert not run.stderr
    summary = json.loads(run.stdout)
    assert (summary['quality'], summary['architect']) == ('pass', 'cornishengine')
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((6.47, 10.5, 9.), abs=1e-5)
