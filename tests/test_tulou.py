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
from core.architecture.historic import extent
from core.architecture.members import oversized
from core.architecture.tulou import PRODUCT, PROFILES, SIZE, VARIANTS, Tulou, rule_checks


def request(diameter=20, height=10, plan=PROFILES[0], seed=23):
    return BuildRequest(product=PRODUCT, width=diameter, depth=diameter, height=height,
                        seed=seed, parameters={'gallery-plan': plan})


@pytest.mark.parametrize('diameter,height,plan', tuple(product(SIZE['width'], SIZE['height'], PROFILES)))
def test_envelope_clearances_and_members(diameter, height, plan):
    model = Tulou(request(diameter, height, plan))
    document = model.compose()
    lo, hi = extent(document.placements)
    assert hi-lo == pytest.approx((diameter, height, diameter), abs=1e-6)
    assert not oversized(document.placements)
    assert all(ok for _, ok, *_ in rule_checks(document, None))
    radius, court, _, _, floors, bays = model.layout()
    assert Counter(p.role for p in document.placements)['post'] == floors*(len(bays)-1)
    # The gate is a continuous ground-level approach to the courtyard.
    for p in document.placements:
        assert not all(min(c+d/2,b)-max(c-d/2,a)>1e-6 for c,d,(a,b) in zip(
            p.position,p.dimensions, ((-.55,.55),(.02,2.08),(-radius,-court))))


def test_growth_and_damage():
    model = Tulou(request())
    doc = model.compose()
    assert doc.fingerprint() == Tulou(request()).compose().fingerprint()
    assert len(Tulou(request(28)).layout()[-1]) > len(Tulou(request(16)).layout()[-1])
    assert len({len(Tulou(request(seed=seed)).layout()[-1]) for seed in range(20)}) > 1
    post = next(p for p in doc.placements if p.role == 'post')
    moved = replace(post, position=(0, 3, 0))
    damaged = replace(doc, placements=[moved if p.id == post.id else p for p in doc.placements])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'complete_gallery_frames', 'open_courtyard'}
    with pytest.raises(ValueError, match='depth/width'):
        Tulou(replace(request(), depth=16)).layout()


def test_cli_bundle():
    path = 'builds/architect-stage/fujian-ring-tulou'
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', VARIANTS[1], '--param', 'gallery-plan=three-galleries',
                          '--bundle', path, '--json-summary'], capture_output=True, text=True, timeout=40)
    assert run.returncode == 0, run.stdout + run.stderr
    report = json.loads(run.stdout)
    assert not run.stderr and report['quality'] == 'pass' and report['architect'] == 'tulou'
    artifacts = report['artifacts']
    assert set(artifacts) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    assert all(Path(path).stat().st_size > 0 for path in artifacts.values())
    assert trimesh.load_scene(artifacts['glb']).extents == pytest.approx((20, 10, 20), abs=1e-5)
