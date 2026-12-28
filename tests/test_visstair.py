import json
import math
import subprocess
import sys
from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.visstair import PRODUCT, SIZE, VARIANTS, ViceStair, rule_checks, tread_mesh


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_extreme_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_stair_rules():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'hand': 'clockwise'})
    arch = ViceStair(req)
    doc = arch.compose()
    assert doc.fingerprint() == ViceStair(req).compose().fingerprint()
    assert ViceStair(replace(req, height=8)).layout()[1] > arch.layout()[1]
    assert len({ViceStair(replace(req, seed=i)).layout()[1:4] for i in range(8)}) > 1
    mirrored = ViceStair(replace(req, parameters={'hand': 'counterclockwise'})).compose()
    treads = [p for p in doc.placements if p.role == 'tread']
    mirror_steps = [p for p in mirrored.placements if p.role == 'tread']
    for p, q in zip(treads, mirror_steps):
        assert p.position == pytest.approx((-q.position[0], q.position[1], q.position[2]))
    radius, _, rise, turn, _ = arch.layout()
    step = tread_mesh(radius, -math.pi/2, turn, 0, rise)
    assert step.is_volume and step.body_count == 1
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != treads[4].id])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {'continuous_stair'}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', VARIANTS[1], '--param', 'hand=counterclockwise',
                          '--bundle', str(tmp_path/'vice'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((3.8, 5.4, 3.8), abs=1e-5)
