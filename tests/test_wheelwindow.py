import json
from dataclasses import replace
from itertools import product
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.wheelwindow import WheelWindow, PRODUCT, SIZE, VARIANTS, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                seed=23, variant=VARIANTS[int(w > 4)]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_replay_growth_and_damage():
    req = BuildRequest(product=PRODUCT, width=6, height=7, depth=.64,
                       seed=23, variant=VARIANTS[1], parameters={'wheel-rhythm': 'twelve-lights'})
    doc = WheelWindow(req).compose()
    assert doc.fingerprint() == WheelWindow(req).compose().fingerprint()
    assert doc.fingerprint() != WheelWindow(replace(req, seed=24)).compose().fingerprint()
    wide = WheelWindow(replace(req, width=8)).compose()
    assert sum(p.role == 'wall' for p in wide.placements) > sum(p.role == 'wall' for p in doc.placements)
    assert WheelWindow(replace(req, parameters={'wheel-rhythm': 'eight-lights'})).layout()[0] == 8
    _, radius, cy, _ = WheelWindow(req).layout()
    spoke = next(p for p in doc.placements if p.role == 'spoke')
    ring = next(p for p in doc.placements if p.role == 'ring')
    plug = replace(next(p for p in doc.placements if p.role == 'wall'), id='plug',
                   position=(radius*.67, cy+radius*.18, 0), dimensions=(.18, .18, .3))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id not in {spoke.id, ring.id}]+[plug])
    assert {name for name, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'complete_spoke', 'complete_ring', 'open_lights'}


def test_cli_bundle(tmp_path):
    stem = tmp_path/'wheel'
    run = subprocess.run([sys.executable, '-m', 'cli', 'make', PRODUCT, '--width', '6',
                          '--height', '7', '--depth', '.64', '--seed', '23', '--variant',
                          VARIANTS[1], '--param', 'wheel-rhythm=twelve-lights', '--bundle', str(stem), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).is_file() for path in summary['artifacts'].values())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((6, 7, .64), abs=1e-5)
