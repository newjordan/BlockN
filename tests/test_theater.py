from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.theater import PRODUCT, SIZE, VARIANTS, Theater, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelope(w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                       variant=VARIANTS[int(w > 24)], parameters={'cavea-rhythm': 'five-aisles'})
    radius, _, _, _, inner, aisles = Theater(req).layout()
    for _, _, angles in Theater(req).bays(inner, aisles, radius):
        assert all(b > a for a, b in zip(angles, angles[1:]))
    result = build(req)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_replay_growth_and_damage():
    req = BuildRequest(product=PRODUCT, width=30, height=4.6, depth=27, seed=23,
                       parameters={'cavea-rhythm': 'three-aisles'})
    c = Theater(req)
    doc = c.compose()
    assert doc.fingerprint() == Theater(req).compose().fingerprint()
    assert Theater(replace(req, height=5.6)).layout()[2] > c.layout()[2]
    assert Theater(replace(req, parameters={'cavea-rhythm': 'five-aisles'})).layout()[-1] == 5
    assert {Theater(replace(req, seed=i, parameters={})).layout()[-1] for i in range(12)} == {3, 5}
    stair = next(p for p in doc.placements if p.role == 'stair')
    stage = next(p for p in doc.placements if p.role == 'stage')
    plug = replace(stage, id='plug', position=(0, .5, c.layout()[1]+.3))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != stair.id] + [plug])
    assert {name for name, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'cavea_modules', 'open_orchestra'}


def test_cli_bundle(tmp_path):
    stem = tmp_path/'theater'
    run = subprocess.run([sys.executable, '-m', 'cli', 'make', PRODUCT, '--width', '30',
                          '--height', '4.6', '--depth', '27', '--seed', '23', '--variant', VARIANTS[1],
                          '--param', 'cavea-rhythm=three-aisles', '--bundle', str(stem), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size for path in summary['artifacts'].values())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((30, 4.6, 27), abs=1e-5)
