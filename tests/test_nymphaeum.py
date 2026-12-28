import json
from dataclasses import replace
from itertools import product
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.nymphaeum import Nymphaeum, PRODUCT, SIZE, VARIANTS, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                seed=23, variant=VARIANTS[int(w > 8)]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_replay_growth_and_damage():
    req = BuildRequest(product=PRODUCT, width=12, height=5, depth=6,
                       seed=23, variant=VARIANTS[1], parameters={'niche-rhythm': 'compact'})
    architect = Nymphaeum(req)
    doc = architect.compose()
    assert doc.fingerprint() == Nymphaeum(req).compose().fingerprint()
    assert len(Nymphaeum(replace(req, width=18)).layout()) > len(architect.layout())
    assert len(Nymphaeum(replace(req, parameters={'niche-rhythm': 'broad'})).layout()) < len(architect.layout())
    layouts = {tuple(Nymphaeum(replace(req, seed=i, parameters={})).layout()) for i in range(12)}
    assert len(layouts) == 2
    member = next(p for p in doc.placements if p.role == 'jet')
    plug = replace(member, id='plug', role='paving', dimensions=(.1, .04, .1),
                   position=(0, 1.4, req.depth/2-1.1))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != member.id]+[plug])
    assert {name for name, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'outlets', 'open_water_path'}


def test_cli_bundle(tmp_path):
    stem = tmp_path/'fountain'
    run = subprocess.run([sys.executable, '-m', 'cli', 'make', PRODUCT, '--width', '12',
                          '--height', '5', '--depth', '6', '--seed', '23', '--variant',
                          VARIANTS[1], '--param', 'niche-rhythm=broad', '--bundle', str(stem), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).is_file() for path in summary['artifacts'].values())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((12, 5, 6), abs=1e-5)
