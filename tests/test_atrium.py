import json
from dataclasses import replace
from itertools import product
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.atrium import Atrium, PRODUCT, SIZE, VARIANTS, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                seed=23, variant=VARIANTS[int(w > 6)]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_replay_growth_and_damage():
    req = BuildRequest(product=PRODUCT, width=8, height=5, depth=10,
                       seed=23, variant=VARIANTS[1], parameters={'rain-opening': 'broad'})
    architect = Atrium(req)
    doc = architect.compose()
    assert doc.fingerprint() == Atrium(req).compose().fingerprint()
    deep = Atrium(replace(req, depth=13)).compose()
    assert sum(p.role == 'tile' for p in deep.placements) > sum(p.role == 'tile' for p in doc.placements)
    assert Atrium(replace(req, depth=13)).layout() == architect.layout()
    assert Atrium(replace(req, parameters={'rain-opening': 'compact'})).layout() != architect.layout()
    assert any(Atrium(replace(req, seed=i)).compose().fingerprint() != doc.fingerprint()
               for i in range(2))
    member = next(p for p in doc.placements if p.role == 'rafter')
    plug = replace(next(p for p in doc.placements if p.role == 'paving'),
                   id='plug', position=(0, 3, 0))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != member.id]+[plug])
    assert {name for name, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'complete_rafters', 'open_rain_path'}


def test_cli_bundle(tmp_path):
    stem = tmp_path/'atrium'
    run = subprocess.run([sys.executable, '-m', 'cli', 'make', PRODUCT, '--width', '8',
                          '--height', '5', '--depth', '10', '--seed', '23', '--variant',
                          VARIANTS[1], '--bundle', str(stem), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).is_file() for path in summary['artifacts'].values())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((8, 5, 10), abs=1e-5)
