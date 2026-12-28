import json
from dataclasses import replace
from itertools import product
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.machicolation import Machicolation, PRODUCT, SIZE, VARIANTS, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                seed=23, variant=VARIANTS[int(w > 3)]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_replay_growth_and_damage():
    req = BuildRequest(product=PRODUCT, width=3.4, height=8.6, depth=13.5,
                       seed=23, variant=VARIANTS[1])
    architect = Machicolation(req)
    doc = architect.compose()
    assert doc.fingerprint() == Machicolation(req).compose().fingerprint()
    stations = architect.layout()
    assert len(Machicolation(replace(req, depth=26)).layout()) > len(stations)
    assert any(Machicolation(replace(req, seed=i)).layout() != stations for i in range(10))
    member = next(p for p in doc.placements if p.role == 'corbel')
    assert member.substance == 'sandstone'
    plug = replace(member, id='plug', role='deck', dimensions=(.15, .15, .15),
                   position=(-req.width/2+.65, req.height-1.6, sum(stations[:2])/2))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != member.id]+[plug])
    assert {name for name, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'corbel_stacks', 'open_wall_walk'}


def test_cli_bundle(tmp_path):
    stem = tmp_path/'curtain'
    run = subprocess.run([sys.executable, '-m', 'cli', 'make', PRODUCT, '--width', '3.4',
                          '--height', '8.6', '--depth', '13.5', '--seed', '23', '--variant',
                          VARIANTS[1], '--bundle', str(stem), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).is_file() for path in summary['artifacts'].values())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((3.4, 8.6, 13.5), abs=1e-5)
