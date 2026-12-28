from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.choirscreen import ChoirScreen, PRODUCT, SIZE, rule_checks


@pytest.mark.parametrize('profile', ('drop', 'lancet'))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_screen_extremes(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'arch-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_scaling_replay_and_mutations():
    req = BuildRequest(product=PRODUCT, width=3.6, seed=23, parameters={'arch-profile': 'lancet'})
    arch = ChoirScreen(req)
    pitch, count, _, _, spring, _, sill = arch.layout()
    assert ChoirScreen(replace(req, width=12)).layout()[1] > count
    assert len({ChoirScreen(replace(req, width=7.8, seed=i)).layout()[1] for i in range(16)}) > 1
    doc = arch.compose()
    assert doc.fingerprint() == ChoirScreen(req).compose().fingerprint()
    stone = next(p for p in doc.placements if p.role == 'voussoir')
    plug = replace(stone, id='plug', role='jamb', block_type='CUBE', parameters={},
                   position=(-arch.w/2+.5*pitch, (spring+sill)/2, 0), dimensions=(.2, .2, .2))
    for placements, code in (([p for p in doc.placements if p != stone], 'complete_arch_rings'),
                             ([*doc.placements, plug], 'clear_lancets')):
        assert {c for c, ok, *_ in rule_checks(replace(doc, placements=placements), None) if not ok} == {code}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'honey-sandstone', '--param', 'arch-profile=lancet',
                          '--bundle', str(tmp_path/'screen'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((7.8, 3.6, .62), abs=1e-5)
