from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.drawwell import BORES, PRODUCT, SIZE, DrawWell, rule_checks


@pytest.mark.parametrize('w,h,d,bore', list(product(*SIZE.values(), BORES)))
def test_envelope(w, h, d, bore):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'bore-profile': bore}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_bond_scaling_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'bore-profile': 'compact'})
    model = DrawWell(request)
    document = model.compose()
    assert document.fingerprint() == DrawWell(request).compose().fingerprint()
    assert model.layout()[0] != DrawWell(replace(request, seed=24)).layout()[0]
    assert model.layout()[1] < DrawWell(replace(request, parameters={'bore-profile': 'broad'})).layout()[1]
    wide = DrawWell(replace(request, width=4.8, depth=4.4))
    assert wide.layout() == model.layout()
    assert sum(p.role == 'apron' for p in wide.compose().placements) > sum(
        p.role == 'apron' for p in document.placements)
    ring = {(p.parameters['course'], p.parameters['joint']): p for p in document.placements if p.role == 'curb'}
    assert ring[0, 0].position[2] != ring[1, 0].position[2]

    def failures(placements):
        return {code for code, ok, *_ in rule_checks(replace(document, placements=placements), None) if not ok}

    for role, code in (('coping', 'drawwell_stone_bond'), ('drum', 'drawwell_windlass')):
        removed = next(p for p in document.placements if p.role == role)
        assert failures([p for p in document.placements if p != removed]) == {code}
    stone = ring[0, 0]
    plug = replace(stone, position=(0, .24, 0))
    assert failures([plug if p == stone else p for p in document.placements]) == {'drawwell_clear_bore'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'sandstone-and-oak', '--param', 'bore-profile=broad',
                          '--bundle', str(tmp_path/'well'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((3.4, 2.65, 3.1), abs=1e-5)
