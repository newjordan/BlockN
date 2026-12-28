from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.ribvault import PRODUCT, SIZE, VARIANTS, RibVault, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[int(w > 5)], parameters={'rib-profile': 'bold'}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_replay_growth_and_damage():
    req = BuildRequest(product=PRODUCT, width=7, height=8, depth=15, seed=23)
    architect = RibVault(req)
    doc = architect.compose()
    assert doc.fingerprint() == RibVault(req).compose().fingerprint()
    assert len(RibVault(replace(req, depth=24)).layout()[1]) > len(architect.layout()[1])
    profiles = [RibVault(replace(req, parameters={'rib-profile': profile})).compose()
                for profile in ('slender', 'bold')]
    assert [next(p for p in d.placements if p.role == 'transverse').dimensions[2]
            for d in profiles] == pytest.approx([.21, .30])
    rib = next(p for p in doc.placements if p.role == 'diagonal')
    web = next(p for p in doc.placements if p.role == 'web')
    block = next(p for p in doc.placements if p.role == 'plinth')
    plug = replace(block, id='plug', position=(0, .17, 0))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id not in (rib.id, web.id)] + [plug])
    assert {name for name, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'complete_ribs', 'complete_webs', 'open_aisle'}


def test_cli_bundle(tmp_path):
    stem = tmp_path/'vault'
    run = subprocess.run([sys.executable, '-m', 'cli', 'make', PRODUCT, '--width', '7',
                          '--height', '8', '--depth', '15', '--seed', '23', '--variant', VARIANTS[1],
                          '--param', 'rib-profile=bold', '--bundle', str(stem), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size for path in summary['artifacts'].values())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((7, 8, 15), abs=1e-5)
