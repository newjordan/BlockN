import json
from dataclasses import replace
from itertools import product
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.bellcote import Bellcote, PRODUCT, SIZE, VARIANTS, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), ('drop', 'lancet'))))
def test_envelope(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[w > 3.2], parameters={'arch-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_replay_growth_casting_and_damage():
    req = BuildRequest(product=PRODUCT, width=4.4, height=4.8, depth=1.25, seed=23)
    architect = Bellcote(req)
    doc = architect.compose()
    assert doc.fingerprint() == Bellcote(req).compose().fingerprint()
    assert architect.layout() != Bellcote(replace(req, seed=24)).layout()
    assert len(Bellcote(replace(req, height=6)).compose().placements) > len(doc.placements)
    bell = next(p for p in doc.placements if p.role == 'bell')
    assert bell.substance == 'bell-bronze'
    mesh = trimesh.Trimesh(vertices=bell.parameters['vertices'], faces=bell.parameters['faces'])
    assert mesh.is_volume
    # At the rim, the radial inner vertices leave the center of the mouth empty.
    rim = [(x*x+z*z)**.5 for x, y, z in mesh.vertices if y < -.499]
    assert min(rim) == pytest.approx(.41)
    assert max(rim) == pytest.approx(.50)
    bays, *_ = architect.layout()
    sill = next(p for p in doc.placements if p.role == 'sill')
    missing = {next(p.id for p in doc.placements if p.role == role)
               for role in ('voussoir', 'bell', 'headstock')}
    plug = replace(sill, id='plug', position=(bays[0], .41, 0), dimensions=(.18, .18, .25))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id not in missing]+[plug])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'complete_voussoir', 'complete_bell', 'complete_headstock', 'clear_bell_openings'}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--width', '4.4',
                          '--height', '4.8', '--depth', '1.25', '--seed', '23', '--variant',
                          VARIANTS[1], '--param', 'arch-profile=lancet', '--bundle', str(tmp_path/'bellcote'),
                          '--json-summary'], capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size for path in summary['artifacts'].values())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((4.4, 4.8, 1.25), abs=1e-5)
