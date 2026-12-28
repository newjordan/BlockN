from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.exedra import Exedra, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[PROFILES.index(profile)],
                                parameters={'seat-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_radial_bond_and_forecourt():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'seat-profile': 'deep-seat'})
    model = Exedra(request)
    doc = model.compose()
    assert doc.fingerprint() == Exedra(request).compose().fingerprint()
    assert model.layout()[0] != Exedra(replace(request, seed=24)).layout()[0]
    assert Exedra(replace(request, width=8.4, depth=6.4)).layout()[3] > model.layout()[3]
    for role, _, _, mesh in model.radial_members():
        assert mesh.is_watertight and mesh.volume > 0
        if role == 'seat':
            assert mesh.bounds[1, 1] == pytest.approx(.59)

    def failures(placements):
        return {code for code, ok, *_ in rule_checks(replace(doc, placements=placements), None) if not ok}

    stone = next(p for p in doc.placements if p.role == 'seat')
    assert failures([p for p in doc.placements if p.id != stone.id]) == {'exedra_radial_bond'}
    slab = next(p for p in doc.placements if p.role == 'paving')
    raised = replace(slab, position=(slab.position[0], .5, slab.position[2]))
    assert failures([raised if p.id == slab.id else p for p in doc.placements]) == {'exedra_open_forecourt'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', VARIANTS[1], '--param', 'seat-profile=deep-seat',
                          '--bundle', str(tmp_path/'exedra'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((5.6, 1.38, 4.2), abs=1e-5)
