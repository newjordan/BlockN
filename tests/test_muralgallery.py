from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.muralgallery import MuralGallery, PRODUCT, SIZE, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), ('narrow', 'broad'))))
def test_envelope(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'reveal-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_splay_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'reveal-profile': 'broad'})
    arch = MuralGallery(request)
    bays, _, mouth = arch.layout()
    assert MuralGallery(replace(request, depth=13.2)).layout()[0] > bays
    assert len({MuralGallery(replace(request, depth=5.2, seed=i)).layout()[0] for i in range(20)}) > 1
    doc = arch.compose()
    assert doc.fingerprint() == MuralGallery(request).compose().fingerprint()
    reveal = next(p for p in doc.placements if p.role == 'reveal' and p.parameters['side'] == 1)
    _, pitch, _ = arch.layout()
    center = -arch.d/2+pitch/2
    # Local mesh vertices are normalized to the placement dimensions.
    # Measure world-space edges from the compiled solid instead of relying on encoding.
    result = build(request)
    block = next(b for b in result.scene.blocks if b.parameters.get("primitive_id") == reveal.id)
    coords = block.mesh.vertices
    for x, opening in ((arch.w/2-.81, mouth), (arch.w/2, .19)):
        assert min(v[2] for v in coords if abs(v[0]-x) < 1e-6) == pytest.approx(center+opening/2)
    lintel = next(p for p in doc.placements if p.role == 'lintel')
    plug = replace(lintel, id='plug', role='wall', position=(arch.w/2-.08, 1.4, center),
                   dimensions=(.1, .3, .12))
    for placements, code in (([p for p in doc.placements if p != reveal], 'gallery_reveals'),
                             ([p for p in doc.placements if p != lintel], 'gallery_lintels'),
                             ([*doc.placements, plug], 'gallery_clear_voids')):
        assert {c for c, ok, *_ in rule_checks(replace(doc, placements=placements), None) if not ok} == {code}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'golden-sandstone', '--param', 'reveal-profile=broad',
                          '--bundle', str(tmp_path/'gallery'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((2.8, 3.2, 8.4), abs=1e-5)
