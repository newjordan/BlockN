from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.piscina import PRODUCT, SIZE, Piscina, rule_checks


@pytest.mark.parametrize('w,h,d,order', list(product(*SIZE.values(), ('drop', 'lancet'))))
def test_envelope(w, h, d, order):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'arch-profile': order}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_layout_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'arch-profile': 'drop'})
    model = Piscina(request)
    document = model.compose()
    assert document.fingerprint() == Piscina(request).compose().fingerprint()
    assert model.layout()[0] != Piscina(replace(request, seed=24)).layout()[0]
    assert Piscina(replace(request, height=3.2)).layout() == model.layout()
    assert Piscina(replace(request, parameters={'arch-profile': 'lancet'})).layout()[1] > model.layout()[1]
    bowl = model.bowl()
    assert bowl.is_watertight and bowl.volume > 0
    # Flatten the triangles and measure their clearance from the bore axis.
    import numpy as np
    triangles = bowl.triangles.copy()
    triangles[:, :, 1] = 0
    axis = np.tile((0, 0, -model.d/2+.23), (len(triangles), 1))
    # Drop vertical faces, which project to degenerate triangles.
    a, b, c = triangles.transpose(1, 0, 2)
    valid = np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-10
    nearest = trimesh.triangles.closest_point(triangles[valid], axis[valid])
    assert np.min(np.linalg.norm(nearest-axis[valid], axis=1)) > .025
    for role, code in (('basin', 'piscina_basin_fit'), ('voussoir', 'piscina_arch_ring')):
        member = next(p for p in document.placements if p.role == role)
        broken = replace(document, placements=[p for p in document.placements if p != member])
        assert {name for name, ok, *_ in rule_checks(broken, None) if not ok} == {code}
    stone = next(p for p in document.placements if p.role == 'jamb')
    plug = replace(stone, id='plug', position=(0, .84, -model.d/2+.23), dimensions=(.05, .03, .05))
    blocked = replace(document, placements=[*document.placements, plug])
    assert {name for name, ok, *_ in rule_checks(blocked, None) if not ok} == {'piscina_clear_outlet'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'honey-sandstone', '--param', 'arch-profile=lancet',
                          '--bundle', str(tmp_path/'piscina'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((1.55, 2.45, .77), abs=1e-5)
