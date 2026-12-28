from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.blackhouse import Blackhouse, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized


def request(w=6, h=4.25, d=12, profile=PROFILES[0], variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                        variant=variant, parameters={'lashings': profile})


@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
def test_geometry(w, h, d, profile, variant):
    doc = Blackhouse(request(w, h, d, profile, variant)).compose()
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2), abs=1e-6)
    assert hi == pytest.approx((w/2, h, d/2), abs=1e-6)
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    roof = [p for p in doc.placements if p.role == 'thatch']
    assert {p.parameters.get('hip') for p in roof} == {-1, 1, None}
    assert max(abs(p.position[0])+p.dimensions[0]/2 for p in roof) < w/2-.6


def test_growth_reroll_and_damage():
    req = request()
    doc = Blackhouse(req).compose()
    assert doc.fingerprint() == Blackhouse(req).compose().fingerprint()
    layout = lambda r: Blackhouse(r).layout()
    assert len(layout(request(d=16))[-2]) > len(layout(req)[-2])
    assert len(layout(request(profile=PROFILES[1]))[-2]) < len(layout(req)[-2])
    assert len({layout(replace(req, seed=i))[2] for i in range(6)}) > 1
    assert len({roll_request(PRODUCT, i).depth for i in range(6)}) > 1
    weight = next(p for p in doc.placements if p.role == 'weight')
    x, _, *_, door = layout(req)
    shifted = replace(weight, position=(-x+.3, 1., door))
    damaged = replace(doc, placements=[shifted if p.id == weight.id else p for p in doc.placements])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'blackhouse_weighted_lashings', 'blackhouse_open_entry'}


def test_cli_export(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                             '--variant', VARIANTS[1], '--param', 'lashings=close-lashings',
                             '--bundle', str(tmp_path/'blackhouse'), '--json-summary'],
                            check=True, capture_output=True, text=True, timeout=40)
    assert not result.stderr
    summary = json.loads(result.stdout)
    assert summary['quality'] == 'pass' and summary['architect'] == 'blackhouse'
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    assert all(Path(path).stat().st_size for path in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((6, 4.25, 12), abs=1e-5)
