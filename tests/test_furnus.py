from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.furnus import Furnus, MOUTHS, PRODUCT, SIZE, rule_checks


@pytest.mark.parametrize('w,h,d,mouth', list(product(*SIZE.values(), MOUTHS)))
def test_envelope(w, h, d, mouth):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'loading-mouth': mouth}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_shell_growth_and_replay():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'loading-mouth': MOUTHS[0]})
    oven = Furnus(request)
    doc = oven.compose()
    assert doc.fingerprint() == Furnus(request).compose().fingerprint()
    assert Furnus(replace(request, seed=24)).layout()[0] != oven.layout()[0]
    pieces = list(oven.shell(*oven.layout()))
    assert all(m.is_volume for _, _, _, m in pieces)
    tall = Furnus(replace(request, height=2.8))
    assert tall.layout()[0] == oven.layout()[0]
    assert len(list(tall.shell(*tall.layout()))) > len(pieces)
    wide = Furnus(replace(request, parameters={'loading-mouth': MOUTHS[1]}))
    lintel = next(m for role, _, _, m in pieces if role == 'mouth_lintel')
    wider = next(m for role, _, _, m in wide.shell(*wide.layout()) if role == 'mouth_lintel')
    assert wider.extents[0] > lintel.extents[0]


def test_missing_shell_and_blocked_loading_path():
    oven = Furnus(BuildRequest(product=PRODUCT, seed=23))
    doc = oven.compose()
    _, spring, _, _ = oven.layout()
    roof = next(p for p in doc.placements if p.role == 'crown')
    slab = next(p for p in doc.placements if p.role == 'hearth')
    blocker = replace(slab, id='blocker', position=(0, spring+.12, -oven.d/2+.2))
    for placements, code in (([p for p in doc.placements if p != roof], 'furnus_shell'),
                             ([*doc.placements, roof], 'furnus_shell'),
                             ([*doc.placements, blocker], 'furnus_loading_path')):
        assert [name for name, ok, *_ in rule_checks(replace(doc, placements=placements), None)
                if not ok] == [code]


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'limestone-and-buff-brick', '--param', 'loading-mouth=wide-mouth',
                          '--bundle', str(tmp_path/'oven'), '--json-summary'], capture_output=True,
                         text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert not run.stderr
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((3.4, 2.1, 3.8), abs=1e-5)
