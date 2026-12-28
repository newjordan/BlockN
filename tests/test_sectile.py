from collections import Counter
import json
from dataclasses import replace
from itertools import product
from math import atan2
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.historic import roll_request
from core.architecture.sectile import PRODUCT, SIZE, Sectile, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_inlay_envelope(w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23)
    arch = Sectile(req)
    pitch, nx, nz = arch.layout()
    x, z = nx*pitch/2, nz*pitch/2
    edges = Counter()
    area = 0
    for _, _, _, poly in arch.panels(pitch, nx, nz):
        # Corner insets need not arrive in perimeter order.
        cx = sum(a for a, _ in poly)/len(poly)
        cz = sum(b for _, b in poly)/len(poly)
        poly = sorted(poly, key=lambda p: atan2(p[1]-cz, p[0]-cx))
        for (a, b), (c, e) in zip(poly, poly[1:]+poly[:1]):
            area += (a*e-b*c)/2
            assert abs(a) <= x+1e-9 and abs(b) <= z+1e-9
            if not ((abs(abs(a)-x) < 1e-9 and abs(a-c) < 1e-9)
                    or (abs(abs(b)-z) < 1e-9 and abs(b-e) < 1e-9)):
                edge = tuple(sorted(((round(a, 9), round(b, 9)), (round(c, 9), round(e, 9)))))
                edges[edge] += 1
    assert set(edges.values()) == {2}
    assert area == pytest.approx(4*x*z)
    result = build(req)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_rhythm_scaling_and_missing_or_duplicate_stone():
    req = BuildRequest(product=PRODUCT, width=2.4, depth=2.4, seed=23,
                       parameters={'inlay-rhythm': 'checkerboard'})
    arch = Sectile(req)
    pitch, nx, nz = arch.layout()
    assert Sectile(replace(req, width=7, depth=9)).layout()[0] == pitch
    assert Sectile(replace(req, width=7, depth=9)).layout()[1] > nx
    assert Sectile(replace(req, width=7, depth=9)).layout()[2] > nz
    assert len({Sectile(replace(req, seed=i)).layout()[0] for i in range(4)}) > 1
    assert roll_request(PRODUCT, 23) == roll_request(PRODUCT, 23)
    doc = arch.compose()
    assert doc.fingerprint() == Sectile(req).compose().fingerprint()
    panes = [p for p in doc.placements if p.role == 'octagonal_panel']
    assert {p.substance for p in panes} == {'marble', 'basalt'}
    light = Sectile(replace(req, parameters={'inlay-rhythm': 'light-field'})).compose()
    assert {p.substance for p in light.placements if p.role == 'octagonal_panel'} == {'marble'}
    tile = next(p for p in doc.placements if p.role == 'diamond_inset')
    for placements in ([p for p in doc.placements if p.id != tile.id],
                       [*doc.placements, replace(tile, id='duplicate')]):
        assert {code for code, ok, *_ in rule_checks(replace(doc, placements=placements), None)
                if not ok} == {'complete_stone_inlay'}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'marble-and-granite', '--param', 'inlay-rhythm=checkerboard',
                          '--bundle', str(tmp_path/'inlay'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((4, .18, 5), abs=1e-5)
