"""Section geometry, SVG provenance and consistency with the seeded CLI."""
from math import pi
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import trimesh

from cli import _request_from_args, build_parser, main
from core.architecture import build, export_section, roll_request, section_svg
from core.architecture.projection import raster
from core.architecture.section import _contours


def test_slice_has_true_inner_and_outer_boundaries():
    tube = trimesh.creation.annulus(r_min=.5, r_max=1., height=3., sections=64)
    cuts = _contours(tube, 2, 0., 0, 1)
    assert len(cuts) == 2
    areas = []
    for loop in cuts:
        areas.append(abs(sum(x * b - y * a for (x, y), (a, b) in zip(loop, loop[1:] + loop[:1]))) / 2)
    assert max(areas) - min(areas) == pytest.approx(.75 * pi, rel=.002)
    # An exact bed cuts only the member on the positive side of the plane.
    assert _contours(tube, 2, 1.5, 0, 1) == []
    assert len(_contours(tube, 2, -1.5, 0, 1)) == 2


def test_zbuffer_clips_samples_not_whole_triangles():
    faces = np.array([[[0, 0, -1], [6, 0, -1], [0, 6, -1]],
                      [[0, 0, 0], [6, 0, 6], [0, 6, 0]]], dtype=float)
    depth, index = raster(faces, 7, 7, clip=2.5)
    assert index[1, 1] == 1 and depth[1, 1] == pytest.approx(1)
    assert index[1, 4] == 0 and depth[1, 4] == -1
    assert index[6, 6] == -1


def test_cut_retains_ids_and_does_not_edit_source(tmp_path, capsys):
    result = build({'product': 'wall', 'width': 6, 'height': 3, 'depth': .3, 'seed': 32})
    before = result.document.fingerprint()
    svg = section_svg(result, 'y', 1.01, context=False)
    assert result.document.fingerprint() == before
    assert 'image/png' not in svg
    expect = {p.id for p, block in zip(result.document.placements, result.scene.blocks)
              if block.mesh.bounds[0, 1] <= 1.01 < block.mesh.bounds[1, 1]}
    actual = {tag.get('data-id') for tag in ET.fromstring(svg).iter() if tag.get('class') == 'piece'}
    assert actual and actual == expect
    out = tmp_path / 'wall.svg'
    assert main(['section', 'wall', '--seed', '32', '--width', '6', '--height', '3', '--depth', '.3',
                 '--at', '1.01', '--cut-only', '--out', str(out)]) == 0
    assert capsys.readouterr().out == f'{out}\n' and out.read_text() == svg
    for height in (32., float('nan')):
        with pytest.raises(ValueError, match='cut must'):
            export_section(result, out, at=height)
        assert out.read_text() == svg


@pytest.mark.parametrize('product', ['orrery-citadel', 'rainbell-harbour'])
def test_cli_randomization_retains_roll_and_overrides_individual_parameters(product):
    sampled = roll_request(product, 54)
    args = ['make', product, '--seed', '54', '--randomize']
    parser = build_parser()
    assert _request_from_args(parser.parse_args(args)).parameters == sampled.parameters
    key = 'phase' if product == 'orrery-citadel' else 'twist'
    pinned = _request_from_args(parser.parse_args(args + ['--param', f'{key}=0']))
    assert pinned.parameters == {**sampled.parameters, key: 0}
