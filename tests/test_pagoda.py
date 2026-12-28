import numpy as np
import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.pagoda import rule_checks


@pytest.mark.parametrize('variant', ['three-storey', 'five-storey'])
def test_broken_chain(variant):
    result = build(BuildRequest(product='japanese-pagoda', variant=variant, detail='concept'))
    assert result.quality.status == 'pass'
    doc = result.document

    def seated():
        return dict((key, ok) for key, ok, *_ in rule_checks(doc, None))['bracket_bearings']

    assert seated()
    for joint in ('daito', 'makito', 'hijiki'):
        part = next(p for p in doc.placements if p.parameters.get('joint') == joint)
        doc.placements.remove(part)
        assert not seated()
        doc.placements.append(part)
    for p in doc.placements:
        if p.role == 'eave_purlin' and p.parameters['storey'] == 1:
            x, y, z = p.position
            p.position = (x, y+.2, z)
    assert not seated()


def test_reloaded_flying_feet(tmp_path):
    result = build(BuildRequest(product='japanese-pagoda', variant='five-storey', detail='standard', seed=41))
    path = tmp_path/'pagoda.glb'
    export_mesh_artifact(result.scene, path)
    scene = trimesh.load_scene(path, process=False)
    check_frame_glb(scene)

    def vertices(node):
        matrix, key = scene.graph[node]
        return np.unique(trimesh.transform_points(scene.geometry[key].vertices, matrix), axis=0)

    # The two top corners across the purlin section straddle each ray;
    # their midpoint must coincide with the flying rafter's inner bottom edge.
    feet = []
    for k in range(5):
        rafters = [vertices(p.id) for p in result.document.placements if p.parameters.get('storey') == k
                   and p.parameters.get('construction') == 'hien-daruki']
        radius = min(np.abs(v[:, [0, 2]]).max(axis=1).min() for v in rafters)
        for v in rafters:
            end = v[np.isclose(np.abs(v[:, [0, 2]]).max(axis=1), radius)]
            if len(end):
                feet.append(end[end[:, 1].argsort()[:2]].mean(axis=0))
    seats = np.vstack([vertices(n) for n in scene.graph.nodes_geometry if '.eave_purlin.' in n])
    print(len(feet), "flying feet")
    assert len(feet) > 400
    for foot in feet:
        corners = seats[np.isclose(seats[:, 1], foot[1], atol=1e-5)]
        near = np.unique(corners[np.linalg.norm(corners-foot, axis=1) < .15], axis=0)
        assert len(near) == 2
        np.testing.assert_allclose(near.mean(axis=0), foot, atol=1e-5)


@pytest.mark.parametrize('variant', ['three-storey', 'five-storey'])
def test_transverse_frame_damage(variant):
    from core.architecture.pagoda import build_document
    doc = build_document(BuildRequest(product='japanese-pagoda', variant=variant, detail='concept'))

    def failures():
        return {key for key, ok, *_ in rule_checks(doc, None) if not ok}

    assert not failures()
    for role in ('wall_seat', 'cross_beam', 'strut', 'foundation_stone', 'hari seat'):
        part = next(p for p in doc.placements if role in (p.role, p.parameters.get('joint')))
        doc.placements.remove(part)
        expected = 'continuous_central_pillar' if role == 'foundation_stone' else 'roof_frame'
        assert expected in failures()
        doc.placements.append(part)
    beam = next(p for p in doc.placements if p.parameters.get('joint') == 'hari')
    beam.position = (0, beam.position[1], 0)
    assert {'free_mast', 'roof_frame'} <= failures()


def check_frame_glb(scene):
    from scipy.spatial import cKDTree
    seats, ends = [], []
    clearance = float('inf')
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        v = np.unique(trimesh.transform_points(scene.geometry[key].vertices, matrix), axis=0)
        if any(f'.{role}.' in node for role in ('cross_beam', 'collar', 'strut', 'inner_post', 'head_plate')):
            clearance = min(clearance, max(np.maximum(v.min(0), -v.max(0))[[0, 2]])-.35)
        if '.wall_seat.' in node:
            for axis in (0, 2):
                for sign in (-1, 1):
                    # Group the two arrises by their common plan ray.
                    side = v[sign*v[:, axis] > 0]
                    side = side[abs(side[:, axis]) >= abs(side[:, 2-axis]) - 1e-5]
                    if len(side) != 8:
                        continue
                    top = side[side[:, 1].argsort()[-4:]]
                    ordered = top[np.argsort(top[:, 2-axis]/top[:, axis])]
                    seats.extend(ordered.reshape(2, 2, 3).mean(1))
        if '.rafter.' in node:
            radius = abs(v[:, [0, 2]]).max(1)
            inner = v[np.isclose(radius, radius.min())]
            ends.append(inner[inner[:, 1].argsort()[:2]].mean(0))
    hits = cKDTree(seats).query(ends)[0] < 1e-5
    print(sum(hits), 'wall bearings; conservative mast gap', clearance)
    assert clearance > .1 and np.isfinite(clearance)
    assert sum(hits) == 464
