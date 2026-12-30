import numpy as np
from trimesh.creation import box
from core.architecture.acre_charnel import build, faults, route
from core.architecture.stone_routes import blocked


def continuous(ring):
    if set(ring) != set(range(144)):
        return False
    for i,vertices in ring.items():
        adjacent = ring[(i+1)%144]
        distance = np.linalg.norm(vertices[:,None]-adjacent,axis=2)
        if (distance.min(axis=1)<1e-5).sum()!=4:
            return False
    return True


def test_acre_terrace_bonds_and_spiral_damage():
    result = build()
    assert result.quality.status == 'pass'
    blocks = result.scene.blocks
    assert len(blocks)==len(result.document.placements)>=10000
    rings = [{} for _ in range(6)]
    stairs = [[] for _ in range(144)]
    for b in blocks:
        if 'belt' in b.parameters:
            j,k = b.parameters['belt']
            rings[j][k] = b.mesh.vertices
        if 'tread' in b.parameters:
            stairs[b.parameters['tread']].append(b.mesh.triangles)
    assert not list(faults(np.concatenate([b.mesh.triangles for b in blocks])))
    for ring in rings:
        assert continuous(ring)
        for i in range(144):
            original = ring.pop(i)
            assert not continuous(ring)
            ring[i] = original+[0,.15,0]
            assert not continuous(ring)
            ring[i] = original
    samples = list(route())
    for i,parts in enumerate(stairs):
        assert len(parts)==2
        tri = np.concatenate(parts)
        points = samples[3*i:3*i+3]
        assert not list(blocked(tri,points))
        for part in parts:
            assert list(blocked(part,points))
        for x,z,y in points:
            obstacle = box(extents=(.15,.4,.15)).apply_translation([x,y+1,z])
            assert list(blocked(np.concatenate([tri,obstacle.triangles]),[(x,z,y)]))
