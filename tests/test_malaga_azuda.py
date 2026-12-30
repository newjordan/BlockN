import numpy as np
from trimesh.creation import box
from core.architecture.malaga_azuda import build, faults, route
from core.architecture.stone_routes import blocked


def bonded(parts, closed):
    if any(v is None for v in parts):
        return False
    for a,b in zip(parts,parts[1:]+parts[:int(closed)]):
        if (np.linalg.norm(a[:,None]-b,axis=2)<1e-5).sum()!=4:
            return False
    return True


def test_star_wheel_and_gate_damage():
    result = build()
    assert result.quality.status=='pass'
    blocks = result.scene.blocks
    assert len(blocks)==len(result.document.placements)>=10000
    assert not list(faults(np.concatenate([b.mesh.triangles for b in blocks])))
    ribs = [[None]*32 for _ in range(8)]
    hoops = {s:[None]*32 for s in (-1,1)}
    steps = [[] for _ in range(40)]
    keys = []
    for block in blocks:
        p = block.parameters
        for tag,groups in [('rib',ribs),('shroud',hoops)]:
            if tag in p:
                i,j = p[tag]
                groups[i][j] = block.mesh.vertices
        if 'tread' in p:
            steps[p['tread']].append(block.mesh.triangles)
        if p.get('keystone') and p['opening_id'].startswith('leat.'):
            keys.append(p['opening_id'])
    assert len(keys)==54 and len(set(keys))==18
    for group,closed in [(r,False) for r in ribs]+[(h,True) for h in hoops.values()]:
        assert bonded(group,closed)
        for j,v in enumerate(group):
            group[j] = None
            assert not bonded(group,closed)
            group[j] = v+[.2,0,0]
            assert not bonded(group,closed)
            group[j] = v
    samples = list(route())
    for i,parts in enumerate(steps):
        points = samples[i::80]
        tri = np.concatenate(parts)
        assert not list(blocked(tri,points))
        for x,z,y in points:
            obstacle = box(extents=(.2,.4,.2)).apply_translation([x,y+1,z])
            assert list(blocked(np.concatenate([tri,obstacle.triangles]),[(x,z,y)]))
            hole = [p for p in parts if p[:,:,0].min()>x or p[:,:,0].max()<x]
            assert list(blocked(np.concatenate(hole),[(x,z,y)]))
