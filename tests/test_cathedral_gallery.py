import numpy as np
import pytest
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral
from core.architecture.compiler import compile_document


def supported(flags, brackets):
    for flag in flags:
        lo,hi = flag.bounds
        seats = []
        for m in brackets:
            top = m.vertices[np.isclose(m.vertices[:,1],lo[1])]
            if len(top) and np.ptp(top[:,0]) > 1.4:
                a,b = top[:,2].min(),top[:,2].max()
                if min(b,hi[2])-max(a,lo[2]) > .14:
                    seats.append((a+b)/2)
        if not seats or not min(seats) < flag.centroid[2] < max(seats):
            return False
    return True


@pytest.mark.parametrize('sign',[-1,1])
def test_gallery(sign):
    c = Cathedral(BuildRequest(product='gothic-cathedral',parameters={'gallery':True}))
    for z in (0,3.14):
        c.gallery_bay(sign,z,z+3.14)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    def members(part):
        return [b.mesh for b in blocks if b.parameters.get('register')=='gallery_'+part]
    flags, brackets = members('flag'), members('corbel')
    assert all(m.is_volume for m in brackets)
    assert supported(flags, brackets)
    for m in brackets:
        assert not supported(flags,[b for b in brackets if b is not m])
    brackets[1].apply_translation([0,-.12,0])
    assert not supported(flags,brackets)
    assert np.isclose(sum(m.extents[2] for m in flags),6.28)


def test_cantors_circuit_damage():
    from core.architecture.high_walk import circuit, clear
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'high_walk':True}))
    circuit(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert clear(boxes)
    rings = {}
    for i,b in enumerate(blocks):
        p = b.parameters
        if p.get('step') == 28:
            assert not clear(np.delete(boxes,i,axis=0))
        if p.get('unit') == 'keyed':
            assert b.mesh.is_volume
            rings.setdefault((*p['bay'],p['ring']),[]).append(b.mesh.vertices)
    assert len(rings)==36
    def bonded(parts):
        return all((np.linalg.norm(a[:,None]-b,axis=2).min(axis=1)<1e-5).sum()>=4
                   for a,b in zip(parts,parts[1:]))
    for parts in rings.values():
        assert len(parts)==17 and bonded(parts) and not bonded(parts[:8]+parts[9:])
    for x,y,z in [(0,11,-18),(0,11,16),(3.55,11,6),(-3.55,11,6),(2.04,6,-9),(-2.04,6,-9)]:
        p = np.array([x,y,z])
        assert not clear([*boxes,[p-.25,p+.25]])


def test_judgment_damage():
    from core.architecture.judgment import porch, clear
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'judgment':True}))
    porch(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert clear(boxes)
    rings = {}
    steps = set()
    for i,b in enumerate(blocks):
        p = b.parameters
        if 'treasury_step' in p:
            steps.add(p['treasury_step'])
        if p.get('register')=='judgment':
            assert b.mesh.is_volume
            rings.setdefault((p['spring'],p['ring']),[]).append(b.mesh.vertices)
    assert steps == set(range(40))
    for step in (0,19,39):
        assert not clear([box for box,b in zip(boxes,blocks) if b.parameters.get('treasury_step')!=step])
    assert len(rings)==48
    def bonded(parts):
        return all((np.linalg.norm(a[:,None]-b,axis=2).min(axis=1)<1e-5).sum()>=4
                   for a,b in zip(parts,parts[1:]))
    for parts in rings.values():
        assert len(parts)==21 and bonded(parts) and not bonded(parts[:10]+parts[11:])
    for x,y,z in [(30,1,0),(28,2,0),(21,2,0),(24,5,4.7),(17.32,8,3.4),(24,9,0)]:
        p = np.array([x,y,z+c.cross])
        assert not clear([*boxes,[p-.25,p+.25]])


def test_song_school_damage():
    from core.architecture.song_school import school, faults
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'song_school':True}))
    school(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    # The host transept terrace and gallery continue the two visitor paths.
    boxes = np.vstack((boxes,[[[-16.32,0,4],[-14,.45,7]],[[-4.35,10.12,4],[-3,10.45,7]]]))
    assert not list(faults(boxes,c.cross))
    stones = {b.parameters['song_vault']: b.mesh for b in blocks if 'song_vault' in b.parameters}
    assert len(stones)==1000 and all(m.is_volume for m in stones.values())
    assert len({b.parameters['stall'] for b in blocks if 'stall' in b.parameters})==32
    def joined(a,b):
        return (np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(axis=1)<1e-5).sum()>=4
    for j in range(40):
        assert all(joined(stones[j,i],stones[j,i+1]) for i in range(24))
        assert not joined(stones[j,11],stones[j,13])
    for i in (0,27,55):
        k = [k for k,b in enumerate(blocks) if b.parameters.get('song_step')==i]
        assert list(faults(np.delete(boxes,k,axis=0),c.cross))
    for x,y,u in [(-31,1,0),(-41,1,2),(-32,6,3.5),(-23,11,2),(-18,11,0),(-6,11,0)]:
        p = np.array([x,y,c.cross+u])
        assert list(faults([*boxes,[p-.2,p+.2]],c.cross))


def test_galilee_damage():
    from core.architecture.galilee import porch, faults, WEST
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'galilee':True}))
    porch(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(boxes))
    assert len({b.parameters['pipe'] for b in blocks if 'pipe' in b.parameters})==35
    rings = {}
    for b in blocks:
        if 'galilee_key' in b.parameters:
            x,spring,j,i = b.parameters["galilee_key"]
            assert b.mesh.is_volume
            rings.setdefault((x,spring,j),{})[i] = b.mesh.vertices
    assert len(rings)==104
    def joined(a,b):
        return (np.linalg.norm(a[:,None]-b,axis=2).min(axis=1)<1e-5).sum()>=4
    for stones in rings.values():
        assert all(joined(stones[i],stones[i+1]) for i in range(20))
        assert not joined(stones[9],stones[11])
    for s in (-1,1):
        for i in (0,20,39):
            keep = [b.parameters.get('loft_step')!=(s,i) for b in blocks]
            assert list(faults(boxes[keep]))
    for x,y,u in [(0,1,5),(3.25,1,17),(-6,1,17),(9,1,12),(-9,1,14),
                  (4.5,5,8),(-4.5,5,8),(0,9,5),(2,9,1.85)]:
        p = np.array([x,y,WEST+u])
        assert list(faults([*boxes,[p-.2,p+.2]]))
