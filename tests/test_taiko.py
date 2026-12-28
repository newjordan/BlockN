import numpy as np
from core.architecture import taiko as t
from core.architecture.timber_monuments import builder


def test_keyed_bearer():
    parts = list(t.cradle())
    beam = dict(parts)['bearer']
    assert beam.euler_number == -2 and beam.is_volume
    keys = [m for r,m in parts if r=='dog']
    legs = [m for r,m in parts if r=='standard']
    for leg in legs:
        assert leg.euler_number == 0
        assert np.allclose(leg.vertices[[4,6],1],beam.bounds[:,1])
    def locked():
        return len(keys)==2 and all(
            np.isclose(abs(k.centroid[0])-k.extents[0]/2,abs(l.centroid[0])+l.extents[0]/2)
            and k.bounds[0,1]<beam.bounds[0,1]<beam.bounds[1,1]<k.bounds[1,1]
            and all(np.isclose(beam.vertices[:,[0,2]],v[[0,2]]).all(1).any() for v in k.vertices)
            for k,l in zip(keys,legs))
    assert locked()
    keys[0].apply_translation([0,.2,0])
    assert not locked()
    keys.pop(0)
    assert not locked()


def test_lacing_and_seats():
    stock = list(t.drum())
    cords = [m for r,m in stock if r=='lace']
    assert len(cords)==48
    def continuous():
        ends = []
        for m in cords:
            axis = m.principal_inertia_vectors[0]
            dots = m.vertices @ axis
            ends.append([m.vertices[np.isclose(dots,d)].mean(0) for d in (dots.min(),dots.max())])
        return all(min(np.linalg.norm(x-y) for x in a for y in b)<1e-6
                   for a,b in zip(ends,ends[1:]+ends[:1]))
    assert continuous()
    cords[7].apply_translation([0,0,.3])
    assert not continuous()
    rims = [m for r,m in stock if r=='rim']
    seats = [m for r,m in stock if r=='bearer']
    def seated():
        return all(np.isclose(r.bounds[0,1],b.bounds[1,1]) and np.isclose(r.centroid[2],b.centroid[2])
                   for r,b in zip(rims,seats))
    assert seated()
    seats[0].apply_translation([0,-.1,0])
    assert not seated()


def test_ascent():
    steps = [m for r,m in t.ascent() if r=='tread']
    assert len(steps)==192
    def walkable():
        return np.allclose(np.diff([0]+[m.bounds[1,1] for m in steps]),18/192)
    assert walkable()
    steps[90].apply_translation([0,.14,0])
    assert not walkable()
    assert sum(r=='rim' for r,m in builder('taiko')())==4


def test_socket_courses():
    stones = [m for r,m in t.casing() if np.isclose(m.vertices[:,0].min(),0) and m.centroid[2]>8]
    tails = [m for r,m in t.ascent() if r=='needle'][::128]
    def fitted():
        intervals = sorted((m.bounds[0,1],m.bounds[1,1]) for m in stones+tails)
        return np.allclose([a[1] for a in intervals[:-1]],[a[0] for a in intervals[1:]])
    assert len(stones)>20 and fitted()
    tails[-1].apply_translation([0,-.1,0])
    assert not fitted()
