"""Mesh-only Roman arena survey. The plate driver repeats it on GLB vertices."""
from collections import Counter

import numpy as np
import pytest

from core.architecture.rome_palazzetto import (
    BEARING, COURT_ANGLE, EAVE, EYE, GROUND, KNEE, PITCH, RADIUS, SPHERE, Arena,
    eyes, obscured, route, shelf, survey, yaw,
)
from core.architecture.stone_routes import blocked


@pytest.fixture(scope='module')
def parts():
    parts = []
    Arena(lambda role,mesh,**tags: parts.append((role,mesh,tags))).assemble()
    return parts


@pytest.fixture(scope='module')
def scene(parts):
    roles = np.array([r for r,_,_ in parts])
    owners = np.repeat(np.arange(len(roles)), [len(m.faces) for _,m,_ in parts])
    return np.concatenate([m.triangles for _,m,_ in parts]), owners, roles


def test_closed_positive_castings(parts, scene):
    # One global sort, disjoint index ranges: an open casting cannot borrow
    # a reversed edge from its neighbour to get through this check.
    offset = np.cumsum([0]+[len(m.vertices) for _,m,_ in parts])
    f = np.concatenate([m.faces+i for (_,m,_),i in zip(parts,offset)])
    a,b = f.ravel(), np.roll(f,-1,1).ravel()
    forward = np.sort(a*offset[-1]+b)
    assert np.all(np.diff(forward)>0)
    assert np.array_equal(forward,np.sort(b*offset[-1]+a))
    tri, owners, _ = scene
    a,b,c = tri.transpose(1,0,2)
    volume = np.bincount(owners,np.einsum('ij,ij->i',a,np.cross(b,c))/6)
    assert 10000 < len(parts) < 14000
    assert volume.min() > 6e-5
    assert np.linalg.norm(np.cross(b-a,c-a),axis=1).min() > .0007
    assert tri[:,:,1].min() == 0


def test_net_meets_the_sphere_and_forks(parts, scene):
    report = survey(*scene)
    assert report['rib_beds'] == 3132
    assert report['arm_bearings'] == 72
    assert report['circuits'] == {'collar':36, 'rim':72, 'ring':72, 'tie':36}
    pans = [m.vertices for r,m,_ in parts if r=='pan']
    assert Counter(map(len,pans)) == {6:108, 8:1512}
    # The outer corners of each rib run from the spherical extrados
    # down to a variable-depth bed. The field is set *inside* that edge.
    centre = [0,EAVE+10-SPHERE,0]
    nodes = np.concatenate([m.vertices for r,m,_ in parts if r=='rib'])
    radii = np.linalg.norm(nodes-centre,axis=1)
    assert radii.max() == pytest.approx(50.)
    corners = np.unique(nodes[abs(radii-SPHERE)<1e-6],axis=0)
    assert len(corners) == 36+22*72
    r = np.hypot(*corners[:,[0,2]].T)
    assert (r.min(),r.max()) == pytest.approx((EYE,RADIUS))
    assert corners[:,1].max() == pytest.approx(shelf(EYE))
    for role,m,tags in parts:
        if role not in ('arm','stem'):
            continue
        lo,hi = (KNEE,BEARING) if role=='arm' else (GROUND,KNEE)
        assert m.bounds[:,1] == pytest.approx([lo,hi])
        foot,head = [m.vertices[m.vertices[:,1]==h].mean(0) for h in (lo,hi)]
        assert np.hypot(*foot[::2]) > np.hypot(*head[::2])+3
        if role=='arm':
            local = head @ yaw(-tags['station']*PITCH)
            assert 1.9 < local[2]*tags['side'] < 2.1


@pytest.mark.parametrize('role,delta', [('pan',None),('rib',[0,-.003,0]),('arm',[0,.002,0]),
                                        ('ring',None),('tie',[.004,0,0])])
def test_fractured_bearing_not_just_member_counts(scene, role, delta):
    tri, owners, roles = scene
    indices = np.flatnonzero(roles==role)
    i = indices[len(indices)//2+3]
    if delta is None:
        mask = owners!=i
        with pytest.raises(ValueError,match='broken'):
            survey(tri[mask],owners[mask],roles)
    else:
        damaged = tri.copy()
        damaged[owners==i] += delta
        with pytest.raises(ValueError,match='broken'):
            survey(damaged,owners,roles)


def test_gates_stairs_and_damage(scene):
    tri, owners, roles = scene
    samples = list(route())
    assert len(samples)==12*2*(52+30)
    assert not list(blocked(tri,samples))
    stair = np.flatnonzero(roles=='stair')[14]
    assert list(blocked(tri[owners!=stair],samples[52:82]))
    x,z,y = samples[27]
    # A loose stone laid across the level passage, not a column around
    # the whole sample ray (blocked tests surface crossings).
    fallen = tri[owners==np.flatnonzero(roles=='forecourt')[0]]
    fallen = fallen-fallen.mean((0,1))+[x,y+GROUND/2,z]
    assert list(blocked(np.concatenate([tri,fallen]),[(x,z,y)]))


def test_court_alignment_and_opaque_backboards(scene):
    tri,owners,roles = scene
    seats = eyes(tri,owners,roles)
    assert len(seats)==3168
    # Include every triangle first, then isolate the self-occlusion of the
    # game equipment. No seats, rails or concrete can explain the 24 misses.
    lost = obscured(tri,seats)
    assert lost.sum()==24
    assert seats[lost,1].min()==pytest.approx(GROUND+13*.36+1.16)
    kit = tri[np.isin(roles[owners], ['basket','post','board'])]
    assert np.array_equal(lost,obscured(kit,seats))
    assert not obscured(tri[np.isin(roles[owners], ['basket','post'])],seats).any()
    assert obscured(kit @ yaw(-COURT_ANGLE),seats).sum()==80
