"""Patan · direct stone survey, repeated on world-space GLB triangles by the plates."""
from collections import Counter

import numpy as np
import pytest

from core.architecture.rani_ki_vav import (
    BED, GRADE, RISE, STOREY, Vav, bearings, box, path, ports, reservoir, stage, walk,
)


@pytest.fixture(scope='module')
def parts():
    parts = []
    Vav(lambda role,mesh,**tags: parts.append((role,mesh,tags))).assemble()
    return parts


@pytest.fixture(scope='module')
def scene(parts):
    return (np.concatenate([m.triangles for _,m,_ in parts]),
            np.repeat(np.arange(len(parts)),[len(m.faces) for _,m,_ in parts]),
            np.array([role for role,_,_ in parts]))


def test_closed_stones(parts,scene):
    offsets = np.cumsum([0]+[len(m.vertices) for _,m,_ in parts])
    faces = np.concatenate([m.faces+i for i,(_,m,_) in zip(offsets,parts)])
    a,b = faces.ravel(),np.roll(faces,-1,axis=1).ravel()
    # Distinct index spaces: another stone cannot mask an open edge.
    forward = np.sort(a*offsets[-1]+b)
    assert np.diff(forward).min()>0
    assert np.array_equal(forward,np.sort(b*offsets[-1]+a))
    tri,owners,_ = scene
    a,b,c = tri.transpose(1,0,2)
    volumes = np.bincount(owners,np.einsum('ij,ij->i',a,np.cross(b,c))/6)
    assert volumes.min()>1.e-5
    assert np.linalg.norm(np.cross(b-a,c-a),axis=1).min()>1.e-6
    assert 16000<len(parts)<22000 and tri[:,:,1].min()==0


def test_beam_ends_and_changing_orders(scene,parts):
    result = bearings(*scene)
    assert sum(result['pillars'].values())==292
    assert result['beam_ends']==1092
    third = Counter(t['tier'] for r,_,t in parts if r=='shaft' and t['group']=='III')
    assert [third[i] for i in range(6)]==[12,12,14,20,20,20]
    assert sum(r=='plain' for r,_,_ in parts)==4


@pytest.mark.parametrize('role',['vase','joist','lintel'])
def test_open_beds_with_counts_intact(scene,role):
    tri,owners,roles = scene
    broken = tri.copy()
    broken[owners==np.flatnonzero(roles==role)[14],:,1] += .003
    with pytest.raises(ValueError,match='open bearing'):
        bearings(broken,owners,roles)


def test_sump_and_displaced_wedge(scene):
    tri,owners,roles = scene
    report = reservoir(*scene)
    assert report['closed_courses']==14
    assert report['below_kund_m3']==pytest.approx(281.79645)
    # A low stone shifted laterally opens two joints without changing volume.
    broken = tri.copy()
    broken[owners==np.flatnonzero(roles=='liner')[4],:,0] += .004
    with pytest.raises(ValueError,match='well'):
        reservoir(broken,owners,roles)


def test_cross_steps_not_an_axial_stair(scene):
    axial,clear = walk(*scene,list(path(1,axial=True)))
    assert clear.all() and np.count_nonzero(np.diff(axial)<-.2)==6
    assert np.diff(axial).min()==pytest.approx(-12*RISE)
    for side in (-1,1):
        pts = list(path(side))
        assert np.linalg.norm(np.diff(pts,axis=0),axis=1).max()<.46
        h,c = walk(*scene,pts)
        assert c.all() and len(h)==318
        assert (h[0],h[-1])==pytest.approx((GRADE,BED))
        assert np.count_nonzero(np.diff(h)<-.1)==126
        assert abs(np.diff(h)).max()==pytest.approx(RISE)


def test_water_and_buried_landing(scene):
    tri,owners,roles = scene
    pts = list(path(1))
    h,c = walk(*scene,pts)
    # A landslip completely encloses a two-metre probe below the last mandapa.
    x,z = pts[-15]
    fall = box(x-.1,x+.1,BED-.3,BED+2.6,z-.1,z+.1).triangles
    damaged = walk(np.concatenate([tri,fall]),np.r_[owners,np.full(len(fall),len(roles))],
                   np.append(roles,'rubble'),pts)
    assert stage(*damaged,BED,BED-.2)['stop']=='damage'
    assert stage(*damaged,BED,BED+1)==stage(h,c,BED,BED+1)
    x,z = pts[91]
    ids = (roles[owners]=='turret')
    lower,upper = tri[ids].min(1),tri[ids].max(1)
    target = owners[ids][(lower[:,0]<=x)&(upper[:,0]>=x)&(lower[:,2]<=z)&(upper[:,2]>=z)][0]
    keep = owners!=target
    assert stage(*walk(tri[keep],owners[keep],roles,pts),BED,BED+.2)['stop']=='damage'


def test_silt_and_drowned_lintel(scene):
    tri,owners,roles = scene
    openings = list(ports(tri,.02))
    assert len(openings)==7
    assert openings[0]==pytest.approx((BED,BED+5*STOREY/7))
    h,c = walk(*scene,list(path(-1)))
    def descent(blockage,head):
        silt = box(60.5,61,BED,BED+blockage,-1.6,1.6).triangles
        sill = next(ports(np.concatenate([tri,silt]),.02))[0]
        return stage(h,c,sill,BED+head)
    assert descent(.85,.45)['stop']=='end'
    assert descent(.25,.45)['stop']=='water'
    # No level ray at +3 m reaches the tank but the lower throat still feeds it.
    assert not any(l<BED+3<u for l,u in openings)
    assert descent(.85,3)['stop']=='water'
    assert descent(2.6,3)['stop']=='end'
    assert descent(2.6,4)['dry_prefix']==221
