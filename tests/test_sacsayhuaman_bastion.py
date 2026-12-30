"""Direct solid survey. scripts.sacsayhuaman_bastion_plates repeats on disk."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from core.architecture import sacsayhuaman_bastion as sa


@pytest.fixture(scope='module')
def scene():
    parts = []
    sa.Hill(lambda r,m,**kw: parts.append((r,m))).assemble()
    starts = np.cumsum([0]+[len(m.vertices) for _,m in parts])
    faces = np.concatenate([m.faces+a for a,(_,m) in zip(starts,parts)])
    # Every directed edge used once and matched in reverse in the SAME stone.
    other = np.roll(faces,1,axis=1)
    edges = np.sort((faces*starts[-1]+other).ravel())
    assert np.diff(edges).min()>0
    assert np.array_equal(edges,np.sort((other*starts[-1]+faces).ravel()))
    tri = np.concatenate([m.triangles for _,m in parts])
    owners = np.repeat(np.arange(len(parts)),[len(m.faces) for _,m in parts])
    return tri,owners,np.array([r for r,_ in parts])


def test_closed_blocks_and_site_limits(scene):
    t,o,r = scene
    assert 14000<len(r)<17000
    a,b,c = t.transpose(1,0,2)
    assert np.linalg.norm(np.cross(b-a,c-a),axis=1).min()>1.e-6
    assert np.bincount(o,np.einsum('ij,ij->i',a,np.cross(b,c))/6).min()>.1
    assert np.ptp(t[:,:,0])==pytest.approx(365.76)
    # Permission for a monolith isn't permission for a whole wall.
    stone = SimpleNamespace(role='salient',substance='limestone',id='ix',dimensions=(2,5.0292,3))
    doc = SimpleNamespace(placements=[stone])
    assert sa.monolith_checks(doc)[0].status=='pass'
    stone.dimensions = (2,5.1,3)
    assert sa.monolith_checks(doc)[0].status=='fail'


def test_markham_angles_and_offsets(scene):
    rows = sa.salients(*scene)
    assert list(map(len,rows))==[22]*3
    tips = np.array([[p['tip_z'] for p in row] for row in rows])
    assert np.allclose(-np.diff(tips,axis=0),[[9.144],[7.3152]])
    for i,h,w in [(8,3.048,1.8288),(9,5.0292,1.8542),(11,4.2672,3.6576)]:
        q = rows[0][i-1]
        assert (q['height'],q['breadth'])==pytest.approx((h,w))
    assert rows[0][8]['angle']==pytest.approx(85.)
    assert rows[0][10]['angle']==pytest.approx(90.)


def test_battered_webs_and_foot_to_head_paths(scene):
    report = sa.survey(*scene)
    assert report['through_contacts']==11375 and report['paired_triangles']==23164
    assert report['open_faces']==report['unreached']==0
    assert report['lost_elevation_m2']==[0,0,0]
    assert report['reached']==4594


def test_remove_folded_stone_or_slip_it_into_the_hill(scene):
    t,o,r = scene
    k = sa.salients(*scene)[0][8]['member']
    keep = o!=k
    lost = sa.survey(t[keep],o[keep],r)
    assert lost['exposed_neighbours']==9 and lost['unreached']==1
    assert lost['exposed_m2']==pytest.approx(19.7471)
    assert lost['lost_elevation_m2']==[9.3498,0,0]
    # Same elevation, same count, same vertices in XY: the beds no longer mate.
    bad = t.copy()
    bad[~keep,:,2] -= .002
    slipped = sa.survey(bad,o,r)
    assert slipped['lost_elevation_m2']==[0,0,0]
    assert slipped['open_faces']==2*lost['open_faces']==40


def test_staggered_ascent_and_gallery(scene):
    s = sa.Section(scene[0])
    for route,n in ((sa.ascent,81),(sa.crossing,48)):
        for d in (-.36,0,.36):
            stations = list(route(d))
            step = np.diff(np.array(stations),axis=0)
            assert np.linalg.norm(step[:,[0,2]],axis=1).max()<.301
            assert np.max(abs(step[:,1]))<.183 and (abs(step[:,1])>.01).sum()==n
            assert not list(s.faults(stations))


def test_gate_damage_and_tunnel_burial(scene):
    t,o,r = scene
    points = list(sa.ascent(.36))
    x,y,z = points[46]
    heights,faces = sa.Section(t).column(x,z)
    # The stair top still exists, but its lowest lift is gone.
    k = o[faces[(r[o[faces]]=='stair')&(heights<y-.5)][0]]
    assert list(sa.Section(t[o!=k]).faults(points))==[46]
    fall = trimesh.creation.box(extents=(.6,1.,.19)).triangles+[sa.W,sa.BASE[2]+1.56,sa.GALLERY+.36]
    buried = sa.Section(np.concatenate((t,fall)))
    assert not list(buried.faults(sa.crossing(0)))
    assert list(buried.faults(sa.crossing(.36)))==[226,227]


def test_both_gallery_shoulders(scene):
    t,o,r = scene
    # Two 2 m light wells interrupt the 114 m covered run.
    assert sa.seats(*scene)=={'slabs':108,'bearing_m2':(114-4)*2*.64}
    for sign in (-1,1):
        top = (r[o]=='corbel') & (t[:,:,1].max(1)>sa.BASE[2]+2.8)
        k = o[np.flatnonzero(top&(sign*(t[:,:,2].mean(1)-sa.GALLERY)>0))[0]]
        broken = t.copy()
        broken[o==k,:,1] -= .002
        with pytest.raises(ValueError,match='broken corbel seat'):
            sa.seats(broken,o,r)
