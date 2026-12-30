"""Direct closed-member survey. The plates repeat it on the compiled GLB."""
import numpy as np
import pytest
import trimesh

from core.architecture.ur_ziggurat import COURT, Mountain, Survey, joints, passage


@pytest.fixture(scope='module')
def scene():
    parts = []
    Mountain(lambda role,m,**kw: parts.append((role,m))).assemble()
    roles = np.array([r for r,_ in parts])
    owners = np.repeat(np.arange(len(parts)),[len(m.faces) for _,m in parts])
    # Prove closure before discarding local indices for the survey.
    starts = np.cumsum([0]+[len(m.vertices) for _,m in parts])
    i = np.concatenate([m.faces+k for k,(_,m) in zip(starts,parts)])
    j = np.roll(i,1,axis=1)
    edges = np.sort((i*starts[-1]+j).ravel())
    assert np.diff(edges).min()>0
    assert np.array_equal(edges,np.sort((j*starts[-1]+i).ravel()))
    return Survey(np.concatenate([m.triangles for _,m in parts])),owners,roles


def test_closed_brickwork(scene):
    s,o,r = scene
    assert 25000<len(r)<33000
    assert s.lo[:,1].min()==0
    a,b,c = s.tri.transpose(1,0,2)
    assert np.linalg.norm(np.cross(b-a,c-a),axis=1).min()>1.e-6
    assert np.bincount(o,np.einsum('ij,ij->i',a,np.cross(b,c))/6).min()>1.e-4


def test_open_reaches_under_batter(scene):
    s,o,r = scene
    ports = s.ports(o,r)
    assert ports['ports']==280 and ports['rows']==8
    assert ports['stops']=={'mud':165,'foot':99,'jacket':16}
    assert ports['lining_m']==[2.5,2.95]
    assert 4.6<ports['range_to_core_stop_m'][0]<4.7
    assert 7.2<ports['range_to_core_stop_m'][1]<7.3
    assert not ports['gauge_blocked'] and not ports['centre_ray_blocked']
    assert [c['min_recess_m'] for c in s.chases()]==[1.589,1.589,.43,.43]


def debris(s,pos,size):
    m = trimesh.creation.box(extents=size)
    return Survey(np.concatenate((s.tri,m.triangles+pos)))


def test_off_axis_chip_and_displaced_lining(scene):
    s,o,r = scene
    y = COURT+1.30
    # Inside the core. A central ray passes; a full rectangular gauge cannot.
    bad = debris(s,[.105,y,-15.7],[.02,.08,.03])
    assert -bad.ray(0,0,1,y)[0].min()==pytest.approx(15)
    assert bad.gauge(0,0,y,-1)==pytest.approx(15.715)
    # Displace one cheek by 3 mm without changing the count or the central ray.
    depth,k = s.ray(0,.17,1,y)
    brick = o[k[depth.argmin()]]
    broken = s.tri.copy()
    broken[o==brick,:,2] += .003
    with pytest.raises(ValueError,match='broken fired lining'):
        Survey(broken).ports(o,r)


def test_bastion_silt_not_a_plugged_weeper(scene):
    s,_,_ = scene
    bad = debris(s,[17,COURT+2.,34.15],[.50,.17,.79])
    chases = bad.chases()
    assert chases[-1]['min_recess_m']==0
    assert chases[:-1]==s.chases()[:-1]


def test_arch_chains_and_cupola(scene):
    s,o,r = scene
    assert joints(s.tri,o,r)=={'arches':5,'radial_beds':80,'spring_beds':10,
                               'dome_circuits':12,'dome_vertical_contacts':352}
    for role,index,match in [('arch',8,'arch'),('jamb',12,'arch'),('cupola',50,'dome')]:
        broken = s.tri.copy()
        broken[o==np.flatnonzero(r==role)[index],:,1] += .002
        with pytest.raises(ValueError,match=match):
            joints(broken,o,r)


def test_stair_head_is_not_the_first_terrace(scene):
    s,_,_ = scene
    for name,n,start,end in [('NW',96,0,12),('axial',96,0,12),('SE',96,0,12),('high',42,12,19.6),
                             ('return_NW',18,14.2,11),('return_SE',18,14.2,11)]:
        for offset in (-.40,0,.40):
            points = list(passage(name,offset))
            y = np.array(points)[:,2]
            assert (y[0],y[-1])==pytest.approx((start,end))
            assert abs(np.diff(y)).max()<.19 and (abs(np.diff(y))>.01).sum()==n
            assert np.linalg.norm(np.diff(np.array(points)[:,:2],axis=0),axis=1).max()<.31
            assert not list(s.route(points))


def test_excavated_support_and_common_blockage(scene):
    s,o,r = scene
    pts = list(passage('NW',.4))
    x,z,y = pts[65]
    depth,k = s.ray(0,x+.000137,2,z+.000081)
    for role in ('mud','tread'):
        target = o[k[(r[o[k]]==role)&(depth>1.)][0]]
        missing = Survey(s.tri[o!=target])
        assert list(missing.route(pts))==[65]
        assert not list(missing.route(passage('SE',.4)))
    buried = debris(s,[0,COURT+15.1,20.34],[1.8,3.2,.55])
    for name in ('NW','axial','SE'):
        assert not list(buried.route(passage(name,0)))
    for offset in (-.40,0,.40):
        assert list(buried.route(passage('high',offset)))
