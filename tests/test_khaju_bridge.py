"""Direct indexed solids. The plates repeat the surveys after GLB I/O."""
import numpy as np
import pytest

from core.architecture import khaju_bridge as kh


@pytest.fixture(scope='module')
def scene():
    parts = []
    kh.Bridge(lambda *args: parts.append(args)).assemble()
    offsets = np.cumsum([0]+[len(v) for _,v,_ in parts])
    vertices = np.concatenate([v for _,v,_ in parts])
    faces = np.concatenate([f+i for (_,_,f),i in zip(parts,offsets)])
    # No edge can be closed by a vertex belonging to another solid.
    other = np.roll(faces,1,axis=1)
    edges = np.sort((faces*len(vertices)+other).ravel())
    assert np.diff(edges).min()>0
    assert np.array_equal(edges,np.sort((other*len(vertices)+faces).ravel()))
    owners = np.repeat(np.arange(len(parts)),[len(f) for _,_,f in parts])
    return kh.Survey(vertices[faces],owners,np.array([r for r,_,_ in parts]))


def loss(scene, role, corner):
    k, = np.flatnonzero((scene.r==role)&np.all(abs(scene.lo-corner)<kh.EPS,axis=1))
    keep = scene.o!=k
    return kh.Survey(scene.t[keep],scene.o[keep],scene.r)


def test_closed_members_and_profile(scene):
    assert len(scene.r)==19522
    assert np.ptp(scene.t,axis=(0,1))==pytest.approx((133,11.69,27))
    a,b,c = scene.t.transpose(1,0,2)
    assert np.linalg.norm(np.cross(b-a,c-a),axis=1).min()>1.e-6
    assert np.bincount(scene.o,np.einsum('ij,ij->i',a,np.cross(b,c))/6).min()>.0001
    assert (scene.r=='hood').sum()==96 and (scene.r=='lancet').sum()==224


def test_four_coping_returns_share_a_full_diagonal(scene):
    ends = np.flatnonzero((scene.r=='band')&~scene.box)
    assert len(ends)==8
    for sx in kh.SIGNS:
        for sz in kh.SIGNS:
            pair = [k for k in ends if sx*scene.lo[k,0]>0 and sz*scene.lo[k,2]>0]
            left,right = [np.unique(scene.t[scene.o==k].reshape(-1,3),axis=0) for k in pair]
            # The two solids must be confined to opposite half spaces; the
            # common rectangle runs through the full height of the coping.
            def side(v):
                return np.round(sx*v[:,0]-sz*v[:,2]+1.2,8)
            assert sorted(set(side(left)))==pytest.approx([-1.42,-1.16,0.])
            assert side(right).min()==0 and side(right).max()>0
            bed = left[side(left)==0]
            assert np.array_equal(bed,right[side(right)==0])
            assert len(bed)==4 and np.ptp(bed,axis=0)==pytest.approx((.26,.08,.26))


def test_orthogonal_chains_and_full_mitres(scene):
    assert scene.groins()=={'crosses':111,'chains':444,'radial_joints':4180,
                            'mitres':2312,'mitre_m2':pytest.approx(245.9953)}
    damaged = loss(scene,'pier',(1.74,3.27,1.32))
    with pytest.raises(ValueError,match='lost springing'):
        damaged.groins()
    # Keep the count and elevation. Break the joint inside an upper vault.
    t = scene.t.copy()
    k = np.flatnonzero((scene.r=='groin')&(scene.lo[:,1]>8.6))[0]
    t[scene.o==k,:,2] += .002
    with pytest.raises(ValueError,match='open mitre'):
        kh.Survey(t,scene.o,scene.r).groins()


def test_water_sections_and_hidden_leak(scene):
    rows = scene.sluices()
    assert np.allclose(rows[:,1],1.2-.2*np.array(kh.BOARDS))
    assert np.allclose(rows[:,0],2.32*rows[:,1]) and not rows[:,2].any()
    assert rows[:,0].sum()==pytest.approx(32.48)
    # Withdraw one board in Z without changing any frontal aperture. The
    # leak has to turn *twice* inside the rebate. Projected widths miss it.
    k, = np.flatnonzero((scene.r=='board')&np.all(abs(scene.lo-[9.9,.9,-3.44])<kh.EPS,axis=1))
    t = scene.t.copy()
    t[scene.o==k,:,2] -= .003
    leak = kh.Survey(t,scene.o,scene.r).sluices()
    assert np.array_equal(leak[:,0],rows[:,0])
    assert np.flatnonzero(leak[:,2]).tolist()==[13]
    assert leak[13].tolist()==[0.,.2,.2]
    assert loss(scene,'board',(9.9,.9,-3.44)).sluices()[13].tolist()==[.464,.2,0.]


def test_lost_sill_and_intruding_board(scene):
    assert loss(scene,'sill',(-1.16,.4,-3.9)).sluices()[11].tolist()==[3.48,1.5,0.]
    t = scene.t.copy()
    k = np.flatnonzero(scene.r=='board')[0]
    t[scene.o==k,:,2] += .002
    with pytest.raises(ValueError,match='overlap'):
        kh.Survey(t,scene.o,scene.r).sluices()


def test_top_down_lift_and_whole_board_withdrawal(scene):
    # The limiting soffit is on the chord at the end, not above the centre
    # of the board. Its clearance cannot be read from a voussoir's AABB.
    curve = np.array(kh.arch(6))
    roof = 3.77+1.52*np.interp(-1.30/1.74,-curve[:,0],curve[:,1])
    removed = []
    for i,n in zip(kh.BAYS,kh.BOARDS):
        lifts = list(scene.lifts(i))
        assert len(lifts)==n
        for j,lift in enumerate(lifts):
            assert scene.hi[lift.member,1]==pytest.approx(.7+.2*(n-j))
            assert lift.shift_z==pytest.approx(-.05)
            assert len(lift.windows)==1
            assert lift.windows[0]==pytest.approx((2.27,roof-.20))
            removed.append(lift.member)
    assert len(set(removed))==68
    keep = ~np.isin(scene.o,removed)
    open_rows = kh.Survey(scene.t[keep],scene.o[keep],scene.r).sluices()
    assert open_rows[:,0].sum()==pytest.approx(64.032)
    assert np.allclose(open_rows[:,1],1.2)


def intrusion(scene, x0,x1, y0,y1, z0,z1):
    v,f = kh.strip([[(x,y,z) for y in (y0,y1) for z in (z0,z1)] for x in (x0,x1)])
    return kh.Survey(np.concatenate((scene.t,v[f])),np.r_[scene.o,[len(scene.r)]*len(f)],
                     np.append(scene.r,'fall'))


def test_jam_above_gauge_and_split_escape_window(scene):
    # Only 1 mm of the board width hits this 2 mm high lip, above both
    # the water gauge and the closed stack in XIV. No board can come out.
    jam = intrusion(scene,12.499,12.52,2.114,2.116,-3.54,-3.28)
    assert np.array_equal(jam.sluices(),scene.sluices())
    first, = jam.lifts(2)
    assert not first.windows and first.max_base==pytest.approx(1.914)
    # Offset the lip upstream instead: lifting is unrestricted but two
    # disjoint bands of heights now permit the horizontal movement.
    snag = intrusion(scene,12.499,12.94,3.011,3.013,-5.20,-5.198)
    trial = next(snag.lifts(2))
    assert trial.max_base==pytest.approx(4.250821)
    assert np.allclose(trial.windows,[(2.27,2.811),(3.013,trial.max_base)])


def test_both_lintel_ends_and_return_flights(scene):
    assert scene.bearing()==pytest.approx(23*2*.34*(2.64+1.4))
    assert scene.apron()==480
    with pytest.raises(ValueError,match='tread'):
        loss(scene,'tread',(1.16,.4,11.72)).apron()
    # A 3 mm slip leaves most of the slab in place, but one end is short.
    t = scene.t.copy()
    k = np.flatnonzero(scene.r=='lintel')[0]
    t[scene.o==k,:,0] += .003
    with pytest.raises(ValueError,match='end bearing'):
        kh.Survey(t,scene.o,scene.r).bearing()


def test_full_width_crossings_not_just_centrelines(scene):
    assert scene.routes()==dict(low=[],road=[],upstream=[],downstream=[])
    assert loss(scene,'lintel',(-1.5,1.9,-.66)).routes()['low']==['floor']
    # A very thin obstruction at the outside of a dogleg, clear of its axis.
    damaged = intrusion(scene,4.69,4.81,7.84,8.16,5.64,5.643)
    assert damaged.routes()==dict(low=[],road=[],upstream=[],downstream=['clearance'])
