from math import pi, cos
import numpy as np
import pytest
from core.architecture import kyozo, tahoto
from core.architecture.timber_monuments import builder


@pytest.fixture(scope='module')
def rotor():
    return list(kyozo.rotor(pi/8))


def test_turn(rotor):
    assert builder('tahoto') is tahoto.members
    assert builder('kyozo') is kyozo.members
    assert sum(r=='drawer' for r,m in rotor)==432
    for (r,m),(s,n) in zip(kyozo.rotor(),rotor,strict=True):
        assert r==s
        x,y,z=m.vertices.T
        assert np.allclose(n.vertices,np.column_stack((x*cos(pi/8)+z*np.sin(pi/8),y,z*cos(pi/8)-x*np.sin(pi/8))))


def test_sweep(rotor):
    # Circumscribed rotor against nearest point of every fixed frame box.
    radius = max(np.linalg.norm(m.vertices[:,[0,2]],axis=1).max() for _,m in rotor)
    def clear(stock):
        for _,m in stock:
            a,b=m.bounds
            if b[1]>1.5 and a[1]<6.41 and np.linalg.norm(np.clip([0,0],a[::2],b[::2]))<radius:
                return False
        return True
    frame = list(kyozo.hall())+list(kyozo.bearings())
    assert clear(frame)
    assert not clear(frame+[('jam',kyozo.block(5,5.2,1,2,-.2,.2))])


def test_journal(rotor):
    axle=rotor[0][1]
    assert np.linalg.norm(axle.vertices[:,::2],axis=1).max()<.4
    def seated(parts):
        return any(r=='thrust' and np.isclose(m.bounds[1,1],axle.bounds[0,1]) for r,m in parts)
    fixed=list(kyozo.bearings())
    assert seated(fixed) and not seated(fixed[1:])


def test_shell_seams():
    skin=[m for i in range(64) for r,m in kyozo.turn(tahoto.shell(),i*pi/32) if r=='plaster']
    def closed(parts):
        points,counts=np.unique(np.vstack([m.vertices for m in parts]).round(6),axis=0,return_counts=True)
        return np.all(counts==np.where(np.isin(points[:,1],[12,15.3]),2,4))
    assert closed(skin) and not closed(skin[1:])


def test_saddle_export():
    # GLB instancing recentres each yielded mesh in place.
    count = 0
    for role,m in kyozo.seated_roof(12,8,5,9.15,23,(9,10.8),9.12):
        if role=='saddle':
            assert np.isclose(m.bounds[0,1],9.12)
            count += 1
        m.apply_translation(-m.vertices[0])
    assert count==4*27*2
