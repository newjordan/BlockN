from collections import Counter
import numpy as np
import pytest
from core.architecture.kanazawa_snow import crown, bay, members, W, N
from core.architecture.timber_monuments import builder


def fit(parts):
    socket,horn,key = parts
    for z in (1.98,2.12):
        for s in (-1,1):
            for y in (.24,.62):
                for m in (socket,horn):
                    assert np.linalg.norm(m.vertices-[s*.044*z,y,z],axis=1).min()<1e-9
                assert np.linalg.norm(horn.vertices-[s*.022*z,y,z],axis=1).min()<1e-9
            for y in (-.09,.98):
                assert np.linalg.norm(key.vertices-[s*.022*z,y,z],axis=1).min()<1e-9


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in crown()]
    fit(parts)
    parts[part].apply_translation(.12*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_reconstituted_blank():
    parts = [m for _,m in crown()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    blank = W*.86*(2.55**2-1.6**2)+.075*.6*(3.3**2-2.55**2)
    assert sum(m.volume for m in parts)==pytest.approx(blank+.022*.21*(2.12**2-1.98**2))


@pytest.mark.parametrize('height',[25,33,43])
def test_stay_equilibrium(height):
    # Ideal pin at r=4; tile volumes as unit-density gravity loads, rigid bay.
    stock = list(bay(height))
    stay, = [m for role,m in stock if role=='stay']
    v = stay.vertices[stay.vertices[:,1].argsort()]
    a,b = v[:4].mean(0),v[4:].mean(0)
    assert np.allclose(a,[0,9.5,16.7]) and np.allclose(b,[0,height+.43,3.3])
    pivot = np.array([0,15,4])
    direction = (b-a)/np.linalg.norm(b-a)
    tiles = [m for role,m in stock if role in ('snow','kawara')]
    moment = sum(np.cross(m.center_mass-pivot,[0,-m.volume,0]) for m in tiles)
    arm = np.cross(a-pivot,direction)
    tension = -moment[0]/arm[0]
    assert tension>0 and tension*direction[1]<sum(m.volume for m in tiles)
    assert np.linalg.norm(moment+tension*arm)<1e-8


def test_islands():
    assert builder('kanazawa_snow') is members
    count = Counter(r for r,m in members())
    assert count['socket']==count['key']==count['horn']==count['stay']==7*N==252
    assert count['snow']+count['kawara']==13104
    assert count['tread']==240
