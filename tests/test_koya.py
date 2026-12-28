from collections import Counter
import numpy as np
import pytest
from core.architecture.koya import yoke, mandala, LIGHTS
from core.architecture.timber_monuments import builder


def seated(parts):
    beam,stem,sole,draw = parts
    # Contact at both shoulders, flush through mortise and centred key stroke.
    for m,y in [(sole,0),(draw,.24)]:
        if not np.allclose(m.bounds[:,2],[-.6,.6]):
            return False
        for x in m.bounds[:,0]:
            for z in stem.bounds[:,2]:
                if not np.any(np.linalg.norm(stem.vertices-[x,y,z],axis=1)<1e-8):
                    return False
    for x in stem.bounds[:,0]:
        for z in stem.bounds[:,2]:
            if not np.any(np.linalg.norm(beam.vertices-[x,sole.bounds[0,1],z],axis=1)<1e-8):
                return False
    return np.allclose(draw.bounds[1,1],.24) and np.allclose(sole.bounds[0,1],0)


@pytest.mark.parametrize('i',range(4))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in yoke(3)]
    assert seated(parts)
    parts[i].apply_translation(.02*d)
    assert not seated(parts)


def test_shims():
    parts = [m for _,m in yoke(3)]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.5*.64*.72+.28*.32*(3+.43-.64)+.18*.24*(1.2-.32))
    for m,sign in zip(parts[2:],[1,-1]):
        face = m.vertices[(m.vertices[:,1]>0)&(m.vertices[:,1]<.24)]
        for stroke in np.linspace(0,1.2,61):
            gap = sign*(.12+.12*(face[:,2]+sign*stroke)-face[:,1])
            assert gap==pytest.approx(np.full(4,.12*stroke))


def test_suspension():
    parts = list(mandala())
    for j,n in enumerate(LIGHTS):
        stem,chord = parts[1][1],parts[4][1]
        assert stem.bounds[0,1]==pytest.approx(chord.bounds[1,1])
        for _,cord in parts[5:5+n*8:8]:
            assert cord.bounds[1,1]==pytest.approx(chord.bounds[0,1])
            assert chord.bounds[0,0]<cord.centroid[0]<chord.bounds[1,0]
        parts = parts[5+n*8:]
    assert not parts


def test_hall():
    c = Counter(r for r,_ in builder('koya')())
    assert c['amber']+c['silk']==c['cord']==1000
    assert c['chord']==c['draw']==c['sole']==c['hanger']==64
    assert c['kawara']==15360 and c['rafter']==7296
