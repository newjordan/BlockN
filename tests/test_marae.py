from collections import Counter
import numpy as np
import pytest
from core.architecture.marae import crown, profile
from core.architecture.timber_monuments import builder


def registered(parts):
    fork,beam,*bands = parts
    # Reconstruct tunnel mouths and rebate bottoms from actual cut vertices.
    for band in bands:
        a,b = band.bounds
        for z in (a[2],b[2]):
            for x in (a[0]+.1,b[0]-.1):
                for y in (a[1],a[1]+.1):
                    if np.min(np.linalg.norm(fork.vertices-[x,y,z],axis=1))>1e-6:
                        return False
            for x in (-.6,.6):
                if np.min(np.linalg.norm(beam.vertices-[x,b[1]-.1,z],axis=1))>1e-6:
                    return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
def test_shift(index,axis):
    parts = [m for _,m in crown()]
    assert registered(parts)
    parts[index].apply_translation(axis*.04)
    assert not registered(parts)


def test_joinery():
    parts = [m for _,m in crown()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-2,2,0,0]
    assert parts[1].volume==pytest.approx(1.2*(12*1.4-.36*.1-4*.4*.24))
    assert parts[2].volume==pytest.approx(.18*(2.2*2.04-2*1.84))


def test_hall():
    counts = Counter()
    for r,m in builder('marae')():
        counts[r]+=1
        if r=='rib':
            for x in (.6,-.6,17,-17):
                v = m.vertices[m.vertices[:,0]==x]
                if len(v):
                    assert min(v[:,1])==pytest.approx(profile(x))
    assert counts['fork']==counts['mast']==counts['tahuhu']==7
    assert counts['flax']==14 and counts['rib']==1722 and counts['pou']==84
    assert counts['reed']+counts['rush']==13776
