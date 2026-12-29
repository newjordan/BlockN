from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.chiloe_quilla import crown, FRAMES, arch
from core.architecture.timber_monuments import builder


def fit(parts):
    def touches(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for z in (-.36,.36):
        for x,y in [(-.9,18.17),(.46,18.17),(.46,18.28),(-.46,18.52),(-.46,18.63),(.9,18.63)]:
            for m in parts[:2]:
                touches(m,[x,y,z])
        for i,x in enumerate((-.2,.2)):
            for y in (18.28,18.52):
                touches(parts[i],[x,y,z])
    for x,z in product((-.2,.2),(-.5,.5)):
        for m in parts[2:]:
            touches(m,[x,18.4+.12*z,z])
        touches(parts[2],[x,18.28,z])
        touches(parts[3],[x,18.52,z])


@pytest.mark.parametrize('idx,axis',list(product(range(4),range(3))))
def test_damage(idx,axis):
    parts = [m for _,m in crown()]
    parts[idx].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in crown()]
    fit(parts)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*.8*.72+.28*.4*.24)


def test_frames():
    counts = Counter()
    seams = Counter()
    for role,m in builder('chiloe_quilla')():
        counts[role]+=1
        if role in ('port','starboard','rib'):
            for x,y,z in m.vertices:
                if abs(abs(z-round(z/3)*3)-.36)<1e-7 and abs(x)>=2:
                    seams[tuple(np.round([x,y,z],5))]+=1
    assert counts['port']==counts['starboard']==counts['drift']==counts['lock']==21
    assert counts['rib']==672 and sum(counts[k] for k in ('rust','umber','cedar'))==16128
    for z,s,i,t,h in product(FRAMES,(-1,1),range(17),(-.36,.36),(0,.8)):
        x = 2+i*.5
        assert seams[s*x,round(arch(x)+h,5),z+t]==(1 if i==16 else 2)
