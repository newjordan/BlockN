from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hardanger_vigsel import keel, braid, crown
from core.architecture.timber_monuments import builder


def seated(parts,d):
    beam,left,a,right,b = parts
    for s,arm,pin in [(-1,left,a),(1,right,b)]:
        for x,z in product((-d,d),(s*.5-d,s*.5+d)):
            for m,levels in [(beam,(30,30.42,30.78,31.2)),(arm,(30.42,30.78)),(pin,(30,31.2))]:
                for y in levels:
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
        for x,y,z in product((-.24,.24),(30.42,30.78),(0,s)):
            for m in (beam,arm):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('d',[.06,.1,.14])
def test_port(d):
    parts = [m for _,m in keel(d)]
    seated(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-8,0,2,0,2]
    assert sum(m.volume for m in parts)==pytest.approx(4*1.2*2+2*.8*.6)


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for _,m in keel()]
    parts[i].apply_translation(.06*np.eye(3)[k])
    with pytest.raises(AssertionError):
        seated(parts,.1)


def test_weave():
    for s in (-1,1):
        arms = [m for r,m in keel() if r=='shoulder']
        strands = [list(braid(0,s,h)) for h in (1,-1)]
        for h,chain in zip((1,-1),strands):
            prev = arms[int(s>0)].copy().apply_translation([-2*h,0,0])
            for m in chain:
                assert m.is_volume
                assert (np.linalg.norm(prev.vertices[:,None]-m.vertices,axis=2)<1e-8).sum()==4
                prev = m
            assert prev.bounds[0,1]==pytest.approx(crown(14)-.6)
        for j in (4,8,12):
            a,b = [chain[j-2].vertices for chain in strands]
            lo,hi = [v[v[:,2]==s*j,1] for v in ((b,a) if j==8 else (a,b))]
            assert lo.max()==pytest.approx(hi.min())


def test_nave():
    c = Counter(r for r,m in builder('hardanger_vigsel')())
    assert c['keel']==18 and c['dog']==c['shoulder']==36
    assert c['warp']==c['weft']==216 and c['pew']==276
    assert c['kawara']+c['shake']+c['copper']==14976
