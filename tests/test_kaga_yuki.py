from collections import Counter
import numpy as np
import pytest
from core.architecture.kaga_yuki import rig, blossom, STEP
from core.architecture.timber_monuments import builder


def audit(parts,p):
    for m in parts:
        assert m.is_volume
        v = m.vertices
        v[:,1] -= 10+p*(14-v[:,2])
    bed,lid,left,right,line = parts
    assert np.allclose(line.bounds,[[-.05,-.05,2],[.05,.05,14]])
    for i,jaw in enumerate((bed,lid)):
        assert np.allclose(jaw.bounds,[[-.24,-.23+.23*i,2],[.24,.23*i,2.5]])
        for part in (line,left,right):
            for x in part.bounds[:,0]:
                for z in part.bounds[:,2].clip(2,2.5):
                    y = part.bounds[i,1] if part is line else 0
                    assert np.linalg.norm(jaw.vertices-[x,y,z],axis=1).min()<1e-8
    for key in (left,right):
        assert np.allclose(key.bounds[:,1],[-.32,.32])
    assert sum(m.volume for m in parts)==pytest.approx(.48*.46*.5+11.5*.01+2*.07*.1*.18)


@pytest.mark.parametrize('i',range(5))
@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('p',[1.5,1.9,2.75])
def test_damage(i,axis,p):
    parts = [m for _,m in rig(p)]
    audit([m.copy() for m in parts],p)
    parts[i].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        audit(parts,p)


def test_facets():
    stays,knots = [],[]
    for role,m in blossom(2.75):
        if role=='shinbashira': shaft = m
        if role=='braid': stays.append(m)
        if role=='knot': knots.append(m)
    assert len(stays)==len(knots)==24
    for i,(line,end) in enumerate(zip(stays,knots)):
        normal = [np.sin(i*STEP),0,np.cos(i*STEP)]
        assert (shaft.vertices@normal).max()==pytest.approx((line.vertices@normal).min())
        assert np.allclose(line.vertices[line.vertices[:,1]<11].mean(0),end.centroid+[0,.15,0]+.025*np.array(normal))


def test_garden():
    c = Counter(r for r,_ in builder('kaga_yuki')())
    assert c['shinbashira']==7 and c['braid']==c['lid']==c['bed']==168
    assert c['peg']==c['hashira']==336 and c['taruki']==16128
    assert c['snow']+c['kawara']==32256 and c['girder']==12
