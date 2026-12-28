from collections import Counter
import numpy as np
import pytest
from core.architecture.luzern_stern import shoe, bow, crossing
from core.architecture.timber_monuments import builder


def audit(parts):
    end,stem,left,right = parts
    assert all(m.is_volume for m in parts)
    assert np.allclose(end.bounds,[[-.85,3,-.6],[.85,4,.6]])
    assert np.allclose(stem.bounds,[[-.36,2.45,-.28],[.36,22,.28]])
    for s,key in zip((-1,1),(left,right)):
        assert np.allclose(key.centroid,[.09*s,2.85,.14*s])
        assert key.bounds[1,1]==pytest.approx(end.bounds[0,1])
        for x in (-.36,.36):
            for y in (2.7,3):
                for z in key.bounds[:,2]:
                    assert np.linalg.norm(stem.vertices-[x,y,z],axis=1).min()<1e-8
    assert sum(m.volume for m in parts)==pytest.approx(1.7*1.2+.72*.56*(22-2.45-1)+2*.12*.3*(1.5-.72))


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('index',range(4))
def test_damage(index,axis):
    parts = [m for _,m in shoe(22)]
    audit(parts)
    parts[index].apply_translation(np.eye(3)[axis]*.035)
    with pytest.raises(AssertionError):
        audit(parts)


def test_load_path():
    arches,stems,ends,beams = [],[],[],[]
    for role,m in crossing():
        if role=='arch' and m.bounds[0,1]==min(map(bow,m.bounds[:,2])):
            arches.append(m)
        if role=='pendant': stems.append(m)
        if role=='shoe': ends.append(m)
        if role=='beam': beams.append(m)
    assert len(arches)==36 and len(stems)==len(ends)==34
    for i,(stem,end) in enumerate(zip(stems,ends)):
        j = i+i//17
        a,b = arches[j:j+2]
        z = a.bounds[1,2]
        head = stem.vertices[stem.vertices[:,1]>3]
        assert np.allclose(head[:,1],np.interp(head[:,2],[z-4,z,z+4],[bow(z-4),bow(z),bow(z+4)]))
        top = head[head[:,2]==z,1].max()
        assert top==pytest.approx(a.vertices[a.vertices[:,2]==a.bounds[1,2],1].min())
        assert top==pytest.approx(b.vertices[b.vertices[:,2]==b.bounds[0,2],1].min())
        beam = beams[i%17+1]
        assert np.allclose(beam.bounds[:,1:],end.bounds[:,1:])
        assert beam.bounds[i//17,0]==pytest.approx(end.bounds[1-i//17,0])


def test_star():
    c = Counter(role for role,m in builder('luzern_stern')())
    assert c['arch']==c['lamella']==216 and c['pendant']==c['shoe']==102
    assert c['cotter']==204 and c['mast']==18 and c['post']==114
    assert c['shingle']+c['rust']+c['clay']==34560
