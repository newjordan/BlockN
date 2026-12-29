from collections import Counter
import numpy as np
import pytest
from core.architecture.halsingland import node, lamella, P, height
from core.architecture.timber_monuments import builder


def assembly(i,j):
    d = -1 if i%2 else 1
    return [m for _,m in node(i,j)]+[next(node(i+s,j-s*d))[1] for s in (-1,1)]


def fit(parts,i,j):
    d = -1 if i%2 else 1
    def local(m):
        return (m.vertices-[2*i,height(i),2*j]) @ np.array([[1,0,-d],[0,np.sqrt(2),0],[d,0,1]])/np.sqrt(2)
    host,pad,*rest = map(local,parts)
    np.testing.assert_allclose([pad.min(0),pad.max(0)],[[-.12,.45,-.08],[.12,.56,.08]],atol=1e-8)
    assert host[:,1][abs(host[:,0])<.1].mean()==pytest.approx(0)
    for s,key,end in zip((-1,1),rest[:2][::-d],rest[2:]):
        tongue = end[abs(end[:,2])<.271]
        np.testing.assert_allclose([tongue.min(0),tongue.max(0)],
            [[-.27,-.45,min(0,-s*d*.27)],[.27,.45,max(0,-s*d*.27)]],atol=1e-8)
        for x in (-.04,.04):
            for z in (-s*d*.095,-s*d*.175):
                for m,n in ((host,4),(key,2),(tongue,2)):
                    assert np.isclose(m[:,[0,2]],[x,z]).all(1).sum()==n
        np.testing.assert_allclose(key[:,1].mean(),-.01,atol=1e-8)


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = assembly(0,0)
    fit(parts,0,0)
    parts[part].apply_translation(.08*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,0,0)


def test_weave():
    volume = (2*P-.54)*.54*.9-2*.08**2*.5-2*.08**2*.4
    assert lamella().volume==pytest.approx(volume)
    for i in range(-6,7):
        fit(assembly(i,i%2),i,i%2)


def test_estate():
    c = Counter(r for r,_ in builder('halsingland')())
    assert c['spruce']+c['pine']==173 and c['key']==308
    assert c['shake']+c['slate']==23712 and c['glass']==1920 and c['bench']==28
