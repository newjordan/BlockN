from collections import Counter
import numpy as np
import pytest
from core.architecture.gauja_song import heel,skin
from core.architecture.timber_monuments import builder


def fit(parts):
    fork,root,*keys = parts
    for i,key in enumerate(keys):
        for x,y,z in key.vertices:
            assert abs(x)==pytest.approx(.88)
            assert abs(z-(-.28 if i<2 else .28))==pytest.approx(.12)
            if abs(y-5.3)<.1:
                assert y==pytest.approx(5.3+x/16)
            else:
                assert y==pytest.approx(5.42 if i%2 else 5.18)
                for m,w in ((fork,.68),(root,.23)):
                    assert np.linalg.norm(m.vertices-[np.sign(x)*w,y,z],axis=1).min()<1e-9


@pytest.mark.parametrize('index',range(6))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in heel()]
    fit(parts)
    parts[index].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    f,r,*keys = [m for _,m in heel()]
    assert all(m.is_volume and m.body_count==1 for m in [f,r,*keys])
    assert f.volume+r.volume+sum(m.volume for m in keys)*1.36/1.76==pytest.approx(1.36*1.16*1.2)


def test_shell_seams():
    for n in range(5):
        for j in range(47):
            a,b = [skin(n,-.031,.031,i/48,(i+1)/48,-.58,1.16) for i in (j,j+1)]
            np.testing.assert_allclose(a.vertices[[2,3,6,7]],b.vertices[[0,1,4,5]])


def test_song_bowl():
    c = Counter(r for r,_ in builder('gauja_song')())
    assert c['fork']==c['root']==63 and c['elm']==c['oak']==126
    assert c['rib']==3024 and c['bench']==1728 and c['tread']==3024
    assert sum(c[r] for r in ('madder','amber','birch','lime'))==36288
