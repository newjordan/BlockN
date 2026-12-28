from collections import Counter
import numpy as np
import pytest
from core.architecture.senbon import gate
from core.architecture.timber_monuments import builder


@pytest.mark.parametrize('damage', ['missing','withdraw','lift','drop'])
def test_double_socket(damage):
    parts = list(gate())
    posts = [m for r,m in parts if r=='pillar']
    ties = [m for r,m in parts if r=='nuki']
    keys = [m for r,m in parts if r=='kusabi']
    assert all(p.is_volume and p.euler_number==-2 for p in posts)

    def fitted():
        if len(keys)!=8:
            return False
        for i,post in enumerate(posts):
            for j,tie in enumerate(ties):
                a,b = keys[4*j+2*i:4*j+2*i+2]
                floor = tie.bounds[0,1]
                # At both cheeks the key seam must close, from tongue to soffit.
                for x in post.bounds[:,0]:
                    def face(m):
                        return m.vertices[np.isclose(m.vertices[:,0],x)]
                    rim = face(post)
                    rim = rim[np.isclose(abs(rim[:,2]),.1)&(abs(rim[:,1]-floor-.18)<.3)]
                    if len(rim)!=4 or len(face(a))!=4 or len(face(b))!=4:
                        return False
                    if not np.allclose([rim[:,1].min(),face(a)[:,1].min(),face(a)[:,1].max(),face(b)[:,1].max()],
                                       [floor,tie.bounds[1,1],face(b)[:,1].min(),rim[:,1].max()]):
                        return False
        return True
    assert fitted()
    if damage=='missing':
        keys.pop()
    elif damage=='withdraw':
        keys[5].apply_translation([.08,0,0])
    elif damage=='lift':
        keys[2].apply_translation([0,.02,0])
    else:
        ties[1].apply_translation([0,-.03,0])
    assert not fitted()


def test_ridge():
    counts = Counter(r for r,m in builder('senbon')())
    assert counts['pillar']==counts['nuki']==2000
    assert counts['kusabi']==8000 and counts['plaque']==1000
    assert counts['terrace']==3 and counts['fork']>=6
