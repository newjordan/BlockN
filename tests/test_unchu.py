import numpy as np
from core.architecture.unchu import bracket
from core.architecture.timber_monuments import builder


def test_socket_and_cotter():
    p = dict(bracket())
    post,arm = p['standard'],p['cloudArm']
    assert all(m.is_volume and m.euler_number==0 for m in (post,arm))
    def fitted():
        bore = post.vertices[np.isclose(abs(post.vertices[:,0]),.15)]
        hole = arm.vertices[np.isclose(abs(arm.vertices[:,0]),.06)]
        return ('cotter' in p and len(bore)==len(hole)==8 and
                np.allclose([bore.min(0)[:2],bore.max(0)[:2]],arm.bounds[:,:2]) and
                np.allclose([hole.min(0)[::2],hole.max(0)[::2]],p['cotter'].bounds[:,::2]) and
                np.isclose(post.bounds[1,2],hole[:,2].min()))
    assert fitted()
    p['cotter'].apply_translation([0,0,.1])
    assert not fitted()
    p.pop('cotter')
    assert not fitted()


def test_suspension():
    parts = [(r,m.bounds.copy()) for r,m in builder('unchu')() if r in ('seat','sling','yoke','flute','taiko','cotter')]
    def stock(role):
        return [b for r,b in parts if r==role]
    assert len(stock('flute'))==len(stock('taiko'))==26
    assert len(stock('seat'))==len(stock('yoke'))==len(stock('cotter'))==52
    cords = stock('sling')
    assert len(cords)==104
    def hangs():
        for i,(seat,yoke) in enumerate(zip(stock('seat'),stock('yoke'))):
            for c in cords[2*i:2*i+2]:
                if not np.allclose(c[:,1],[seat[1,1],yoke[0,1]]):
                    return False
                for b in (seat,yoke):
                    if not (np.all(c[0,::2]>b[0,::2]) and np.all(c[1,::2]<b[1,::2])):
                        return False
        return True
    assert hangs()
    cords[-1][:,1] -= .07
    assert not hangs()


def test_yoke_bearing():
    p = dict(bracket())
    a,y = p['cloudArm'],p['yoke']
    def supported():
        return np.isclose(a.bounds[1,1],y.bounds[0,1]) and a.bounds[0,2]<y.bounds[0,2]<y.bounds[1,2]<0
    assert supported()
    y.apply_translation([0,0,-.5])
    assert not supported()
