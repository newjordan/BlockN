import numpy as np
from core.architecture.tenmon import instrument, trunnion, POLE
from core.architecture.timber_monuments import builder


def test_taper():
    stock = dict((r,m) for r,m in trunnion() if r!='cheek')
    cheeks = [m for r,m in trunnion() if r=='cheek']
    def fit():
        if 'key' not in stock:
            return False
        key = stock['key']
        for i,m in enumerate(cheeks):
            plane = m.vertices[:,1]-.05*i*m.vertices[:,0]
            face = key.vertices[:,1]-.05*i*key.vertices[:,0]
            if not np.isclose(plane.min() if i else plane.max(),face.max() if i else face.min()):
                return False
        return np.allclose(key.bounds[:,2],[stock['rootpin'].bounds[1,2],stock['tip'].bounds[0,2]])
    assert fit()
    key = stock.pop('key')
    assert not fit()
    stock['key'] = key.apply_translation([.2,0,0])
    assert not fit()


def test_turn():
    def pose(hour):
        return {r:m.apply_transform(np.linalg.inv(POLE)) for r,m in instrument(hour)
                if r in ('key','bush','journal','degree')}
    a,b = pose(0),pose(6)
    for role in ('key','degree'):
        assert np.allclose(b[role].vertices,a[role].vertices[:,[1,0,2]]*[-1,1,1])
    assert np.allclose(a['bush'].vertices,b['bush'].vertices)
    def clearance():
        return np.linalg.norm(a['bush'].vertices[:,:2],axis=1).min() > a['journal'].bounds[1,0]
    assert clearance()
    a['bush'].apply_translation([-.08,0,0])
    assert not clearance()


def test_raked_heads():
    parts = list(builder('tenmon')())
    assert sum(r=='drive' for r,m in parts)==4
    assert sum(r=='degree' for r,m in parts)==360
    posts = [m for r,m in parts if r=='standard']
    arms = [m for r,m in parts if r=='yoke']
    def seated():
        for p,a in zip(posts,arms,strict=True):
            top = p.vertices[p.vertices[:,1]>6]
            local = (top-POLE[:3,3])@POLE[:3,:3]
            arm = (a.vertices-POLE[:3,3])@POLE[:3,:3]
            soffit = arm[arm[:,1]<0]
            if not (np.allclose(local[:,1],-.36)
                    and np.allclose(sorted(local[:,2]),sorted(soffit[:,2]))
                    and np.allclose(sorted(top[:,2]),sorted(p.vertices[p.vertices[:,1]<=6,2]))):
                return False
        return len(posts)==4
    assert seated()
    posts[0].apply_translation([0,-.1,0])
    assert not seated()
