import numpy as np
from core.architecture import xuankong
from core.architecture.timber_monuments import builder


def test_captured_key():
    stock = dict(xuankong.anchor())
    def fits():
        if 'lock' not in stock:
            return False
        v = stock['needle'].vertices[[4,5,6,7,12,13,14,15]]
        a,b = stock['lock'].bounds
        return (np.allclose(a[1:],v.min(0)[1:]) and np.allclose(b[1:],v.max(0)[1:])
                and a[0]<v[:,0].min() and b[0]>v[:,0].max())
    assert fits()
    stock['lock'].apply_translation([0,0,.1])
    assert not fits()
    del stock['lock']
    assert not fits()


def test_socket():
    pieces = list(xuankong.anchor())
    def sound():
        v = sum(m.volume for r,m in pieces)
        # Subtract projecting length and the empty ends of both keyways.
        return np.isclose(v-14*.64*.8,2*.8*4-.4*.32**2)
    assert sound()
    pieces.pop(2)
    assert not sound()


def test_ascent():
    steps = []
    n = anchors = 0
    for role,m in builder('xuankong')():
        n += 1
        anchors += role=='needle'
        if role=='tread':
            steps.append(m.bounds.copy())
    assert anchors==48 and n>15000
    def connected():
        a = np.array(steps).reshape(2,40,2,3)
        return (np.allclose(a[:,:-1,1,:2],a[:,1:,0,:2]) and
                np.allclose(a[:,0,0,:2],[[-24,12],[12,20]]) and
                np.allclose(a[:,-1,1,:2],[[-12,20],[24,28]]))
    assert connected()
    steps[37][:,1] += .1
    assert not connected()
