import numpy as np
from core.architecture import hakama_shoro as shoro
from core.architecture.timber_monuments import builder


def test_crown_key():
    assert builder('hakama_shoro') is shoro.members
    parts = list(shoro.yoke())
    pin = parts[3][1]

    def locked():
        seats = [m for r,m in parts if r in ('eye','bridge')]
        for m in seats:
            hole = m.vertices[[4,6],:2]
            if not np.allclose(hole,pin.bounds[:,:2]):
                return False
            if not pin.bounds[0,2]<m.bounds[0,2]<m.bounds[1,2]<pin.bounds[1,2]:
                return False
        return len(seats)==3
    assert locked()
    pin.apply_translation([0,.04,0])
    assert not locked()
    pin.apply_translation([0,-.04,0])
    parts.pop(2)
    assert not locked()


def test_saddles():
    parts = list(shoro.yoke())
    def supported():
        def bears(a,b):
            return np.isclose(a.bounds[0,1],b.bounds[1,1]) and all(
                a.bounds[0,i]<b.bounds[1,i] and b.bounds[0,i]<a.bounds[1,i] for i in (0,2))
        return all(sum(bears(m,p) for _,p in parts)==2 for r,m in parts if r in ('bridge','saddle'))
    assert supported()
    parts.pop()
    assert not supported()


def test_striker():
    parts = list(shoro.striker())
    log = parts[0][1]
    target = max(m.bounds[1,0] for r,m in shoro.bonsho() if r=='target')
    def aligned():
        anchors = [m.bounds.mean(0)[0] for r,m in parts if r=='sling']
        return (np.isclose(log.bounds[0,0]-target,.33) and len(anchors)==4 and
                np.allclose(sorted(anchors),[3.5,3.5,8,8]))
    assert aligned()
    log.apply_translation([-.4,0,0])
    assert not aligned()
    log.apply_translation([.4,0,0])
    parts.pop(1)
    assert not aligned()
