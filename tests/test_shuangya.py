import numpy as np
from core.architecture.shuangya import needle, ascent
from core.architecture.timber_monuments import builder


def test_two_accessible_keys():
    beam, *stock = [m for _,m in needle()]
    assert beam.is_volume and beam.euler_number == -2 and beam.body_count == 1
    holes = beam.vertices[np.isclose(abs(beam.vertices[:,1]),.16)]
    assert len(holes)==16
    keys = stock[:2]
    def captive():
        for s in (-1,1):
            p = holes[s*holes[:,2]>0]
            if not any(np.allclose(k.bounds[:,1:],[p.min(0)[1:],p.max(0)[1:]]) and
                       all(min(k.bounds[1,0],j.bounds[1,0]) > max(k.bounds[0,0],j.bounds[0,0])
                           and np.isclose(k.bounds[int(s<0),2],j.bounds[int(s>0),2])
                           for j in stock[2:]) for k in keys):
                return False
        return True
    assert captive()
    keys[0].apply_translation([.6,0,0])
    assert not captive()
    keys.pop(0)
    assert not captive()


def test_six_decks():
    parts = [(r,m.bounds.copy()) for r,m in builder('shuangya')() if r in ('needle','joist','dou')]
    beams = np.array([b for r,b in parts if r=='needle'])
    joists = [b for r,b in parts if r=='joist']
    assert len(beams)==36 and len(joists)==84 and len(parts)==36+84+216
    def supported():
        return all(np.count_nonzero(np.isclose(beams[:,1,1],a[1]) &
                   (beams[:,0,2]<=a[2]) & (beams[:,1,2]>=b[2]))==12 for a,b in joists)
    assert supported()
    beams[4,:,1] -= .1
    assert not supported()


def test_sawtooth_bedding():
    parts = list(ascent())
    shoes = [m for r,m in parts if r=='shoe']
    runners = [m for r,m in parts if r=='stringer']
    assert len(shoes)==240 and len(runners)==4
    def bedded():
        for i,m in enumerate(shoes):
            p = m.vertices[m.vertices[:,1]<m.bounds[1,1]-.3]
            a,b = runners[i//120*2+i%2].bounds
            if not np.allclose(p[:,1],b[1]-6+(-1 if i>=120 else 1)*p[:,2]*12/26):
                return False
        return True
    assert bedded()
    shoes[175].apply_translation([0,.1,0])
    assert not bedded()
