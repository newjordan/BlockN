from collections import defaultdict
import numpy as np
import pytest
from core.architecture.suriya import press
from core.architecture.timber_monuments import builder


def grouped(stock):
    parts = defaultdict(list)
    for role,m in stock:
        parts[role].append(m)
    return parts


def test_lock():
    p = grouped(press())
    def seated():
        if len(p['lock']) != 2:
            return False
        for stub,key in zip(p['stub'],p['lock']):
            eye = stub.vertices[np.isclose(abs(stub.vertices[:,1]-1.6),.04)]
            if not np.allclose([eye.min(0)[1:],eye.max(0)[1:]],key.bounds[:,1:]):
                return False
            if not key.bounds[0,0]<-.08<.08<key.bounds[1,0]:
                return False
        return True
    assert seated()
    key = p['lock'].pop()
    assert not seated()
    p['lock'].append(key.apply_translation([0,0,.06]))
    assert not seated()


def test_table():
    for travel in (0,.5,1):
        p = grouped(press(travel))
        def slides():
            for rail,slide in zip(p['runner'],p['slide'],strict=True):
                a,b = rail.bounds
                c,d = slide.bounds
                if not (a[2]<=c[2]<d[2]<=b[2] and np.allclose([a[0]+.02,b[0]-.02,b[1]], [c[0],d[0],c[1]])):
                    return False
            return True
        assert slides()
        gap = p['shoe'][0].bounds[0,1]-p['platen'][0].bounds[1,1]
        assert gap>.2 if travel else np.isclose(gap,0)
        p['slide'][0].apply_translation([.04,0,0])
        assert not slides()
    with pytest.raises(ValueError):
        list(press(1.1))


def test_precinct():
    p = grouped(builder('suriya')())
    assert len(p['lever'])==15 and len(p['spire'])==2
    def shelved():
        return len(p['folio'])==2112 and all(
            np.allclose([book.bounds[0,1] for book in p['folio'][8*i:8*i+8]],shelf.bounds[1,1])
            for i,shelf in enumerate(p['shelf']))
    assert shelved()
    p['shelf'][1].apply_translation([0,-.1,0])
    assert not shelved()
