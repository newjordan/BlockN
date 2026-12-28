from collections import defaultdict
import numpy as np
from core.architecture.rekido import carriage, quadrant
from core.architecture.timber_monuments import builder


def test_three_layer_drive():
    parts = defaultdict(list)
    for role,m in carriage():
        parts[role].append(m)

    def fitted():
        if len(parts['drawpeg']) != 1:
            return False
        lo,hi = parts['drawpeg'][0].bounds
        for layer in ('alidade','shoe','heel'):
            a,b,c,d = parts[layer]
            if not (np.allclose(lo[:2],[a.bounds[1,0],c.bounds[1,1]])
                    and np.allclose(hi[:2],[b.bounds[0,0],d.bounds[0,1]])
                    and lo[2]<a.bounds[0,2]<a.bounds[1,2]<hi[2]):
                return False
        return True
    assert fitted()
    peg = parts.pop('drawpeg')
    assert not fitted()
    parts['drawpeg'] = peg
    peg[0].apply_translation([.06,0,0])
    assert not fitted()


def test_vernier_reading():
    for angle in (2,36.4,67.7,81):
        parts = list(quadrant(angle))
        def angles(role):
            return np.array([np.degrees(np.arctan2(*m.vertices.mean(0)[1::-1]))
                             for r,m in parts if r==role])
        def coincidence():
            delta = angles('index')[:,None]-angles('graduation')
            return np.where(np.isclose(delta,0,atol=1e-6))[0].tolist()
        n = round(angle*10)%10
        assert coincidence()[0]==n
        [m for r,m in parts if r=='index'][n].apply_translation([.1,0,0])
        assert n not in coincidence()


def test_academy():
    stock = defaultdict(list)
    for r,m in builder('rekido')():
        if r in ("bench", "stool") and abs(m.bounds.mean(0)[0])>14:
            continue
        stock[r].append(m)
    assert len(stock['drive'])==4 and len(stock['graduation'])==91
    def supported():
        return len(stock['bench'])==30 and all(
            np.isclose(p.bounds[1,1],stock['bench'][i//5].bounds[0,1]) and
            np.isclose(p.bounds[0,1],2.8) for i,p in enumerate(stock['stool']))
    assert len(stock['stool'])==150 and supported()
    stock['stool'][103].apply_translation([0,-.1,0])
    assert not supported()
