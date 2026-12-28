import numpy as np
import pytest
from core.architecture.kawaguchi import boom, windlass
from core.architecture.timber_monuments import builder


def test_square_drive():
    stock = list(windlass())
    shafts = [m for r,m in stock if r=='shaft']
    wheels = [m for r,m in stock if r in ('bull','pinion','barrel','flange')]

    def seated():
        if len(shafts)!=2 or len(wheels)!=5:
            return False
        for wheel in wheels:
            shaft = min(shafts,key=lambda m: abs(m.bounds.mean(0)[0]-wheel.bounds.mean(0)[0]))
            offsets = abs((wheel.vertices-shaft.bounds.mean(0))[:,[0,2]])
            radius = offsets.max(1)
            if not np.isclose(radius.min(),.16) or not np.any(np.all(np.isclose(offsets,.16),1)):
                return False
        return True
    assert seated()
    wheels[1].apply_translation([0,0,.04])
    assert not seated()
    wheels[1].apply_translation([0,0,-.04])
    shafts.pop()
    assert not seated()


def test_tip_line_tangent_and_retraction():
    lengths = []
    for angle in range(0,76,5):
        parts = list(boom(angle))
        stake = next(m for r,m in parts if r=='stake')
        line = dict(parts)['warp']
        def rigged():
            a,b = line.vertices[np.argsort(line.vertex_degree)[-2:]]
            if a[0]>b[0]:
                a,b = b,a
            radial = b-[18,1.5,4]
            return (np.allclose(a[[0,2]],stake.bounds.mean(0)[[0,2]]) and
                    np.isclose(np.linalg.norm(radial),.75) and np.isclose(radial@(b-a),0))
        assert rigged()
        lengths.append(line.volume)
        line.apply_translation([.2,0,0])
        assert not rigged()
    assert np.all(np.diff(lengths)<0)
    with pytest.raises(ValueError):
        list(boom(90))


def test_open_fairway():
    stock = [(r,m) for r,m in builder('kawaguchi')(angle=75) if r!='river']
    assert sum(r=='bull' for r,m in stock)==2
    def clear():
        return all(m.vertices[:,0].min()>9 or m.vertices[:,0].max()<-9 for r,m in stock)
    assert clear()
    rail = next(m for r,m in stock if r=='rail')
    rail.apply_translation([4,0,0])
    assert not clear()
