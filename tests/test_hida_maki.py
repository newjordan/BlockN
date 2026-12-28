import trimesh
from collections import Counter
import numpy as np
import pytest
from core.architecture.hida_maki import windlass, float_stage
from core.architecture.timber_monuments import builder


def fit(parts):
    shaft = parts[0]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert np.allclose(shaft.bounds,[[-3,-.36,-.36],[3,.36,.36]])
    for s,(neck,shell,key) in zip((-1,1),(parts[1:4],parts[4:])):
        assert np.allclose(neck.centroid,[s*3.3,0,0])
        assert np.allclose(shell.bounds.mean(0),[2*s,0,0])
        assert np.allclose(key.bounds.mean(0),[2*s,.42,0])
        for x in (-.6,.6):
            h = .08+.05*x
            for sign in (-1,1):
                v = [2*s+x,.36+h,sign*(.36*np.tan(np.pi/8)-h)]
                assert np.linalg.norm(shell.vertices-v,axis=1).min()<1e-8
                assert trimesh.proximity.closest_point_naive(key,[v])[1][0]<1e-8
        # Integrate the trapezoidal key within the drum, excluding its tails.
        fill = 1.2*(2*.36*np.tan(np.pi/8)*.08-.08**2-.03**2/3)
        assert shell.volume+shaft.volume/5+fill == pytest.approx(1.2*16*np.sin(np.pi/16))


@pytest.mark.parametrize('index',range(7))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in windlass(0)]
    fit(parts)
    parts[index].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_lift():
    for h in np.linspace(0,4,33):
        parts = [(r,m) for r,m in float_stage(h,'red') if r in ('cord','stage','drum')]
        stage = parts[-1][1]
        for shell,rope in zip(parts[:2],parts[2:4]):
            assert rope[1].bounds[0,1]==pytest.approx(stage.bounds[1,1])
            assert rope[1].extents[1]==pytest.approx(9-h)
            v = shell[1].vertices[1]
            assert np.allclose(v[1:],[13+np.cos(h-np.pi/8),1+np.sin(h-np.pi/8)])


def test_palace():
    counts = Counter(r for r,_ in builder('hida_maki')())
    assert counts['stage']==counts['octagon']==7
    assert counts['drum']==counts['key']==14
    assert counts['kusabi']==196 and counts['kawara']==7*(236*24+98*14)
