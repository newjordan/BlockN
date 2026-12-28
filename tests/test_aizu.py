import numpy as np
from core.architecture import aizu
from core.architecture.timber_monuments import builder


def test_tusk_capture():
    parts = list(aizu.frame(5,1))
    def fits():
        def outer(role):
            return [m.bounds for r,m in parts if r==role and m.bounds[0,0]>9]
        keys = outer('tusk')
        bottom,top = outer('land')
        return len(keys)==1 and np.allclose(keys[0][:,:2],[
            [outer('mast')[0][1,0],bottom[1,1]], [outer('nose')[0][0,0],top[0,1]]])
    assert fits()
    parts[-3][1].apply_translation([.03,0,0])
    assert not fits()
    parts[-3][1].apply_translation([-.03,0,0])
    assert fits()
    parts.pop(-3)
    assert not fits()


def test_both_continuous_ramps():
    for start in (0,16):
        bays = np.array([[m.vertices for r,m in aizu.turn(aizu.bay(i),i+start)
                          if r=='board'] for i in range(128)])
        def continuous():
            return np.allclose(bays[:-1,:,aizu._W==1],bays[1:,:,aizu._W==0])
        assert bays.shape==(128,14,8,3) and continuous()
        assert np.isclose(bays[-1,:,:,1].max(),33)
        bays[61,7,:,1] += .04
        assert not continuous()


def test_clear_delivery_lane():
    parts = list(builder('aizu')())
    assert sum(r=='tusk' for r,m in parts)==516
    assert sum(r=='landing' for r,m in parts)==18
    bounds = np.array([m.bounds for r,m in parts])
    def clear():
        return not ((bounds[:,0]<[9,4,.6]).all(1)&(bounds[:,1]>[7,1.25,.1]).all(1)).any()
    assert clear()
    bounds = np.vstack((bounds,[[[7,1,.2],[8,2,.3]]]))
    assert not clear()
