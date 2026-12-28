import numpy as np
from core.architecture import horyuji
from core.architecture.timber_monuments import builder


def test_cloud_capture():
    parts = list(horyuji.cloud())
    arm = parts[0][1]
    def fits():
        ears = sorted((m.bounds for r,m in parts if r=='ear'),key=lambda b:b[0,0])
        seat = next(m.bounds for r,m in parts if r=='daito')
        bearing = arm.vertices[np.abs(arm.vertices[:,2])<=seat[1,2]]
        return len(ears)==2 and np.allclose(arm.bounds[:,0],[ears[0][1,0],ears[1][0,0]]) and np.isclose(bearing[:,1].min(),seat[1,1])
    assert fits()
    arm.apply_translation([.03,0,0])
    assert not fits()
    arm.apply_translation([-.03,0,0])
    assert fits()
    parts.pop(2)
    assert not fits()


def test_bearers():
    parts = list(horyuji.gate())
    shafts = [m for r,m in parts if r=='entasis']
    assert len(shafts)==20
    for m in shafts:
        x,y,_ = m.vertices.T
        assert .25 < (y[x.argmax()]-y.min())/np.ptp(y) < .4
    beams = [m for r,m in parts if r=='keta']
    def carried():
        seats = [m.bounds for r,m in parts if r=='shoe']
        return all(sum(np.allclose([s[1,1],s.mean(0)[2]],[m.bounds[0,1],m.bounds.mean(0)[2]]) for s in seats)==5 for m in beams)
    assert len(beams)==12 and carried()
    beams[3].apply_translation([0,.08,0])
    assert not carried()


def test_twin_passages():
    bounds = np.array([m.bounds for r,m in builder('horyuji')()])
    def clear(x):
        return not ((bounds[:,0]<[x+2,5,-34]).all(1)&(bounds[:,1]>[x-2,0,-46]).all(1)).any()
    assert clear(-3) and clear(3) and not clear(0)
    bounds = np.vstack((bounds,[[[1,0,-41],[4,1,-39]]]))
    assert clear(-3) and not clear(3)
