import numpy as np
from core.architecture import ninomaru
from core.architecture.timber_monuments import builder


def test_peg_bores():
    parts = list(ninomaru.station())
    def seated():
        keys = [m.bounds for r,m in parts if r=='peg']
        if len(keys)!=1:
            return False
        for role in ('batten','stringer'):
            low,high,left,right = [m.bounds for r,m in parts if r==role]
            if not np.allclose(keys[0][:,1:],[[low[1,1],left[1,2]],[high[0,1],right[0,2]]]):
                return False
            if keys[0][0,0]>low[0,0] or keys[0][1,0]<low[1,0]:
                return False
        return True
    assert seated()
    parts[8][1].apply_translation([0,.01,0])
    assert not seated()
    parts[8][1].apply_translation([0,-.01,0])
    assert seated()
    parts.pop(8)
    assert not seated()


def test_nail_contact():
    parts = list(ninomaru.station())
    def rubs():
        nail = parts[-1][1].bounds
        jaws = [m.bounds for r,m in parts if r=='tongue']
        return len(jaws)==2 and np.allclose(nail[:,2],[jaws[0][1,2],jaws[1][0,2]]) and all(
            a[0]<nail[0,0]<nail[1,0]<b[0] and nail[0,1]<a[1]<b[1]<nail[1,1] for a,b in jaws)
    assert rubs()
    parts[-1][1].apply_translation([0,.05,0])
    assert not rubs()
    parts[-1][1].apply_translation([0,-.05,0])
    assert rubs()
    parts.pop(-2)
    assert not rubs()


def test_three_walks():
    parts = list(builder('ninomaru')())
    assert sum(r=='peg' for r,m in parts)==384
    boards = np.array([m.bounds for r,m in parts if r=='plank']).reshape(3,64,2,3)
    def level():
        return np.allclose(boards[:,:,1,1],.9) and np.allclose(boards[:,:-1,1,2],boards[:,1:,0,2])
    assert level()
    boards[1,9,:,1] += .02
    assert not level()
    bounds = np.array([m.bounds for r,m in parts])
    def clear():
        return all(not ((bounds[:,0]<[1,3,z+8]).all(1)&(bounds[:,1]>[-1,.91,z-8]).all(1)).any()
                   for z in (16,48,80))
    assert clear()
    bounds = np.vstack((bounds,[[[-1,.9,78],[1,2,79]]]))
    assert not clear()
