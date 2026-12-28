from collections import Counter
import numpy as np
import pytest
from core.architecture.nishinomaru import plate, gallery
from core.architecture.timber_monuments import builder


@pytest.mark.parametrize('phase',[1,3])
def test_locks(phase):
    parts = list(plate(20,phase))
    beams = [m for r,m in parts if r!='lock']
    keys = [m for r,m in parts if r=='lock']
    assert all(m.is_volume for r,m in parts)
    assert sum(m.volume for m in beams)+sum(m.volume*.4/.64 for m in keys)==pytest.approx(56*.34*.4)
    def seated():
        if len(keys)!=len(beams)-1:
            return False
        for a,b,k in zip(beams,beams[1:],keys):
            if not k.bounds[0,2]<-.2<.2<k.bounds[1,2]:
                return False
            for m in (a,b):
                corners = {tuple(p) for p in m.vertices[:,:2].round(6)}
                if sum(tuple(p) in corners for p in k.vertices[:,:2].round(6))!=4:
                    return False
        return True
    assert seated()
    keys[1].apply_translation([0,0,.15])
    assert not seated()
    keys.pop(1)
    assert not seated()


def test_rise():
    steps = [m for r,m in gallery(20,True) if r=='patrol']
    def continuous():
        return all(np.allclose(a.bounds[1,:2]-[0,-.1], [b.bounds[0,0],b.bounds[1,1]])
                   for run in (steps[:40],steps[40:]) for a,b in zip(run,run[1:]))
    assert len(steps)==80 and continuous()
    steps[30].apply_translation([0,-.14,0])
    assert not continuous()


def test_circuit():
    counts = Counter(r for r,m in builder('nishinomaru')())
    assert counts['lock']==100 and counts['scarf']+counts['splice']==116 and counts['patrol']==160
    assert counts.total()>10000
