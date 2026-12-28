from collections import defaultdict
from math import pi
import numpy as np
import pytest
from core.architecture.bunraku import trap, scenery
from core.architecture.timber_monuments import builder


def test_trap_lock():
    for high in (False,True):
        stock = list(trap(high))
        dogs = [m for r,m in stock if r=='dog']
        def locked():
            if len(dogs)!=2:
                return False
            for dog in dogs:
                a,b = dog.bounds
                contacts = []
                for role,m in stock:
                    if role not in ('ram','guide'):
                        continue
                    lo,hi = m.bounds
                    overlap = np.minimum(b,hi)-np.maximum(a,lo)
                    if min(overlap)>1e-8:
                        return False
                    if min(overlap[[0,2]])>0 and np.isclose(overlap[1],0):
                        if a[2]>lo[2] or b[2]<hi[2]:
                            return False
                        contacts.append(role)
                if contacts.count('ram')!=2 or contacts.count('guide')!=4:
                    return False
            return True
        assert locked()
        dog = dogs.pop()
        assert not locked()
        dogs.append(dog)
        dog.apply_translation([0,0,.45])
        assert not locked()


def test_split_sweep():
    for angle,gap in ((0,0),(pi/9,.75),(pi,1)):
        parts = list(scenery(angle,gap))
        def clears():
            return all(np.linalg.norm(m.vertices[:,[0,2]],axis=1).max()<5*np.cos(pi/48)
                       for _,m in parts)
        assert clears()
        leaves = np.vstack([m.vertices for r,m in parts if r=='silk'])
        assert np.isclose(abs(leaves @ [np.cos(angle),0,np.sin(angle)]).min(),gap)
        parts[0][1].apply_translation([-.5*np.cos(angle),0,-.5*np.sin(angle)])
        assert not clears()
    with pytest.raises(ValueError):
        list(scenery(0,1.1))


def test_galleries():
    stock = defaultdict(list)
    for r,m in builder('bunraku')():
        if r in ('walk','ledger','dog','stair','roller'):
            stock[r].append(m)
    assert [len(stock[k]) for k in ('walk','ledger','dog','stair','roller')]==[66,33,4,60,24]
    def seated():
        return all(np.isclose(m.bounds[1,1],stock['walk'][22*(i%3)].bounds[0,1])
                   for i,m in enumerate(stock['ledger']))
    assert seated()
    stock['ledger'][17].apply_translation([0,-.1,0])
    assert not seated()
