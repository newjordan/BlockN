import numpy as np
import pytest
from core.architecture import kanayama as k
from core.architecture.timber_monuments import builder


def test_retention():
    parts = list(k.wheelset())
    assert all(m.is_volume for _,m in parts)
    tips = [m for r,m in parts if r=='tip']
    dogs = [m for r,m in parts if r=='dog']
    assert len(tips)==2 and all(m.euler_number==0 for m in tips)
    def locked():
        return len(dogs)==2 and all(
            np.allclose(d.bounds[:,1:], [t.vertices[4:8,1:].min(0),t.vertices[4:8,1:].max(0)])
            and d.bounds[0,0]<-.25 and d.bounds[1,0]>.25 for d,t in zip(dogs,tips))
    assert locked()
    dogs[0].apply_translation([.2,0,0])
    assert not locked()
    dogs.pop(0)
    assert not locked()


@pytest.mark.parametrize('travel',[4,11,18,32])
def test_counterrun(travel):
    parts = list(k.haul(travel))+list(k.haul(36-travel))
    ropes = [m for r,m in parts if r=='rope']
    wheels = [m for r,m in parts if r=='wheel']
    drums = [m for r,m in parts if r=='drum']
    def contact():
        return (np.isclose(sum(m.extents[0] for m in ropes),36) and
                all(np.isclose(w.bounds[0,1],0) for w in wheels) and
                all(np.isclose(d.bounds[0,1],r.bounds[1,1]) for d,r in zip(drums,ropes)))
    assert len(wheels)==8 and len(drums)==2 and contact()
    wheels[0].apply_translation([0,.1,0])
    assert not contact()
    wheels[0].apply_translation([0,-.1,0])
    drums[0].apply_translation([0,.1,0])
    assert not contact()


def test_overrun():
    with pytest.raises(ValueError):
        next(builder('kanayama')(33))
