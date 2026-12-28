import numpy as np
from core.architecture.jokamachi import canal, yaguramon, block


def test_watchroom_bearings():
    stock = {}
    for role, mesh in yaguramon():
        assert mesh.is_volume
        stock.setdefault(role, []).append(mesh.bounds)
    for above, below, count in [('hashira','pad',1), ('girder','hashira',3),
                                ('joist','girder',2), ('deck','joist',11),
                                ('plate','post',5), ('beam','plate',2),
                                ('king','beam',1), ('ridge','king',5)]:
        def supported(parts):
            return all(sum(abs(lo[1]-b[1]) < 1e-7 and
                           min((np.minimum(hi,b)-np.maximum(lo,a))[::2]) > .01
                           for a,b in parts) == count for lo,hi in stock[above])
        assert supported(stock[below])
        assert not supported(stock[below][1:])


def test_road_through_gate():
    def open_lane(parts):
        return all(a[0]>=2 or b[0]<=-2 or a[1]>=3.8 or b[1]<=0 for a,b in parts)
    bounds = [m.bounds for _,m in yaguramon()]
    assert open_lane(bounds)
    assert not open_lane(bounds+[block(-3,3,1,1.2,-.1,.1).bounds])


def test_both_zigzags_meet_quays():
    parts = list(canal())
    for side in (-1, 1):
        boards = sorted((m.bounds for role,m in parts if role=='board' and m.centroid[0]*side>0),
                        key=lambda b:b[0,2])
        def connected(run):
            return (np.isclose(run[0][0,2], -7.4) and np.isclose(run[-1][1,2], 7.4)
                    and all(abs(b[1,1])<1e-7 for b in run)
                    and all(abs(a[1,2]-b[0,2])<1e-7 and
                            min(a[1,0],b[1,0])-max(a[0,0],b[0,0])>1.5
                            for a,b in zip(run,run[1:])))
        assert connected(boards)
        del boards[len(boards)//2]
        assert not connected(boards)
