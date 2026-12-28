import numpy as np
from core.architecture.hammerbeam import frame, members, roof
from core.architecture.timber_monuments import builder


def test_clear_span():
    assert builder('hammerbeam') is members
    beams = [m.bounds for r,m in members() if r=='hammer']
    assert len(beams)==26 and len(set(b[0,2] for b in beams))==13
    assert np.isclose(max(b[1,0] for b in beams)-min(b[0,0] for b in beams),23.1)
    assert all(m.bounds[0,1]>=17.94 or abs(m.centroid[0])>5 for r,m in frame(0) if r!='bow')


def test_radial_seams():
    parts = [m for r,m in frame(0) if r=='bow']
    def intact(ms):
        _,n = np.unique(np.vstack([m.vertices for m in ms]).round(6),axis=0,return_counts=True)
        return (n==1).sum()==32 and (n==2).sum()==176
    assert intact(parts) and not intact(parts[:7]+parts[8:])


def test_wall_bearing():
    parts = [(r,m.bounds) for r,m in frame(0) if m.centroid[0]>0]
    def supported(ms):
        levels = sorted((b[0,1],b[1,1]) for r,b in ms if r in ('corbel','wallpost','hammer','hammerpost'))
        return np.allclose([6]+[b for a,b in levels],[a for a,b in levels]+[16.3])
    assert supported(parts) and not supported(parts[1:])


def test_lantern_throat():
    boxes = [m.bounds for r,m in roof() if r in ('common','slate','blue','lead','purlin')]
    def open_flue(bs):
        return all(a[0]>=2 or b[0]<=-2 or a[2]>=2.5 or b[2]<=-2.5 for a,b in bs)
    assert open_flue(boxes) and not open_flue(boxes+[np.array([[-2,24,-1],[2,24.2,1]])])
