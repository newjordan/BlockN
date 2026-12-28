import numpy as np
from core.architecture import nanendo as hall
from core.architecture.timber_monuments import builder


def test_scarf_sections():
    assert builder('nanendo') is hall.members
    for r,h in [(4,13),(7,10.9),(10,9.4)]:
        parts = list(hall.scarf(r,h))
        def full(stock):
            # Unroll the sector to the centreline before testing both key shoulders.
            boxes = []
            for _,m in stock:
                x,y,z = m.vertices.T
                t = -r*x/z
                boxes.append((t.min(),t.max(),y.min(),y.max()))
            return all(sum(a<x<b and c<y<d for a,b,c,d in boxes)==1
                       for x in (-.6,-.27,0,.27,.6) for y in h-np.array([.03,.13,.19,.29]))
        assert full(parts)
        assert not full(parts[:-1])
        parts[1][1].apply_translation([0,.1,0])
        assert not full(parts)


def test_hammer_bearings():
    parts = list(hall.truss())
    ties = [m.bounds for role,m in parts if role=='hammer']
    knees = [m.vertices for role,m in parts if role=='knee']
    chords = [m.bounds for role,m in parts if role=="chord"]
    for v in knees:
        foot = v[v[:,1]==v[:,1].min()]
        assert any(np.all(foot>=a-1e-8) and np.all(foot<=b+1e-8) for a,b in chords)
    def bears(stock):
        return all(any(np.isclose(v[:,1].max(),a[1]) and
                       a[0]<v[v[:,1]==v[:,1].max(),0].mean()<b[0] and
                       a[2]<v[:,2].max()<b[2] for v in stock) for a,b in ties)
    assert len(ties)==2 and bears(knees) and not bears(knees[1:])


def test_cusp_support():
    parts = list(hall.porch())
    rafters = [m.vertices for role,m in parts if role=='rafter']
    props = [m.vertices for role,m in parts if role=='prop']
    def seated(stock):
        for beam in rafters:
            feet = [v for v in stock if abs(v[:,0].mean()-beam[:,0].mean())<.01]
            if len(feet)!=3:
                return False
            for v in feet:
                for x in np.unique(v[:,0]):
                    y = [beam[beam[:,0]==a,1].min() for a in np.unique(beam[:,0])]
                    if not np.isclose(v[v[:,0]==x,1].max(),np.interp(x,np.unique(beam[:,0]),y)):
                        return False
        return True
    assert len(rafters)==32 and seated(props) and not seated(props[1:])
    props[-1][:,1] -= .05
    assert not seated(props)
