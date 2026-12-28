"""Añil: a four-stage clarifier tapped off the last open bay of Albolafia."""
from collections import Counter
import numpy as np
from .albolafia import RISE, JADE, OCHRE
from .grammar import Bounds, paved_below
from .watercourt import origin

X = 39.5 - 23/12
DYES = ((43,65,134,255), (166,49,38,255), (219,150,43,255), JADE)


def cascade():
    # Start, end, invert, clear half-width. Overflow sills stand above the
    # settling beds; each sill discharges below the previous sill's level.
    yield 1.95,9,5.56,.4
    for i in range(4):
        v, y = 9+8*i, 4-1.2*i
        yield v,v+.4,y+1,.4
        yield v+.4,v+4.6,y,2.1
        if i==3:
            break
        for j in range(4):
            yield v+4.6+.85*j,v+5.45+.85*j,y+.7-.25*j,.4


def inlet(m,z,f,lay,key):
    for v in (3.5,8.5):
        lay('inlet_pier',X,0,v,1.2,5,1)
    m.ring('gallery_arch','z',z+6,X,2,f+2.4,.35,key,0,1.2,'dye')
    lay('inlet_bridge',X,4.75,6,1.2,.25,4)
    lay('inlet_cap',X,5,6,1.2,.4,6)
    lay('inlet_tile',X,5.4,5.475,.8,.16,7.05,JADE)
    for s in (-1,1):
        lay('inlet_lip',X+s*.5,5.4,5.575,.2,.5,6.85,OCHRE)


def compose(m):
    z, f = origin(m), m.y_f+RISE

    def lay(tag,x,y,v,w,h,d,color=None):
        start = len(m.placements)
        m.ashlar('wall',(x,f+y+h/2,z+v),(w,h,d),part=tag)
        if color:
            for p in m.placements[start:]:
                p.material, p.substance = color, 'glazed-tile'

    # A quay on cellular foundations, leaving a bridged passage under the inlet.
    for x in (32.5,X,43,48,53.5):
        lay('quay_pile',x,-6.6,22.5,1,6.2,39)
    lay('quay_paving',43,-.4,22.5,22,.4,39)
    inlet(m,z,f,lay,'indigo.feed')
    basins(lay)

    # Three files of superposed arches and two continuous masonry barrels.
    for x in (43,48,53):
        for i in range(9):
            v = 9+4*i
            lay('shoe',x,0,v,1,.42,1,JADE)
            lay('drum',x,.42,v,.64,2.18,.64)
            for level,y in enumerate((2.6,5.5)):
                lay('cushion',x,y,v,.96,.24,.96,OCHRE)
                lay('stilt',x,y+.24,v,.64,2.66 if not level else 1.68,.64)
                if i:
                    m.ring('gallery_arch','z',z+v-2,x,1.38,f+y+.24,.3,
                           f'indigo.{x}.{level}.{i}',.38 if not level else 0,.64,'dye')
        lay('cornice',x,7.42,25,.96,.28,33,OCHRE)
        lay('springer',x,7.7,25,.72,.6,33)
    for x in (45.5,50.5):
        for i in range(66):
            m.ring('gallery_arch','x',x,z+8.75+i*.5,2.14,f+8.3,.36,
                   f'indigo.roof.{x}.{i}',0,.5,'dye')
    # Glazed drying rails and two banks of colour samples leave both aisles open.
    for x in (43,53):
        for i in range(8):
            v = 11+4*i
            lay('rail',x,2.36,v,.14,.14,3.36,OCHRE)
            for j in (-1,0,1):
                lay('skein',x,.74,v+.94*j,.07,1.62,.8,DYES[(i+j)%4])


def intact(members):
    keys = Counter(p.parameters.get('opening_id') for p in members if p.parameters.get('keystone'))
    wanted = ['indigo.feed'] + [f'indigo.{x}.{k}.{i}' for x in (43,48,53)
                                for k in range(2) for i in range(1,9)]
    wanted.extend(f'indigo.roof.{x}.{i}' for x in (45.5,50.5) for i in range(66))
    return all(keys[name]==1 for name in wanted)


def faults(m,boxes):
    z = origin(m)
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    paths = [(33.2,34.3,0,2,6.6),(33.2,51,0,5.4,6.6),
             (40.6,42,0,6,41),
             (45,46,0,6,41),(50,51,0,6,41)]
    for a,b,c,d,e in paths + [(X-r+.02,X+r-.02,y,v,w) for v,w,y,r in cascade()]:
        y = m.y_f+c
        lane = Bounds((a,y,z+d),(b,y+(2.1 if not c else .26),z+e))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(box) for box in near):
            yield lane


def basins(lay):
    for a,b,y,r in list(cascade())[1:]:
        v = (a+b)/2
        wide = r>1
        width = 5 if wide or (a-9)%8<5 else 1.2
        lay('cistern',X,0,v,width,y-.12,b-a)
        lay('settler' if wide else 'fall',X,y-.12,v,2*r,.12,b-a,JADE)
        for s in (-1,1):
            t = width/2-r
            lay('cheek_tile',X+s*(r+t/2),y-.12,v,t,.12+(.98 if wide else .3),b-a,OCHRE)
    lay('end_dam',X,0,37.8,5,1.38,.4,OCHRE)
