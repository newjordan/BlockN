"""Azud — three hillside decantation courts with independent lateral scour barrels."""
from collections import Counter
import numpy as np
from .albolafia import RISE, JADE, OCHRE
from .dyeworks import X, inlet
from .grammar import Bounds, paved_below
from .watercourt import origin

COURTS = ((14,4.5),(30,1.5),(46,-1.5))
COBALT = (34,66,127,255)


def stairs():
    for i in range(25):
        yield -11,7+i*.32,.32,.18*(i+1)
    for v,y in COURTS[:-1]:
        for i in range(15):
            yield -7,v+5+.4*i,.4,y-.2*(i+1)


def compose(m):
    z,f = origin(m),m.y_f+RISE

    def lay(tag,x,y,v,w,h,d,color=None):
        start = len(m.placements)
        m.ashlar('wall',(x,f+y+h/2,z+v),(w,h,d),part=tag)
        if color:
            for p in m.placements[start:]:
                p.material,p.substance = color,'glazed-tile'

    def base(tag,u,v,w,d,y,color=None):
        lay(tag,X+u,y-.32,v,w,.32,d,color)
        # Cross foundations below the hill terraces.
        n = int(np.ceil(d/2))
        for j in range(n):
            lay('crosswall',X+u,-6.48,v-d/2+(j+.5)*d/n,w,y+6.16,.48)

    base('approach',-6,6,12,2,0)
    base('entry',-4,4,2,2,0)
    inlet(m,z,f,lay,'azud.feed')
    base('landing',-10.5,16,3,2,4.5)
    for u,a,d,h in stairs():
        lay('azud_step',X+u,-6.48,a+d/2,2,h+6.48,d)
    for v,y in COURTS:
        base('decant',0,v,8,10,y,JADE)
        base('promenade',-6.5,v,5,10,y)
        lay('pool_edge',X-4.2,y,v,.4,.82,10,COBALT)
        for s in (-1,1):
            lay('sluice',X+4.2,y+.36,v+s*1.55,.4,.46,2.1,OCHRE)
            lay('wing_wall',X+4.2,y-.32,v+s*3.8,.4,1.14,2.4)
            for t in (-1,1):
                lay('weir',X+t*2.2,y,v+s*4.8,3.6,.82,.4,OCHRE)
        if v!=46:
            for j in range(12):
                h = y+.5-.27*j
                a = v+5.25+.5*j
                lay('fall_back',X,-6.48,a,1.6,h+6.32,.5)
                lay('azud_fall',X,h-.16,a,.8,.16,.5,JADE)
                for s in (-1,1):
                    lay('fall_lip',X+s*.6,h-.16,a,.4,.49,.5,COBALT)
        else:
            lay('stop_log',X,y,v+4.8,.8,.82,.4,OCHRE)
        # Open discharge to the east, flanked by two dry maintenance benches.
        base('flush',11,v,14,1,y,JADE)
        for s in (-1,1):
            base('bench',11,v+s*1.55,14,2.1,y+.36)
            lay('scour_wall',X+11.2,y+.36,v+s*2.3,13.6,1.94,.6)
        for i in range(34):
            m.ring('gallery_arch','z',z+v,X+4.6+.4*i,2,f+y+2.3,.48,
                   f'azud.{v}.flush.{i}',0,.4,'scour')
        # Two stacked orders on each side of the hill stair, with a keyed roof.
        for u in (-8.6,-5.4):
            for a in (-4,0,4):
                x = X+u
                lay('shoe',x,y,v+a,.8,.35,.8,COBALT)
                lay('shaft',x,y+.35,v+a,.62,2.15,.62)
                for k,h in enumerate((2.5,5.1)):
                    lay('impost',x,y+h,v+a,.84,.25,.84,OCHRE)
                    lay('respond',x,y+h+.25,v+a,.62,2.35 if not k else 2,.62)
                    if a:
                        m.ring('gallery_arch','z',z+v+a/2,x,1.58,f+y+h+.25,.32,
                               f'azud.{v}.{u}.{a}.{k}',.36 if not k else 0,.62,'inspection')
            lay('frieze',X+u,y+7.35,v,.8,.35,8.8,COBALT)
        for i in range(22):
            m.ring('gallery_arch','x',X-7,z+v-4.2+.4*i,1.3,f+y+7.7,.4,
                   f'azud.{v}.roof.{i}',0,.4,'inspection')


def intact(members):
    keys = Counter(p.parameters.get('opening_id') for p in members if p.parameters.get('keystone'))
    wanted = ['azud.feed']
    for v,_ in COURTS:
        wanted += [f'azud.{v}.{tag}.{i}' for tag,n in [('roof',22),('flush',34)] for i in range(n)]
        wanted += [f'azud.{v}.{u}.{a}.{k}' for u in (-8.6,-5.4) for a in (-4,4) for k in range(2)]
    return all(keys[key]==1 for key in wanted)


def faults(m,boxes):
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    z = origin(m)
    paths = [(-4.4,-3.4,0,3,6),(-11.5,-3.5,0,5.5,6.5),(-11.5,-10.5,0,6,7),
             (-11.5,-7,4.5,15.5,16.5)]
    paths.extend((u-.6,u+.6,h,a,a+d) for u,a,d,h in stairs())
    wet = [(-.39,.39,5.56,1.95,9)]
    for v,y in COURTS:
        paths.append((-7.6,-6.4,y,v-5,v+5))
        wet.extend([(-4,4,y,v-4.6,v+4.6),(4,18,y,v-.48,v+.48),(-.39,.39,y,v-5,v-4.6)])
        for s in (-1,1):
            b = v+s*1.25
            paths.append((4.4,18,y+.36,b-.44,b+.44))
        if v!=46:
            wet.append((-.39,.39,y,v+4.6,v+5))
            wet.extend((-.39,.39,y+.5-.27*j,v+5+.5*j,v+5.5+.5*j) for j in range(12))
    for routes,h in ((paths,2.1),(wet,.16)):
        for a,b,y,c,d in routes:
            floor = m.y_f+y
            lane = Bounds((X+a,floor,z+c),(X+b,floor+h,z+d))
            ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
            near = [Bounds(lo[i],hi[i]) for i in ids]
            if not paved_below(lane,near) or any(lane.intersects(box) for box in near):
                yield lane
