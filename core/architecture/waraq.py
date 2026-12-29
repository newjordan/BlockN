"""Waraq: an overshot stamp mill between an elevated rag wash and two paper courts."""
from collections import Counter
from math import cos, sin, tau
import numpy as np
from .albolafia import JADE, OCHRE, RISE
from .dyeworks import inlet, X
from .grammar import Bounds, paved_below
from .historic import hull, sector_mesh
from .watercourt import origin

COURTS = (15, 33)
IRON = (72, 51, 42, 255)
PAPER = (249, 229, 178, 255)


def wash():
    yield 1.95, 9, 5.56, .4
    for i in range(3):
        v = 9+6*i
        yield v, v+5, 5.1-.4*i, 1.8
        yield v+5, v+6, 5.06-.4*i, .4


def compose(m):
    z, f = origin(m), m.y_f+RISE

    def lay(tag, x, y, v, w, h, d, color=None):
        start = len(m.placements)
        m.ashlar('wall', (x, f+y+h/2, z+v), (w,h,d), part=tag)
        if color:
            for p in m.placements[start:]:
                p.material = color

    lay('entry_mat', X-3, -.4, 4, 4,.4,2)
    lay('mill_floor', X+14, -.4, 24, 38,.4,38)
    for i in range(19):
        lay('mill_foundation', X+14,-6.48,6+2*i,38,6.08,.72)
    for x in (-4.5,32.5):
        if x>0 and (m.request.parameters.get('xativa') or m.request.parameters.get('kitab')):
            if m.request.parameters.get('kitab'):
                from .kitab import crossing
            else:
                from .xativa import crossing
            lay('curtain', X+x,0,14.5,1,6,15)
            lay('curtain', X+x,0,34.5,1,6,17)
            lay('lintel', X+x,4,24,1,2,4)
            crossing(m,lay,f,z)
        else:
            lay('curtain', X+x,0,25,1,6,36)
        for i in range(18):
            lay('merlon', X+x,6,7.5+2*i,1,.9,1)
    lay('curtain', X+14,0,42.5,36,6,1)
    for j in range(18):
        lay('merlon', X-3+2*j,6,42.5,1,.9,1)
    inlet(m,z,f,lay,'waraq.feed')
    for a,b,y,r in list(wash())[1:]:
        v = (a+b)/2
        if b < 27:  # Cantilever the last sill over the rotor.
            lay('wash_bed', X,0,v,4.2,y-.16,b-a)
        lay('rag_pool' if r>1 else 'spill', X,y-.16,v,2*r,.16,b-a,JADE)
        for s in (-1,1):
            lay('wash_rim', X+s*(2.1+r)/2,y-.16,v,2.1-r,.64,b-a,OCHRE)

    def piece(tag, j, mesh, color):
        m.mesh('finial',mesh,part=tag,mill_index=j)
        m.placements[-1].material = color

    stamp_hall(m, lay, piece, f, z, 'waraq')
    for v in COURTS:
        cx,cz = X+24,z+v
        for j in range(12):
            start = len(m.placements)
            lay('dry_pier',cx+1.55,0,v-5.8,.8,3.6,.8)
            m.ring('gallery_arch','x',cx,cz-5.8,1.15,f+3.6,.4,f'waraq.court.{v}.{j}',.25,.8,'mill')
            lay('frieze',cx,5.4,v-5.8,3.12,.6,.85,OCHRE)
            m.turn_by(start,tau*j/12,cx,cz)
        for k in range(20):
            a,b = k*.07,(k+1)*.07
            for j in range(60):
                t = (j+.5*(k%2))*tau/60
                mesh = sector_mesh(cx,cz,5.45*cos(a),5.45*cos(a)+.62,t,t+tau/60,
                                   f+6+6*sin(a),f+6+6*sin(b),5.45*cos(b),5.45*cos(b)+.62)
                piece('oculus_shell', (v,k,j),mesh,JADE if j%5 else OCHRE)
        for s in (-1,1):
            for x in (21,27):
                lay('rack',X+x,0,v+s*2,.16,3,.16,IRON)
            for y in (1.5,2.9):
                lay('rod',X+24,y,v+s*2,6,.1,.1,IRON)
                for j in range(7):
                    lay('sheet',X+21.6+.8*j,y-1.1,v+s*2,.69,1.1,.06,PAPER)


def intact(members):
    keys, parts = Counter(), Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            keys[t.get('opening_id')] += 1
        if 'mill_index' in t:
            parts[t['part'],t['mill_index']] += 1
    required = ['waraq.feed']+[f'waraq.roof.{i}' for i in range(32)]
    required += [f'waraq.line.{v}.{i}' for v in (24,32) for i in range(1,5)]
    required += [f'waraq.court.{v}.{j}' for v in COURTS for j in range(12)]
    return (all(keys[k]==1 for k in required) and all(parts['spindle',i]==1 for i in range(4)) and
            all(parts['float',i]==1 and parts['felloe',i]==2 and parts['arm',i]==2*(i%3==0) for i in range(24)) and
            all(parts[tag,i]==1 for tag in ('cam','pestle','shoe','tappet') for i in range(12)) and
            all(parts['oculus_shell',(v,k,j)]==1 for v in COURTS for k in range(20) for j in range(60)))


def lanes():
    for a,b,c,d in [(-4,-3,3,6),(-4,18,5.4,6.6),(16,17,6,40),(3,17,25.4,26.6),
                    (3,17,30,31),(3,4,6,26),(3,4,30,38),(-3.8,-2.8,6,39),(-3.5,17,37,38)]:
        yield a,b,0,c,d,2.1
    for v in COURTS:
        yield 16,31,0,v-.55,v+.55,2.1
    for a,b,y,r in wash():
        yield .02-r,r-.02,y,a,b,.2


def faults(m,boxes,routes=lanes):
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[X,m.y_f,origin(m)]
    for a,b,y,c,d,h in routes():
        lane = Bounds((a,y,c),(b,y+h,d))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(box) for box in near):
            yield lane


def stamp_hall(m, lay, piece, f, z, prefix):
    # Shaft runs east through twelve staggered tappets; the wheel occupies the headrace only.
    def radial(tag,j,x,w,a,r,R,t,color):
        piece(tag,j,hull([(X+x+dx,f+2.1+u*cos(a)-q*sin(a),z+28+u*sin(a)+q*cos(a))
                          for dx in (-w/2,w/2) for u in (r,R) for q in (-t,t)]),color)

    for i in range(24):
        a = tau*i/24
        radial('float',i,0,1.4,a,1.61,2,.05,JADE)
        for s in (-1,1):
            radial('felloe',i,s*.58,.14,a,1.54,1.75,.23,IRON)
            if not i%3:
                radial('arm',i,s*.58,.14,a,.1,1.56,.09,OCHRE)
    profile = [(.18*cos(tau*i/24),f+2.1+.18*sin(tau*i/24)) for i in range(24)]
    for i in range(4):
        piece('spindle',i,m.plate(profile,4.25,'z',z+28,X+.625+4.25*i),IRON)
    for x in (-1,2,15):
        lay('bearing',X+x,0,28,.64,1.92,1.2,OCHRE)
    for s in (-1,1):
        lay('mortar',X+8.5,0,29+s*.45,12,.73,.2,JADE)
        lay('guide',X+8.5,3.4,29+s*.25,13,.26,.16,IRON)
    for x in (2.25,14.75):
        lay('cheek',X+x,0,29,.5,3.4,1,OCHRE)
    lay('pulp',X+8.5,0,29,12,.3,.7,PAPER)
    for i in range(12):
        x = 3+i
        a = tau*i/12
        radial('cam',i,x,.25,a,.12,.68,.1,OCHRE)
        lift = max(0,.68*cos(a)-.15) if sin(a)>.25 else 0
        for tag,y,v,w,h,d,color in [('pestle',.7,29,.25,3.6,.3,IRON),('shoe',.3,29,.62,.4,.56,OCHRE),
                                    ('tappet',2.25,28.55,.36,.17,.6,OCHRE)]:
            piece(tag,i,hull([(X+x+u,f+y+lift+b,z+v+c) for u in (-w/2,w/2)
                              for b in (0,h) for c in (-d/2,d/2)]),color)
    for v in (24,32):
        for i in range(5):
            lay('respond',X+2+3*i,0,v,.8,3,.8)
            if i:
                m.ring('gallery_arch','x',X+.5+3*i,z+v,1.1,f+3,.4,f'{prefix}.line.{v}.{i}',0,.8,'mill')
        lay('spring',X+8,4.5,v,12.8,.5,.8)
    for i in range(32):
        m.ring('gallery_arch','z',z+28,X+1.8+.4*i,3.6,f+5,.4,f'{prefix}.roof.{i}',0,.4,'mill')
