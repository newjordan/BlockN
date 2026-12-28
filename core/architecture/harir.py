"""Harir — silk quarter with three vented copper houses and a split sun loft."""
from collections import Counter
from math import tau, cos, sin
import numpy as np
from .albolafia import RISE, JADE, OCHRE
from .dyeworks import X, DYES, inlet, basins, cascade
from .grammar import Bounds, paved_below
from .historic import sector_mesh, hull
from .watercourt import origin

HALLS = (14,26,38)
AISLES = (22,26)


def compose(m):
    z,f = origin(m),m.y_f+RISE

    def lay(tag,x,y,v,w,h,d,color=None):
        start = len(m.placements)
        m.ashlar('wall',(x,f+y+h/2,z+v),(w,h,d),part=tag)
        if color:
            for p in m.placements[start:]:
                p.material,p.substance = color,'glazed-tile'

    lay('entry_mat',X-2,-.4,4,6,.4,2)
    lay('silk_quay',X+12,-.4,25,34,.4,40)
    for i in range(20):
        lay('quay_wall',X+12,-6.48,6+2*i,34,6.08,.6)
    inlet(m,z,f,lay,'harir.feed')
    basins(lay)
    for index,v in enumerate(HALLS):
        x = X+11
        dye = DYES[index]
        for u in (-4.5,-1.5,1.5,4.5):
            for w in (-4.5,-1.5,1.5,4.5):
                if max(abs(u),abs(w))==4.5:
                    for y,h,r,col in [(0,.45,.9,dye),(.45,3.15,.6,None),(3.6,.4,.92,OCHRE)]:
                        lay('boiler_post',x+u,y,v+w,r,h,r,col)
        for s in (-1,1):
            for i in (-3,0,3):
                for axis,a,b in [('x',x+i,z+v+s*4.5),('z',z+v+i,x+s*4.5)]:
                    m.ring('gallery_arch',axis,a,b,1.17,f+4,.33,
                           f'harir.{v}.{axis}.{s}.{i}',.42,.64,'silk')
            lay('beam',x,5.92,v+s*4.5,9.9,.48,.9,dye)
            lay('beam',x+s*4.5,5.92,v,.9,.48,8.1,dye)
            for t in (-1,1):
                for k in range(3):
                    q = 2.6-.52*k
                    m.mesh('wall',hull([(x+s*a,f+5.92+.48*k+h,z+v+t*b) for h in (0,.48)
                           for a,b in ((4.05,4.05),(4.05,q),(q,4.05))]),part='hood_seat')
        # Bonded, decreasing-radius courses leave the crown open for steam.
        def belt(tag,k,n,r,R,y,h,color,shift=0):
            for j in range(n):
                a = (j+.5*(k%2))*tau/n
                mesh = sector_mesh(x,z+v,r,R,a,a+tau/n,f+y,f+y+h,r+shift,R+shift)
                m.mesh('wall',mesh,part=tag,house=v,bed=k,station=j)
                m.placements[-1].material = color
        for k in range(4):
            belt('steam_drum',k,56,4.06,4.84,6.4+.36*k,.36,JADE if k%2 else OCHRE)
        for k in range(16):
            a,b = 1.4*k/16,1.4*(k+1)/16
            belt('steam_shell',k,56,4.2*cos(a),4.2*cos(a)+.5,7.84+4.6*sin(a),
                 4.6*(sin(b)-sin(a)),JADE if k%4 else dye,4.2*(cos(b)-cos(a)))
        belt('steam_lip',0,24,.71,1.22,7.84+4.6*sin(1.4),.48,OCHRE)
        belt('firebed',0,32,.04,1.7,0,.55,DYES[1])
        belt('copper',0,32,1.3,1.48,.55,.83,OCHRE,.22)
        belt('liquor',0,32,.04,1.45,1.09,.06,dye)

    # Twin flights open onto a shared terrace; three arch files support the deck.
    for u in AISLES:
        for i in range(30):
            lay('silk_step',X+u,0,6+(i+.5)/3,2,.18*(i+1),1/3)
    for u in (20,24,28):
        for i in range(8):
            v = 16.5+4*i
            lay('loft_pier',X+u,0,v,1,3,1)
            lay('rail_post',X+u,5.4,v,.4,2.6,.4,OCHRE)
            if i:
                m.ring('gallery_arch','z',z+v-2,X+u,1.5,f+3,.5,f'harir.loft.{u}.{i}',0,1,'silk')
                lay('clothesline',X+u,7.82,v-2,.16,.18,3.6,JADE)
                for j in range(8):
                    lay('silk_loop',X+u,6,v-3.6+j*.45,.14,1.82,.32,DYES[(i+j//2+u//4)%4])
    lay('sun_deck',X+24,5,30.5,9,.4,29)


def intact(members):
    keys,parts = Counter(),Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            keys[t.get('opening_id')] += 1
        if 'house' in t:
            parts[t['house'],t['part'],t['bed'],t['station']] += 1
    wanted = ['harir.feed']+[f'harir.loft.{u}.{i}' for u in (20,24,28) for i in range(1,8)]
    for v in HALLS:
        wanted.extend(f'harir.{v}.{a}.{s}.{i}' for a in 'xz' for s in (-1,1) for i in (-3,0,3))
        for tag,beds,n in [('steam_shell',16,56),('steam_drum',4,56),('steam_lip',1,24),
                           ('copper',1,32),('liquor',1,32),('firebed',1,32)]:
            if any(parts[v,tag,k,j]!=1 for k in range(beds) for j in range(n)):
                return False
    return all(keys[key]==1 for key in wanted)


def faults(m,boxes):
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[X,m.y_f,origin(m)]
    active = (hi[:,2]>1.94)&(hi[:,1]>-1e-5)&(lo[:,1]<8)
    lo,hi = lo[active],hi[active]
    paths = [(-4.5,-3.5,0,3,6.9),(-4.5,27,0,5.1,6),(4,5,0,5.5,44),(17,18,0,5.5,44)]
    paths.append((17,27,0,18,19))
    for v in HALLS:
        paths.extend([(4,9,0,v-.5,v+.5),(13,18,0,v-.5,v+.5)])
        for s in (-1,1):
            paths.append((8,14,0,v+s*2.6-.5,v+s*2.6+.5))
            paths.append((10.5+s*2.6,11.5+s*2.6,0,v-3,v+3))
    for u in AISLES:
        paths.extend([(u-.6,u+.6,0,16,45),(u-.6,u+.6,5.4,16,45)])
        paths.extend((u-.6,u+.6,.18*(i+1),6+i/3,6+(i+1)/3) for i in range(30))
    for routes,h in [(paths,2.1),([(-r+.02,r-.02,y,a,b) for a,b,y,r in cascade()],.2)]:
        for a,b,y,c,d in routes:
            lane = Bounds((a,y,c),(b,y+h,d))
            ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
            near = [Bounds(lo[i],hi[i]) for i in ids]
            if not paved_below(lane,near) or any(lane.intersects(box) for box in near):
                yield lane
