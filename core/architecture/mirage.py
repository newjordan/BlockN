"""Mirage — a palace on the noria branch, with two gardens above a shaded walk."""
from collections import Counter
from math import tau, sin, cos
import numpy as np
from .albolafia import RISE, JADE, OCHRE
from .dyeworks import X, inlet
from .grammar import Bounds, paved_below
from .historic import hull, sector_mesh
from .watercourt import origin

C = X+16.6
IVORY = (247,226,180,255)
BLUE = (37,86,141,255)
GARDENS = [(9,22,.4),(22,29,1.5),(29,34,.4),(34,41,1.5),(41,45.9,.4)]


def falls():
    for i in range(19):
        yield X+4+.4*i, 5.56-.29*(i+1)


def compose(m):
    z,f = origin(m),m.y_f+RISE

    def lay(tag,x,y,v,w,h,d,color=None):
        first = len(m.placements)
        m.ashlar('wall',(x,f+y+h/2,z+v),(w,h,d),part=tag)
        if color:
            for p in m.placements[first:]:
                p.material,p.substance = color,'glazed-tile'

    # Separate pool bed; a narrow dogleg connects the river gallery to the court.
    lay('threshold',X-3, -.4,6,4,.4,6)
    lay('threshold',X+1.5, -.4,7,5,.4,4)
    # Foundation cross walls carry both the sunken tile field and its walks.
    for i in range(18):
        lay('stylobate',X+13,-6.6,10+4*i,36,6.2,.85)
    lay('return',X-4.5,-6.6,6,1,6.2,6)
    for a,b,v,d in [(-5,11.6,45,72),(21.6,31,45,72),(11.6,21.6,19,20),(11.6,21.6,71,20)]:
        lay('court',X+(a+b)/2,-.4,v,b-a,.4,d)
    lay('mirror',C,-.4,45,10,.28,32,JADE)
    for s in (-1,1):
        lay('inlay',C+s*5.2,0,45,.4,.035,32,BLUE)
        lay('inlay',C,0,45+s*16.2,10.8,.035,.4,BLUE)
    inlet(m,z,f,lay,'mirage.feed')
    lay('carrier',X,0,14,1.2,5.4,10)
    for i in range(30):
        lay('garden_step',X-2.5,0,9+(i+.5)/3,2,.18*(i+1),1/3)
    # Two files of longitudinal arches; transverse vault stones lock into their heads.
    for s in (-1,1):
        x = X+s*3.5
        for i in range(8):
            v = 19.5+4*i
            lay('pier',x,0,v,1,2.5,1)
            if i:
                m.ring('gallery_arch','z',z+v-2,x,1.5,f+2.5,.5,f'mirage.walk.{s}.{i}',0,1,'garden')
        lay('string',x,4.5,33.5,1,.5,29,OCHRE)
        for a,b in ([(19,45),(46,48)] if s==1 else [(19,48)]):
            lay('rail',x+s*.35,5.4,(a+b)/2,.3,.78,b-a,BLUE)
    for i in range(58):
        for j in range(21):
            a,b = tau*j/42,tau*(j+1)/42
            profile = [(r*cos(t),f+3.65+h*sin(t)) for r,h,angles in
                       ((3.38,1.35,(a,b)),(3,1,(b,a))) for t in angles]
            m.mesh('gallery_arch',m.plate(profile,.5,'x',X,z+19.25+.5*i),
                   opening_id=f'mirage.vault.{i}',keystone=j==10,course=j)
    lay('deck',X,5,33.5,8,.4,29)
    for a,b,r in GARDENS:
        lay('lily',X,5.4,(a+b)/2,2*r,.16,b-a,JADE)
        for s in (-1,1):
            end = 45.1 if s==1 and b==45.9 else b
            lay('border',X+s*(r+.1),5.4,(a+end)/2,.2,.48,end-a,OCHRE)
            if r>1:
                for v in (a+.1,b-.1):
                    lay('border',X+s*1.05,5.56,v,.9,.32,.2,OCHRE)
    lay('border',X-.1,5.4,46,.99,.48,.2,OCHRE)
    lay('outlet',X+2.2,5.4,45.5,3.6,.16,.8,JADE)
    for s in (-1,1):
        lay('rim',X+2.2,5.4,45.5+s*.5,3.6,.48,.2,OCHRE)
    for x,y in falls():
        lay('chadar',x+.2,0,45.5,.4,y,.8,JADE)
        for s in (-1,1):
            lay('cheek',x+.2,0,45.5+s*.5,.4,y+.28,.2,OCHRE)
    for v in (20,70):
        canopy(m,z,f,v,lay)


def canopy(m,z,f,v,lay):
    for u in (-6,-2,2,6):
        for w in (-6,-2,2,6):
            if max(abs(u),abs(w))==6:
                for y,h,d,color in [(0,.4,1,BLUE),(.4,3.6,.62,None),(4,.36,.94,OCHRE)]:
                    lay('peristyle',C+u,y,v+w,d,h,d,color)
    for s in (-1,1):
        for i in (-4,0,4):
            for axis,a,b in [('x',C+i,z+v+s*6),('z',z+v+i,C+s*6)]:
                m.ring('gallery_arch',axis,a,b,1.62,f+4.36,.38,
                       f'mirage.{v}.{axis}.{s}.{i}',.55,.66,'garden')
        # Square to circular transition on four deep corbel courses.
        for k in range(4):
            r = 5.95-.47*k
            lay('squinch',C,6.91+.36*k,v+s*r,2*r+.9,.36,.9,JADE if k%2 else IVORY)
            lay('squinch',C+s*r,6.91+.36*k,v,.9,.36,2*r-.9,JADE if k%2 else IVORY)
        for t in (-1,1):
            # Seat the diagonal sectors on triangular infill at the last two beds.
            for k in (2,3):
                r = 5.5-.47*k
                points = [(C+s*a,f+6.91+.36*k+h,z+v+t*b) for h in (0,.36)
                          for a,b in ((r,r),(r,2.4),(2.4,r))]
                m.mesh('wall',hull(points),part='corner_seat')
    # Staggered voussoir beds; a tapered pendant under each projecting nose.
    for k in range(10):
        r,y,n = 4.95-.44*k,f+8.35+.43*k,60-5*k
        for j in range(n):
            a,b = (j+.5*(k%2))*tau/n,(j+1+.5*(k%2))*tau/n
            m.mesh('wall',sector_mesh(C,z+v,r-.74,r,a,b,y,y+.43),
                   part='shell_tile',tier=k,station=j,court=v)
            m.placements[-1].substance = 'glazed-tile'
            m.placements[-1].material = BLUE if k%2 else JADE
            t = (a+b)/2
            points = [(C+(r-.54+u)*cos(t)-w*sin(t),y-h,z+v+(r-.54+u)*sin(t)+w*cos(t))
                      for d,h in ((.19,0),(.025,.73 if j%2 else .4))
                      for u in (-d,d) for w in (-d,d)]
            m.mesh('capital',hull(points),part='pendant',tier=k,station=j,court=v)
            m.placements[-1].material = OCHRE if j%2 else IVORY
    lay('boss',C,12.65,v,1.2,.45,1.2,OCHRE)
    lay('spire',C,13.1,v,.45,1.35,.45,BLUE)


def intact(members):
    keys = Counter(p.parameters.get('opening_id') for p in members if p.parameters.get('keystone'))
    wanted = ['mirage.feed']+[f'mirage.vault.{i}' for i in range(58)]
    wanted += [f'mirage.walk.{s}.{i}' for s in (-1,1) for i in range(1,8)]
    wanted += [f'mirage.{v}.{a}.{s}.{i}' for v in (20,70) for a in 'xz' for s in (-1,1) for i in (-4,0,4)]
    cells = Counter((q['part'],q['court'],q['tier'],q['station']) for p in members
                    if (q:=p.parameters).get('part') in ('pendant','shell_tile') and 'court' in q)
    return all(keys[k]==1 for k in wanted) and all(
        cells[tag,v,k,j]==1 for tag in ('pendant','shell_tile') for v in (20,70)
        for k in range(10) for j in range(60-5*k))


def faults(m,boxes):
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    z = origin(m)
    paths = [(33.2,34.3,0,2,6.6),(33.2,X+3,0,5.4,6.6),(X-3,X-2,0,6,9),
             (X+1.5,X+2.5,0,6,49),(X+2,C-8,0,21,22),(C-8.5,C-7.5,0,20,22),
             (C-8,C+8,0,19.5,20.5),(C+7,C+8,0,20,70),
             (C-1,C+8,0,69.5,70.5),(C-.6,C+.6,0,12,28),(C-.6,C+.6,0,62,78),
             (X-3,X-2,5.4,19,47),(X-3,X+3,5.4,46.5,47.5),(X+2,X+3,5.4,20,44.9)]
    paths.extend((X-3,X-2,.18*(i+1),9+i/3,9+(i+1)/3) for i in range(30))
    wet = [(X-.38,X+.38,5.56,1.95,45.9),(X+.4,X+4,5.56,45.12,45.88),(C-5,C+5,-.12,29,61)]
    wet.extend((X-r,X+r,5.56,a+.2,b-.2) for a,b,r in GARDENS if r>1)
    wet.extend((x,x+.4,y,45.12,45.88) for x,y in falls())
    for routes,h in ((paths,2.1),(wet,.15)):
        for a,b,y,c,d in routes:
            floor = m.y_f+y
            lane = Bounds((a,floor,z+c),(b,floor+h,z+d))
            ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
            near = [Bounds(lo[i],hi[i]) for i in ids]
            if not paved_below(lane,near) or any(lane.intersects(box) for box in near):
                yield lane
