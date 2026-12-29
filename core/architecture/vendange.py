"""La Vendange — paired gravity flumes under the abbey's vintage bells."""
from math import pi, tau
import numpy as np
import trimesh
from .vinea import site, faults as check, routes as vineyard
from .hortus import arcade
from .historic import sector_mesh


def vendange(c):
    x,z = site(c)
    cap,floor = 'pier_capital','cloister_floor'

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-t),(w,h,d),vendange=tag)

    def piece(tag,u,t,y,w,d,h,role='bell_beam'):
        c.add(role,(x+u,c.b+y+h/2,z-t),(w,h,d),vendange=tag)

    def vessel(u,t,h):
        bed('dais',u,t,-11.4,3.6,3.6,.4,cap)
        for i in range(32):
            for r,b,H,role in [(1,0,h,'bell_beam'),*[(1.12,j*(h-.2)/4,.2,'bell') for j in range(5)]]:
                m = sector_mesh(x+u,z-t,r,r+.12,tau*i/32,tau*(i+1)/32,c.b-11+b,c.b-11+b+H)
                c.mesh(role,m,vendange=('stave' if not b and r==1 else 'band',u,t,i))
        c.add('bell_beam',(x+u,c.b-11.25+h,z-t),(2,.2,2),'CYLINDER',radius=1,vendange='wine')
        c.placements[-1].material = (131,22,55,255)

    # Central stair descends between independent raised flumes.
    for i in range(12):
        bed('step',0,84.25+i*.5,-12,4,.5,2.8-.2*i,'approach_step')
    bed('walk',0,105,-12,4,30,.6,floor)
    for s in (-1,1):
        u = s*6
        bed('press',u,82,-9,4,4,4.3)
        for a in (-1,1):
            piece('post',u+a*1.6,82,-4.7,.46,.65,5)
            bed('curb',u+a*1.2,82,-4.7,.22,4,.62,cap)
        piece('yoke',u,82,.3,4,.65,.58)
        piece('screw',u,82,-3.6,.42,.42,5.6,'bell')
        piece('lever',u,82,1.6,4,.18,.18)
        for a in (-1,1):
            piece('platen',u+a*.5,82,-3.84,1,3,.24)
        piece(('juice',s,0),u,82,-4.7,1.4,4,.2)
        for i in range(6):
            t,y = 87+6*i,-4.9-.2*i
            c.arch('nave_arcade',x+u,c.b-12,z-t,6,11.6+y,1.4,.45,pi/2,cusped=True)
            bed('invert',u,t,y-.4,1.4,6,.4)
            for a in (-1,1):
                bed('lip',u+a*.55,t,y,.3,6,.5,cap)
            piece(('juice',s,2*i+1),u,t-2.9,y,.8,.2,.4)
            piece(('juice',s,2*i+2),u,t+.1,y,.8,5.8,.2)
        piece(('juice',s,13),u,120.9,-5.9,.8,1.8,.2)
        piece('spout',u,120.9,-6.1,1,1.8,.2)
        piece(('juice',s,14),u,121.9,-6.65,.8,.2,.95)

    # Four compound piers carry three progressively subdivided sound stages.
    for s in (-1,1):
        for a in (-1,1):
            bed('buttress',9*s,102+9*a,-12,2,2,18)
            c.spire(x+9*s,c.b+6,z-102-9*a,2,8,'pinnacle')
        for rot in (0,1):
            def frame(q):
                return (8*s,102+q) if rot else (q,102+8*s)
            p,v = frame(0)
            c.arch('nave_arcade',x+p,c.b-12,z-v,16,17,1.6,1,rot*pi/2,cusped=True)
            for j in range(4):
                y = 5+j*9
                bed('string',p,v,y,2 if rot else 18,18 if rot else 2,.8,cap)
                if j==3:
                    break
                pitch = 16/(j+2)
                for i in range(j+2):
                    u,t = frame(-8+pitch*(i+.5))
                    c.arch('tower_lancet',x+u,c.b+y+.8,z-t,pitch,8.2,1.2,.51,rot*pi/2,cusped=True)
            bed('order',8*s,102+8*(-1)**rot,5.8,1.44,1.44,26.2)
            c.spire(x+s*8,c.b+32.8,z-102-8*(-1)**rot,2,9,'pinnacle')
    for j in range(3):
        y = 13+9*j
        piece('bearer',0,102,y,14.98,.64,.64)
        for a in (-1,1):
            bed('seat',a*7.5,102,y-7.2,1.5,1,7.2,cap)
        for i in range(-1,2):
            r = .79-.08*j-.04*abs(i)
            bell = trimesh.creation.revolve(np.array([(0,2),(.52,2),(.68,.6),(1,0),(.86,0),(.56,.6),(.4,1.87),(0,1.87),(0,2)])[::-1]*r,sections=40)
            bell.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
            c.mesh('bell',bell.apply_translation((x+4.8*i,c.b+y-2*r,z-102)),vendange='bourdon')
    bed('crown',0,102,32.8,16,16,.6,floor)
    c.spire(x,c.b+33.4,z-102,11,22)

    bay = arcade(c,x,z,bed,'vendange')
    for t in range(123,153,6):
        for u in range(-12,13,6):
            bed('cellar',u,t,-12,6,6,.6,floor)
            bay(u,t,-11.4)
            if u:
                vessel(u,t-1 if t==123 and abs(u)==6 else t,4.5 if t==123 and abs(u)==6 else 2.9)
            if abs(u)==12:
                c.window('clerestory_frame',x+u*1.25,c.b-11.4,z-t,5,7,.45,pi/2)


def routes():
    yield from vineyard()
    for i in range(12):
        yield 0,-84.25-i*.5,-9.2-.2*i
    for i in range(120):
        yield 0,-90.25-.5*i,-11.4
    for t in range(123,153,6):
        for i in range(-28,29):
            yield i*.5,-t-2.2,-11.4


def faults(c,tri,samples=None):
    yield from check(c,tri,routes() if samples is None else samples)


def leaks(bounds):
    for s in (-1,1):
        for i in range(14):
            a,b = ('juice',s,i),('juice',s,i+1)
            if a not in bounds or b not in bounds:
                yield a,b
                continue
            lo,hi = bounds[a]
            low,high = bounds[b]
            joint = np.minimum(hi,high)-np.maximum(lo,low)
            if min(joint[:2])<.19 or abs(joint[2])>1e-5 or high[1]>hi[1]+1e-5:
                yield a,b
