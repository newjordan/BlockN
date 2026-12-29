"""Le Poids du Froment — the tithe scales and mirrored gravity slides."""
from math import pi, tau
import numpy as np
from .granarium import site, routes as bins
from .stone_routes import blocked
from .hortus import arcade
from .historic import sector_mesh


N = 120


def froment(c):
    x,z = site(c)
    floor,cap = 'cloister_floor','pier_capital'

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-t),(w,h,d),froment=tag)

    def piece(tag,u,t,y,w,d,h,role='bell_beam'):
        c.add(role,(x+u,c.b+y+h/2,z-t),(w,h,d),froment=tag)

    # Four longitudinal walls of pointed arches below three parallel rib walks.
    bay = arcade(c,x,z,bed,'froment')
    bed('cliff',0,69,-20,54,6,8)
    for u in (-8.5,-3,3,8.5):
        for i in range(4):
            t = 72+12*i
            bed('cutwater',u,t,-20,1.6,2,10.4)
            if i<3:
                c.arch('nave_arcade',x+u,c.b-20,z-t-6,12,10.4,1.2,.72,pi/2)
    for t in range(75,108,6):
        for u in (-6,0,6):
            bed('deck',u,t,-9.6,6,6,.6,floor)
            bay(u,t,-9)
            if not u:
                continue
            c.window('clerestory_frame',x+1.5*u,c.b-9,z-t,5,7,.42,pi/2)
            # Beam pivots in a fork; each suspended pan has four corner ties.
            bed('scale',u,t,-9,4.6,2.4,.35,cap)
            for b in (-1,1):
                piece('fork',u,t+.29*b,-8.65,.35,.24,4)
                piece('pointer',u,t+.29*b,-4.65,.12,.12,.56,'bell')
            piece('pivot',u,t,-4.98,.22,1,.22,'bell')
            piece('beam',u,t,-5,4,.3,.26)
            for a in (-1,1):
                p = u+1.5*a
                piece('pan',p,t,-8.2,1.45,1.6,.16,'bell')
                piece('crosshead',p,t,-5.18,1.45,1.6,.18)
                for b in (-1,1):
                    for d in (-1,1):
                        piece('tie',p+b*.65,t+.7*d,-8.04,.06,.06,2.86,'bell')
                if a<0:
                    bed('standard',p,t,-8.04,.8,.8,1,cap)
                else:
                    for j,r in enumerate((.92,1.1,1,.6,.32)):
                        piece('sack',p,t,-8.04+j*.28,r,r,.28)

    bed('head',0,109.5,-20,26,3,11,floor)
    for i in range(45):
        bed('step',0,111.2+.4*i,-20,5,.4,10.8-.2*i,'approach_step')
    bed('quay',0,136.5,-20,42,15,2,floor)
    for s in (-1,1):
        u = 9*s
        bed('apron',u,120,-20,11,18,2,floor)
        bed('feed',u,113,-18,6,4,9,floor)
        bed('inlet',u,115.5,-9.25,1.5,1,.25,cap)
        bed('outlet',u,126,-18,1.5,4,.45,cap)
        # Continuous helical invert, not stepped wedges: each line of vertices
        # drops by the same amount on bed, retaining cheeks and corbel.
        for i in range(N):
            angle = pi/2+s*tau*i/48
            for tag,r,R,h,H,role in [('slide',3.25,4.75,-.18,0,'bell_beam'),
                                     ('lip',4.6,4.75,0,.52,'bell'),
                                     ('inner',3.25,3.4,0,.52,'bell'),
                                     ('arm',1.62,3.6,-.55,-.18,cap)]:
                low = c.b-9-8.55*i/N
                m = sector_mesh(0,0,r,R,angle,angle+s*tau/48,low+h,low+H)
                v = m.vertices
                phase = np.arctan2(v[:,2],v[:,0])-angle
                v[:,1] -= s*8.55/N*np.arctan2(np.sin(phase),np.cos(phase))*48/tau
                m.apply_translation((x+u,0,z-120))
                if m.volume<0:
                    m.invert()
                c.mesh(role,m,froment=(tag,s,i))
        for j in range(32):
            for i in range(20):
                a = tau*(i+.5*(j%2))/20
                y = c.b-18+j*.5
                m = sector_mesh(x+u,z-120,1.1,1.65,a,a+tau/20,y,y+.5)
                c.mesh('cloister_pier',m,froment='drum')
        bed('crown',u,120,-2,3.5,3.5,.5,cap)
        c.spire(x+u,c.b-1.5,z-120,4,12)
        for j in range(3):
            p = s*(6+6*j)
            for t in (132,138):
                bay(p,t,-18)
            bed('bollard',p,143,-18,.75,.75,1,cap)
            bed('headstone',p,143,-17,1,1,.32,cap)
    bed('river',0,152,-20,68,16,.7,'bell')


def routes():
    yield from bins()
    for i in range(78):
        yield 0,-72.25-i*.5,-9
    for t in range(75,108,6):
        for i in range(-16,17):
            yield i*.5,-t-1.85,-9
    for i in range(45):
        yield 0,-111.2-i*.4,-9.2-i*.2
    for i in range(30):
        yield 0,-129.25-i*.5,-18
    for i in range(-40,41):
        yield i*.5,-138,-18


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z]-[x,c.b-20,z]
    yield from blocked(local,((u,v,y+20) for u,v,y in (routes() if samples is None else samples)))


def breaks(parts):
    for s in (-1,1):
        for i in range(N):
            v = parts.get((s,i))
            if v is None:
                yield s,i
                continue
            for j in (0,1):
                a = pi/2+s*tau*(i+j)/48
                for r in (3.25,4.75):
                    point = [s*9+r*np.cos(a),-9-8.55*(i+j)/N,-120+r*np.sin(a)]
                    if np.min(np.linalg.norm(v-point,axis=1))>1e-5:
                        yield s,i
