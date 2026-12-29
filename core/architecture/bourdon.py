"""Bourdon: gravity teeming hall on the low side of Vesper's approach."""
from math import pi, tau
import numpy as np
from .abbey_tower import site as tower
from .historic import sector_mesh, hull
from .ribvault import web_courses
from .stone_routes import blocked


def site(c):
    x,z = tower(c)
    return x,z-86


def casting_hall(c):
    from .cathedral import pointed_arc
    x,z = site(c)
    base = c.b-2.52
    gold = 'pier_capital'

    def bed(tag,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,base+y+h/2,z+v),(w,h,d),bourdon=tag)

    def ring(tag,u,v,y,r,R,h,t,role,omit=()):
        for i in range(24):
            if i not in omit:
                m = sector_mesh(x+u,z+v,r,R,i*tau/24,(i+1)*tau/24,base+y,base+y+h,r-t,R-t)
                c.mesh(role,m,bourdon=tag,sector=i)

    for k in range(18):
        bed('rise',0,18.85-.3*k,0,4,.3,.18*(k+1),'approach_step')
    bed('landing',0,12.8,0,4,1.6,3.24)
    bed('nave',0,0,0,8,24,3.24)
    bed('test',0,-16,0,8,8,3.24)
    for s in (-1,1):
        u = 8*s
        bed('kiln',u,0,0,8,8,3.24)
        # Opposed tap holes in the second furnace course.
        for k in range(10):
            ring('furnace',u,0,3.24+.42*k,1.1,1.65,.42,0,'cloister_spur',
                 (5,6,17,18) if k in (2,3) else ())
        for a in (-1,1):
            v = 8*a
            bed('pit',u,v,0,6,6,.36)
            for b in (-1,1):
                bed('rim',u+3.5*b,v,0,1,6,3.24)
                bed('rim',u,v+3.5*b,0,8,1,3.24)
            for k in range(16):
                bed('step',5.65*s,a*(5.15+.3*k),.36,1.3,.3,.18*(16-k),'approach_step')
            r = 1.65
            for j,t in enumerate((0,.32,.24,.12,.08,.06,.08,.37)):
                ring(('cope',s,a,j),u,v,.36+.4*j,r-.24,r,.4,t,'cloister_spur')
                r -= t
            bed('mouth',u,v,3.56,.86,.86,.48,gold)
            # Ten socketed lengths: invert falls 0.50 m between tap and sprue.
            for k in range(10):
                start = 1.1+.69*k
                for side in (-1,0,1):
                    w = .1 if side else .25
                    m = hull([(x+u+.35*side+b*w,base+4.42-.05*(k+i)+dy,z+a*(start+.69*i))
                              for b in (-1,1) for i in (0,1) for dy in (0,.4 if side else .12)])
                    c.mesh('cloister_pier' if side else 'bell',m,bourdon=('launder',s,a,side),length=k)
                    if not side:
                        c.placements[-1].material = (237,121,35,255)
                if k in (3,6,8):
                    low = 3.24 if k==3 else .36
                    bed('trestle',u,a*(start+.2),low,.96,.32,4.42-.05*k-low)

    arc = pointed_arc(4,4.8,12)
    spring = base+10
    profile = [(1+p/4,spring+h) for p,h in arc[:13]]
    for u in (-8,0,8):
        for v in (-8,0,8):
            for course,m in web_courses(profile,4,z+v-4,z+v+4,.24):
                c.mesh('cloister_web',m.apply_translation((x+u,0,0)),construction='ashlar stack',
                       unit='web',course=course,bourdon='shell')
            for s in (-1,1):
                c.rib('cloister_rib',[(x+u+p,spring+h,z+v+s*p) for p,h in arc],.2,
                      bourdon=('rib',u,v,s))
            bed('boss',u,v,14.42,.82,.82,.52,'vault_boss')
        for s in (-1,1):
            for turn in (False,True):
                p,q = (12*s,u) if turn else (u,12*s)
                c.arch('nave_arcade',x+p,base+3.24,z+q,8,11.56,.7,.4,pi/2 if turn else 0,cusped=True)
                if turn or u:
                    bed('sill',p,q,3.24,.6 if turn else 8,8 if turn else .6,1.2)
    for u in (-12,-4,4,12):
        for v in (-12,-4,4,12):
            bed('pier',u,v,0,1,1,10)
            bed('impost',u,v,9.52,1.36,1.36,.48,gold)
            if abs(u)==12 or abs(v)==12:
                c.spire(x+u,spring,z+v,1.14,5,'pinnacle')

    # Free sound chamber above the weigh floor, yoke seated on lateral arches.
    for s in (-1,1):
        for v in (-12,-20):
            bed('standard',4*s,v,10 if v==-12 else 0,1,1,15 if v==-12 else 25)
            c.spire(x+4*s,base+25,z+v,1.55,6,'pinnacle')
        for y,h in ((3.24,11.76),(15,10)):
            c.arch('nave_arcade',x+4*s,base+y,z-16,8,h,.68,.38,pi/2)
            if y==15 or s<0:
                c.arch('nave_arcade',x,base+y,z-16+4*s,8,h,.68,.38)
            bed('string',4*s,-16,y+h,.88,8,.42,gold)
            bed('string',0,-16+4*s,y+h,8,.88,.42,gold)
    bed('crown',0,-16,25.42,8.8,8.8,.48)
    c.spire(x,base+25.9,z-16,8.8,17)
    for y in (15.61,15.99):
        for offset in (-.2,.2):
            c.add('bell_beam',(x,base+y,z-16+offset),(8.6,.38,.4))
    r = 2.1
    for j,t in enumerate((0,.38,.27,.13,.1,.08,.08,.2,.61)):
        ring('trial',0,-16,11.82+.4*j,r-.2,r,.4,t,'bell')
        r -= t
    c.add('bell_beam',(x,base+13.1,z-16),(.35,4.7,.35))
    bed('clapper',0,-16,10.72,.74,.74,.74,gold)


def routes():
    for k in range(18):
        yield 0,18.85-.3*k,.18*(k+1)
    for v in np.linspace(-19,13.5,131):
        yield 0,v,3.24
    for s in (-1,1):
        for a in (-1,1):
            for u in np.linspace(0,5.65,25):
                yield u*s,3*a,3.24
            for v in np.arange(3.1,5,.2):
                yield 5.65*s,v*a,3.24
            for k in range(16):
                yield 5.65*s,(5.15+.3*k)*a,.36+.18*(16-k)
            for u in np.linspace(5.65,10.5,21):
                yield u*s,10.4*a,.36


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z+19]-[x,c.b-2.52,z]
    yield from blocked(local,routes() if samples is None else samples)
