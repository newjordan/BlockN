"""Cantor — a high bell road from three sunken moulds to the lower sound stage."""
from math import pi, tau
import numpy as np
import trimesh
from .historic import sector_mesh
from .peregrinus import site
from .stone_routes import blocked
from .ribvault import web_courses

DECK = 15.18


def cantorbell(c):
    from .cathedral import pointed_arc
    x,z = site(c)
    base = c.b-2.52
    floor, trim = 'cloister_floor', 'pier_capital'

    def stone(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,base+y+h/2,z-t),(w,h,d),cantorbell=tag)

    # Processional stair arrives broadside at the unloading platform.
    for i in range(69):
        for u in (-2.3,0,2.3):
            stone('rise' if not u else 'cheek',u,.4*i+.2,0,.6 if u else 4,.4,
                  .22*(i+1)+bool(u),trim if u else 'approach_step')
    stone('landing',10,29.8,0,26,4.4,DECK,floor)
    for u in (-2.6,22.6):
        stone('guard',u,29.8,DECK,.6,4.4,1)
    stone('guard',7.5,27.9,DECK,10,.6,1)
    stone('guard',4.5,31.7,DECK,15,.6,1)

    # Two orders of pointed arches; rails turn on a circular transfer table.
    for j in range(12):
        t = -62.4+j*7.5
        stone('viaduct',20,t+3.75,DECK-.6,5,7.5,.6,floor)
        for s in (-1,1):
            u = 20+2.1*s
            stone('pier',u,t,0,1,1.3,DECK-.6)
            for y in (0,7.29):
                c.arch('nave_arcade',x+u,base+y,z-t-3.75,7.5,7.29,.85,.46,pi/2)
            stone('string',u,t+3.75,7.1,1.1,7.5,.38,trim)
            stone('guard',u,t+3.75,DECK,.5,7.5,1)
    stone('table',20,-65.4,0,6,6,DECK,floor)
    for u in (7.5,14):
        stone('return',u,-65.4,DECK-.6,6.5,3,.6,floor)
        for s in (-1,1):
            t = -65.4+s*1.25
            stone('pier',u+3.25,t,0,1,.9,DECK-.6)
            c.arch('nave_arcade',x+u,base+7,z-t,6.5,7.58,.8,.45)
            stone('guard',u,t,DECK,6.5,.4,.9)
    stone('abutment',5,-65.4,0,1.5,3,DECK-.6)
    c.add('bell_beam',(x+20,base+DECK+.1,z+65.4),(1,.2,1),'CYLINDER',radius=.5,cantorbell='pivot')
    for i in range(32):
        m = sector_mesh(x+20,z+65.4,.5,2,tau*i/32,tau*(i+1)/32,base+DECK,base+DECK+.2)
        c.mesh('bell',m,cantorbell='pivot')
    for s in (-1,1):
        stone('track',20+s*.82,-17.05,DECK,.14,93.1,.36,trim)
        stone('track',11.225,-65.4+s*.82,DECK,13.95,.14,.36,trim)
        stone('track',20+s*.82,-65.4,DECK+.2,.14,3.6,.16,trim)

    # Paired wheelsets and a raised hollow bronze casting on a travelling cradle.
    for s in (-1,1):
        t = -18+s*1.24
        stone('axle',20,t,DECK+.82,2.65,.22,.22,'bell_beam')
        for a in (-1,1):
            wheel = trimesh.creation.cylinder(.46,.24,sections=32)
            wheel.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
            wheel.apply_translation((x+20+a*.82,base+DECK+.82,z-t))
            c.mesh('bell',wheel,cantorbell='wheel')
    stone('truck',20,-18,DECK+1.28,2.6,3.8,.28,'bell_beam')
    for u,t,y in [(20,-18,DECK+1.56), *((20,40+12*k,9.18-3*k) for k in range(3))]:
        r = 1.22
        for n,(h,taper) in enumerate(((.18,0),(.38,.35),(.34,.13),(.5,.1),(.48,.08),(.14,0),(.25,.37))):
            for i in range(32):
                def ring(tag,a,b,color):
                    m = sector_mesh(x+u,z-t,a,b,tau*i/32,tau*(i+1)/32,base+y,base+y+h,a-taper,b-taper)
                    c.mesh('bell',m,cantorbell=(tag,t,n,i))
                    c.placements[-1].material = (*color,255)
                ring('bronze',r-.15,r,(214,145 if n in (0,5) else 110,46))
                if t>0 and (t==40 or t==52 and i<16):
                    ring('cope',r,r+.27,(142,71,45))
            y += h
            r -= taper
        stone('crown',u,t,y,.44,.44,.28,trim)

    for k in range(3):
        t,h = 40+12*k,12.18-3*k
        stone('bed',20,t,0,6,6,h-3,floor)
        for s in (-1,1):
            stone('lip',20,t+s*4.5,0,6,3,h,floor)
        stone('bank',27.5,t,0,9,12,h,floor)
        for i in range(15):
            stone('lower',14,t-7.8+i*.4,0,4,.4,h+2.8-.2*i,'approach_step')
        stone('aisle',14,t+1,0,4,6,h,floor)
        stone('west',10,t-2,0,4,12,h)
        stone('edge',16.5,t-2,0,1,12,h)
        for s in (-1,1):
            for v in (t-3,t+3):
                stone('gantry',20+2.6*s,v,h,.5,.5,17-h)
            stone('girder',20+2.6*s,t,17,.55,12,.5,'bell_beam')
            stone('sling',20+s*.15,t,h-.6,.08,.08,18.1-h,'bell_beam')
        stone('hoist',20,t,17.5,6,.5,.5,trim)
    stone('end',12.5,70,0,9,4,6.18)
    stone('end',24.5,71,0,15,2,6.18)
    stone('start',24.5,33,0,15,2,12.18)

    arc = pointed_arc(4,5,12)
    profile = [(1+p/4,base+21+y) for p,y in arc[:13]]
    for t in range(32,73,8):
        for u in (8,16,24,32):
            stone('shaft',u,t,0,.94,.94,20.5)
            stone('cap',u,t,20.5,1.4,1.4,.5,trim)
            if u in (8,32):
                a = 1 if u==32 else -1
                for j in range(5):
                    w = 3-.45*j
                    stone('spur',u+a*w/2,t,j*5,w,1.5,5,'cloister_spur')
                c.spire(x+u+a*.6,base+25,z-t,1.8,7,'pinnacle')
                if t<72:
                    c.arch('nave_arcade',x+u,base+12,z-t-4,8,14,.8,.5,pi/2,cusped=True)
    for t in range(36,72,8):
        for u in (12,20,28):
            for course,m in web_courses(profile,4,z-t-4,z-t+4,.26):
                c.mesh('cloister_web',m.apply_translation((x+u,0,0)),construction='ashlar stack',
                       unit='web',course=course,cantorbell='web')
            for s in (-1,1):
                c.rib('cloister_rib',[(x+u+p,base+21+y,z-t+s*p) for p,y in arc],.21,
                      cantorbell=('rib',u,t,s))
            stone('boss',u,t,25.5,.84,.84,.72,'vault_boss')
            stone('roof',u,t,26.26,8,8,.44,floor)
            c.spire(x+u,base+26.7,z-t,8,16 if u==20 else 8)


def routes():
    for i in range(69):
        yield 0,-.4*i-.2,.22*(i+1)
    for u in np.arange(0,21.61,.5):
        yield u,-30,DECK
    for t in np.arange(-65.4,30,.4):
        yield 21.6,-t,DECK+(.2 if t<-64.3 else 0)
    for u in np.arange(4.4,21.6,.4):
        yield u,65.4,DECK+(.36 if abs(abs(u-20)-.82)<.07 else .2 if u>=18 else 0)
    for t in (30.5,31,31.5):
        yield 14,-t,DECK
    for k in range(3):
        for i in range(15):
            yield 14,-32.2-12*k-i*.4,14.98-3*k-.2*i
            yield 14,-38.2-12*k-i*.4,12.18-3*k


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,0].max(1)>=x-1]-[x,c.b-2.52,z]
    yield from blocked(local,routes() if samples is None else samples)
