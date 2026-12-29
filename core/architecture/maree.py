"""Notre-Dame de la Marée: tide pond, wheel pits and flour stairs."""
from math import pi, tau
import numpy as np
from .cathedral import pointed_arc
from .historic import sector_mesh
from .hortus import arcade, site
from .stone_routes import blocked


def maree(c):
    x,z = site(c)
    floor,cap = 'cloister_floor','pier_capital'
    oak,iron,flax,sea = (140,71,35),(58,63,69),(235,192,116),(36,128,145)

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-t),(w,h,d),maree=tag)

    def part(tag,u,t,y,w,d,h,color):
        c.add('bell_beam',(x+u,c.b+y+h/2,z-t),(w,h,d),maree=tag)
        c.placements[-1].material = (*color,255)

    def water(tag,u,t,w,d):
        for i in range(w):
            for j in range(d//4):
                part(tag,u-w/2+i+.5,t-d/2+4*j+2,-10.38,1,4,.18,sea)

    def wheel(u):
        # Axial coordinate along X; a pair of segmented shrouds tie the floats.
        def radial(tag,offset,width,r,R,a,b,color):
            m = sector_mesh(0,0,r,R,a,b,offset-width/2,offset+width/2)
            m.vertices = m.vertices[:,[1,2,0]]+[x+u,c.b-6,z-42]
            c.mesh('bell_beam',m,maree=tag)
            c.placements[-1].material = (*color,255)

        part('axle',u,42,-6.34,6,.68,.68,iron)
        for i in range(32):
            a,b = tau*i/32,tau*(i+1)/32
            radial('float',0,4,3.96,4.94,a-.016,a+.016,flax)
            for side in (-1,1):
                v = 2.12*side
                radial(('rim',u,v),v,.24,3.94,4.42,a,b,oak)
                radial(('hub',u,v),v,.36,.32,.86,a,b,iron)
                if i%2==0:
                    radial('spoke',v,.22,.86,3.94,a-.055,a+.055,oak)

    bay = arcade(c,x,z,bed,'maree')
    water("pond",0,14,48,20)
    for t in range(3,24,6):
        bed('bridge',0,t,-.6,6,6,.6,floor)
        bay(0,t,0)
        for s in (-1,1):
            c.arch('nave_arcade',x+s*2.65,c.b-12,z-t,6,11.4,.7,.55,pi/2)
            bed('sill',s*2.65,t,0,.7,6,1,cap)
            bed('pier',s*2.65,t-2.55,-12,1,.9,11.4)
    for i in range(-3,4):
        u = i*6
        bay(u,27,0)
        bed('crossing',u,27,-.6,6,6,.6,floor)
        if abs(i)!=2:
            bed('dam',u,27,-12,6,6,11.4)
            continue
        for t in (24.5,27,29.5):
            c.arch('nave_arcade',x+u,c.b-12,z-t,6,11.4,1,.54)
        for sign in (-1,1):
            c.rib("cloister_rib",[(x+u+p,c.b-5.1+q,z-27+sign*p*.82)
                                  for p,q in pointed_arc(3,4.35,10)],.17,maree=("race_rib",u,sign))
        for j in range(12):
            part('sluice',u-2.75+.5*j,26,-9.2,.49,.25,4.8,oak)
        for y in (-9,-7,-5):
            part('strap',u,26.2,y,6,.15,.23,iron)
    for i in range(45):
        bed('step',0,30.2+.4*i,-12,6,.4,11.8-.2*i,'approach_step')
    bed('landing',0,51,-12,6,6,3,floor)
    for s in (-1,1):
        wheel(s*12)
        water("race",s*12,44,6,40)
        for u in (6*s,18*s):
            bed('bank',u,42,-12,6,24,12,floor)
            bed('rail',u-2.67*np.sign(u-12*s),42,0,.66,24,.95,cap)
            for t in range(33,54,6):
                bay(u,t,0)
                # Stacked bedstone and runner under a flared grain hopper.
                for j,(r,R) in enumerate(((1.24,1.24),(1.24,1.24),(.31,1.12))):
                    for k in range(16):
                        a = (k+.5*(j%2))*tau/16
                        y = c.b+.52*j
                        m = sector_mesh(x+u,z-t,.14,r,a,a+tau/16,y,y+.52,.14 if j<2 else .98,R)
                        c.mesh(cap,m,maree=('mill',u,t,j))
                        if j==2:
                            c.placements[-1].material = (*oak,255)
        for t in (35,49):
            for y in (-12,-9,-6,-3):
                c.arch('nave_arcade',x+s*12,c.b+y,z-t,6,3,.6,.32)
        # The outfall stays open below the low quay deck.
        for t in (55,57,59):
            for u in (9,15):
                bed('pile',s*u,t,-12,.8,.8,2.4)
            part('joist',12*s,t,-9.6,6,.38,.36,oak)
        for j in range(20):
            part('deck',12*s,54.15+.3*j,-9.24,6,.3,.24,oak)
        bed('wharf',18*s,57,-12,6,6,3,floor)
        for j in range(6):
            for k in range(3):
                u,t = s*(15.75+.88*j),54.65+k*.91
                for y,r,h in [(0,.68,.15),(.15,.7,.83),(.98,.51,.18),(1.16,.24,.16)]:
                    part('sack',u,t,y-9,r,r,h,flax)
    bed('quay',0,57,-12,18,6,3,floor)
    water("tide",0,70,52,12)


def routes():
    for i in range(75):
        yield 0,-.2-.4*i,0
    for i in range(45):
        yield 0,-30.2-.4*i,-.2*(i+1)
    for i in range(25):
        yield 0,-48.2-.4*i,-9
    for i in range(-40,41):
        yield i/2,-27,0
        yield i/2,-58,-9
    for u in (-19.8,-4.2,4.2,19.8):
        for i in range(53):
            yield u,-27-.5*i,0


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z]-[x,c.b-12,z]
    yield from blocked(local,((u,v,y+12) for u,v,y in (routes() if samples is None else samples)))
