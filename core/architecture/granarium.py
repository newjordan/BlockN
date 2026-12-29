"""Granarium — stepped grain batteries below the frater's distribution arcade."""
from math import pi, tau
import numpy as np
from .historic import sector_mesh
from .hortus import arcade, site
from .stone_routes import blocked


def granarium(c):
    x,z = site(c)
    floor,cap = 'cloister_floor','pier_capital'
    oak,iron,flax = (135,70,38),(68,60,56),(225,177,96)

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-t),(w,h,d),granarium=tag)

    def piece(tag,u,t,y,w,d,h,color):
        c.add('bell_beam',(x+u,c.b+y+h/2,z-t),(w,h,d),granarium=tag)
        c.placements[-1].material = (*color,255)

    def hoist(u,t,y,lift):
        # One bearing pair on each bank. The ropes fall tangent to the wheel;
        # the stone's rise and the cage's rise always sum to three metres.
        for a in (-1,1):
            for b in (-1,1):
                foot = y if b>0 else y+3
                bed('leg',u+a*1.35,t+b*2.4,foot,.62,.74,y+7.1-foot)
                bed('spring',u+a*1.35,t+b*2.4,y+7.1,.81,.91,.4,cap)
            piece('beam',u+a*1.35,t,y+7.5,.53,6,.5,oak)
        piece('axle',u,t,y+8,3.7,.31,.31,iron)
        for i in range(24):
            m = sector_mesh(0,0,1.26,1.5,tau*i/24,tau*(i+1)/24,-.24,.24)
            m.vertices = m.vertices[:,[1,2,0]]+[x+u,c.b+y+8.155,z-t]
            c.mesh('bell_beam',m,granarium=('wheel',u,t))
            c.placements[-1].material = (*oak,255)
        piece('spoke',u,t,y+6.835,.28,.2,2.64,oak)
        piece('spoke',u,t,y+8.055,.28,2.64,.2,oak)
        for a in (-1,1):
            v = t+a*1.5
            foot = y+lift if a>0 else y+6-lift
            piece('line',u,v,foot+2,.09,.09,y+8.155-foot-2,flax)
            if a<0:
                bed('weight',u,v,foot,1.14,1.14,2,cap)
                continue
            for h in (0,1.84):
                piece('tray',u,v,foot+h,1.92,1.68,.16,oak)
            for b in (-1,1):
                for d in (-1,1):
                    piece('tie',u+b*.89,v+d*.77,foot+.16,.1,.1,1.68,iron)
                    for h,r,height in ((.16,.57,.16),(.32,.68,.81),(1.13,.48,.2),(1.33,.26,.14)):
                        piece('sack',u+b*.39,v+d*.36,foot+h,r,r,height,flax)

    def bin_tower(u,t,y):
        # Half-joint stagger, projecting drip course and eight corbelled roof rings.
        for j in range(17):
            r,R,s,S = 2,2.42,2,2.42
            if j==8:
                R=S=2.65
            if j>8:
                R = 2.65-.3*(j-9)
                r,s,S = R-.4,max(.04,R-.7),R-.3
            for i in range(20):
                a = tau*(i+.5*(j%2))/20
                low = c.b+y+.48*j
                m = sector_mesh(x+u,z-t,r,R,a,a+tau/20,low,low+.48,s,S)
                c.mesh(cap if j==8 else 'cloister_pier',m,granarium=('bin',u,t,j))
                if j>8:
                    c.placements[-1].material = (72,95,113,255)
        bed('finial',u,t,y+8.16,.56,.56,.54,'vault_boss')
        for layer in range(5):
            low = c.b+y+.56*layer
            for i in range(24):
                m = sector_mesh(x+u,z-t,.01,1.99,tau*i/24,tau*(i+1)/24,low,low+.56)
                c.mesh('bell_beam',m,granarium='wheat')
                c.placements[-1].material = (*flax,255)
        # Draw-off shutters face the transverse loading walk.
        piece('gate',u,t-2.42,y,.96,.24,1.4,oak)
        for h in (.15,1.1):
            piece('strap',u,t-2.57,y+h,1.12,.1,.14,iron)

    bay = arcade(c,x,z,bed,'granarium')
    for t in range(3,24,6):
        bed('bridge',0,t,-.6,6,6,.6,floor)
        bay(0,t,0)
        for a in (-1,1):
            c.arch('nave_arcade',x+a*2.65,c.b-12,z-t,6,11.4,.7,.55,pi/2)
            bed('sill',a*2.65,t,0,.7,6,1,cap)
            bed('pier',a*2.65,t-2.55,-12,1,.9,11.4)
    bed('abutment',0,23.55,-12,6,.9,11.4)
    for k in range(3):
        t,y = 24+16*k,-3-3*k
        for i in range(15):
            bed('step',0,t+.2+.4*i,-12,4,.4,14.8+y-.2*i,'approach_step')
        bed('walk',0,t+11,-12,54,10,12+y,floor)
        for a in (-1,1):
            for b in (0,1):
                bed('bank',a*14.5,t+1.5+3*b,-12,25,3,15+y-3*b)
            hoist(a*7,t+3,y,1.5+a*(k-1)*1.5)
            for j in range(4):
                bin_tower(a*(6+6*j),t+12,y)
            bed('parapet',a*26.75,t+11,y,.5,10,1,cap)


def routes():
    for i in range(60):
        yield 0,-.2-.4*i,0
    for k in range(3):
        t,y = 24+16*k,-3-3*k
        for i in range(15):
            yield 0,-t-.2-.4*i,y+2.8-.2*i
        for i in range(25):
            yield 0,-t-6.2-.4*i,y
        for u in range(-52,53):
            yield u/2,-t-8,y
        for a in (-1,1):
            for i in range(8):
                yield a*7,-t-7.8+.25*i,y


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z]-[x,c.b-12,z]
    yield from blocked(local,((u,v,y+12) for u,v,y in (routes() if samples is None else samples)))
