"""Requiem: the frater door and cemetery gate meet opposite floors of one hall."""
from math import pi
import numpy as np
from core.architectural_geometry import extrude_profile
from .abbey import entrance
from .stone_routes import blocked


def site(c):
    x,z = entrance(c)
    return x,z-35.2


def requiem(c):
    from .cathedral import pointed_arc
    x,z = site(c)
    gold = 'pier_capital'

    def bed(tag,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),charnel=tag)

    def arch(u,v,y,w,h,turn=False):
        c.arch('nave_arcade',x+u,c.b+y,z+v,w,h,.54,.32,pi/2 if turn else 0,cusped=True)

    # Six landings on each flank. The inner courts expose the retaining masonry.
    for s in (-1,1):
        y = 0 if s==1 else -6
        bed('crossing',0,14*s,-8,24,4,8+y)
        for u in range(-10,11,4):
            bed('respond',u,s*15.68,y,.64,.64,5)
            if u<10:
                arch(u+2,s*15.68,y,4,5)
        bed('coping',0,s*15.68,y+5,20.7,.72,.4,gold)
        for j in range(6):
            v = 12-4*j
            bed('landing',10*s,v-2,-8,4,4,7-j)
            for k in range(4):
                bed('tread',10*s,v-.2-.4*k,-1-j,4,.4,.8-.2*k,'approach_step')
            for u in (8.32,11.68):
                arch(u*s,v-2,-1-j,4,6,True)
                bed('sill',s*u,v-2,-1-j,.5,4,1.9)
                bed('coping',s*u,v-2,5-j,.72,4,.38,gold)
                bed('respond',s*u,v,-j,.74,.74,5.38)
                c.spire(x+s*u,c.b+5.38-j,z+v,1,3,'pinnacle')
                if j==5:
                    bed('respond',s*u,-12,-6,.74,.74,6.38)
            bed('canopy',10*s,v-2,5-j,3.36,4,.32,'chapter_slate')
            if j:
                bed('riser',10*s,v,5.32-j,3.36,.32,1)

    bed('raft',0,0,-8,12,24,2)
    bed('choir',0,0,-.52,12,24,.52,'floor')
    for y in (-6,0):
        for s in (-1,1):
            bed('back',5.7*s,0,y,.6,24,5.48)
            for j in range(6):
                v = 10-4*j
                arch(3*s,v,y,4,5.48,True)
                bed('pier',3*s,v+2,y,.76,.76,5.48)
                bed('capital',3*s,v+2,y+3,.98,.98,.34,gold)
                if j==5:
                    bed('pier',3*s,-12,y,.76,.76,5.48)
                # Four rows of recessed loculi behind each arcade opening.
                for row in range(4):
                    h = y+row*1.12
                    bed('shelf',4.83*s,v,h,1.14,4,.2,gold)
                    for k in range(4):
                        bed('septum',4.83*s,v-1.9+k,h+.2,1.14,.2,.92)
                        bed('casket',4.93*s,v-1.4+k,h+.2,.94,.62,.58,'cloister_spur')
                        bed('lid',4.93*s,v-1.4+k,h+.78,.98,.7,.14,'chapter_slate')
                bed('lintel',4.83*s,v,y+4.48,1.14,4,.26)
                if y<0:
                    c.rib('vault_rib',[(x+3*t,c.b-2.8+2.23*(1-t*t),z+v+2*s*t)
                                       for t in np.linspace(-1,1,21)],.18,charnel=('rib',s,j))
            arch(0,11.7*s,y,5.9,5.48)
            for a in (-1,1):
                bed('end',a*4.5,11.7*s,y,3,.6,5.48)
            if y==0:
                bed('aisle',4.5*s,0,5.48,3,24,.36,'chapter_slate')
                bed('beam',3*s,0,5.48,.8,24,.52)

    # Two independent runs of saddle-keyed stone roofing stop at the light well.
    inner,outer = [pointed_arc(r,h,16) for r,h in [(2.7,3.6),(3.3,4.2)]]
    for ring in range(48):
        if 20<=ring<28:
            continue
        for i in range(32):
            if i==16:
                continue
            end = 18 if i==15 else i+2
            m = extrude_profile(np.vstack((inner[i:end],outer[i:end][::-1])),.5)
            m.apply_translation((x,c.b+6,z-11.75+.5*ring))
            c.mesh('cloister_rib',m,charnel='vault',ring=ring,unit='key' if i==15 else 'wedge',
                   construction='ashlar stack',course=i)
    for s in (-1,1):
        for a in (-1,1):
            bed('standard',3*s,2*a,6,.84,.84,15)
            c.spire(x+3*s,c.b+21,z+2*a,1.25,5,'pinnacle')
        for h in (6,11,16):
            arch(0,2*s,h,6,5)
            arch(3*s,0,h,4,5,True)
            bed('string',0,2*s,h+5,6,.8,.36,gold)
            bed('string',3*s,0,h+5,.8,4,.36,gold)
    bed('cap',0,0,21.36,6,4.6,.46)
    c.spire(x,c.b+21.82,z,4.6,12)


def routes():
    for s in (-1,1):
        y = 0 if s==1 else -6
        for u in np.linspace(-10,10,101):
            yield u,14*s,y
        for v in np.linspace(-11,16,136):
            yield 0,v*s,y
        for k in range(140):
            d = .1+.2*k-2
            j = int(d//4)
            level = -min(6,j+.2*min(5,1+int(d%4/.4))) if d>0 else 0
            yield 10*s,12-d,level


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z+17]-[x,c.b-8,z]
    yield from blocked(local,((u,v,y+8) for u,v,y in (routes() if samples is None else samples)))
