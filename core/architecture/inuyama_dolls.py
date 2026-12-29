"""Inuyama — speculative cascade of seven programmable puppet theatres, Y up."""
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .kigumi import block, sori, wedged_bent, mitesaki
from .woolhall import cut_stock


def lobes(phase):
    """Split on the arbor centre plane, not on the eccentric centre line."""
    dy,dz = .34*np.array([np.cos(phase),np.sin(phase)])
    a = np.arccos(-dy)
    for top in (True,False):
        t = np.linspace(-a,a,33) if top else np.linspace(a,2*np.pi-a,33)
        rim = list(zip(dy+np.cos(t),dz+np.sin(t)))
        bore = [ (0,.24),(.24,.24),(.24,.08),(.36,.08),(.36,-.08),
                 (.24,-.08),(.24,-.24),(0,-.24)] if top else [
                 (0,-.24),(-.24,-.24),(-.24,.24),(0,.24)]
        m = extrude_profile(rim+bore,.54)
        m.vertices[:] = m.vertices[:,[2,0,1]]
        yield 'cam' if top else 'heel',m


def lift(rim,angle):
    return np.max(rim[:,1]*np.cos(angle)-rim[:,2]*np.sin(angle))


def doll(h):
    yield 'shoe',block(-.4,.4,h,h+.17,-.75,.75)
    yield 'stem',block(-.13,.13,h+.17,h+3,-.13,.13)
    yield 'robe',block(-.62,.62,h+3,h+4.45,-.4,.4)
    yield 'obi',block(-.64,.64,h+3.5,h+3.78,-.45,-.4)
    yield 'mask',block(-.39,.39,h+4.45,h+5.24,-.36,.36)
    yield 'hat',block(-.65,.65,h+5.24,h+5.42,-.6,.6)
    yield 'gold',block(-.25,.25,h+5.42,h+5.85,-.23,.23)
    for s in (-1,1):
        yield 'eye',block(s*.18-.06,s*.18+.06,h+4.87,h+4.95,-.4,-.36)
        yield 'sleeve',block(s*.94-.32,s*.94+.32,h+3.28,h+4.35,-.25,.25)


def drive(n,offset):
    yield 'shaft',cut_stock([-1.5*n,1.5*n],[-.24,.14,.24],[-.24,-.08,.08,.24],
                            lambda i,j,k:not(j and k==1))
    yield 'key',block(-1.5*n,1.5*n,.14,.36,-.08,.08)
    for i in range(n):
        x = 3*(i-(n-1)/2)
        pair = list(lobes(offset+i*2*np.pi/n))
        h = lift(np.vstack([m.vertices for _,m in pair]),0)
        for role,m in [*pair,*doll(h)]:
            yield role,m.apply_translation([x,0,0])


def theatre(rank):
    for level in range(2+rank):
        r = 12-level*1.5
        y = 10*level
        n = 7-level
        for z in (-5,0,5):
            yield from wedged_bent(r,z,y,y+9.6)
        for s in (-1,1):
            yield 'plate',block(s*r-.25,s*r+.25,y+9.6,y+10,-6,6)
            for j in range(33):
                z = -.1+(.3*j-4.8)
                yield 'renji',block(s*r-.08,s*r+.08,y+.4,y+9,z,z+.07)
            for j in range(-3,4):
                yield from mitesaki(j*(r-1)/3,y+7.45,5*s,s)
            yield 'nuki',block(-r,r,y+7,y+7.45,5*s-.19,5*s+.19)
            yield 'gold',block(-r,r,y+9.25,y+9.5,s*6.7-.14,s*6.7+.14)
            x = s*(1.5*n+.42)
            yield 'pier',block(x-.38,x+.38,y+.4,y+1.88,-.55,.55)
            journal = trimesh.creation.cylinder(.22,1,sections=32)
            journal.vertices[:] = journal.vertices[:,[2,0,1]]
            yield 'journal',journal.apply_translation([s*(1.5*n+.5),y+2.4,0])
            ring = trimesh.creation.annulus(.23,.52,.72,sections=32)
            ring.vertices[:] = ring.vertices[:,[2,0,1]]
            yield 'bearing',ring.apply_translation([x,y+2.4,0])
        if level:
            for z in (-4,4):
                yield "nuki",block(-r-1.5,r+1.5,y-.4,y,z-.2,z+.2)
        for j in range(-16,16):
            yield 'board',block(-r,r,y,y+.4,.375*j,.375*j+.37)
        for s in (-1,1):
            yield 'guide',block(-r,r,y+4.45,y+4.8,s*.28-.15,s*.28+.15)
        for i in range(n):
            x = 3*(i-(n-1)/2)
            for s in (-1,1):
                yield 'guide',block(x+s*.26-.13,x+s*.26+.13,y+4.45,y+4.8,-.13,.13)
        for role,m in drive(n,rank+level):
            yield role,m.apply_translation([0,y+2.4,0])
        crown = level==rank+1
        yield from sori(r+2,7.8,7.7 if crown else 2.5,5 if crown else 1.7,y+9.5,7 if crown else 4)
        if crown:
            yield 'ridge',block(-r+5,r-5,y+14.45,y+14.95,-.25,.25)
            for s in (-1,1):
                for j in range(9):
                    x = s*(r-5.5+j*.18)
                    yield 'gold',block(x-.26,x+.26,y+14.95+.26*j,y+15.21+.26*j,-.28,.28)


def members():
    for i in range(-3,4):
        rank = 3-abs(i)
        for role,m in theatre(rank):
            yield role,m.apply_translation([29*i,0,4*i*i])
