"""Uto-inspired three-roof, five-floor turret with a two-level long yagura."""
import numpy as np
import trimesh
from . import tenshukaku as dai
from .kigumi import block, sori, wedged_bent
from .renritsu import placed


def bored(left, right, bottom, top, front, back, offset):
    """Four ruled sectors around a transverse square drawbore, local XY face."""
    outer = [(left,bottom),(right,bottom),(right,top),(left,top)]
    inner = [(offset+x,y) for x,y in [(-.04,-.04),(.04,-.04),(.04,.04),(-.04,.04)]]
    vertices = [(x,y,z) for z in (front,back) for loop in (outer,inner) for x,y in loop]
    faces = []
    for i in range(4):
        j = (i+1)%4
        for a,b,c,d in [(i,j,j+8,i+8),(j+4,i+4,i+12,j+12),
                        (i,i+4,j+4,j),(i+8,j+8,j+12,i+12)]:
            faces.extend([(a,b,c),(c,d,a)])
    return trimesh.Trimesh(vertices,faces,process=False)


def corner():
    # Laminated jamb. The tongue hole is 5 mm closer to the shoulder.
    for z in (-.24,.10):
        yield 'cheekpost',bored(-.24,.24,-2.88,.30,z,z+.14,0)
    for lo,hi in [(-2.88,-.18),(.18,.30)]:
        yield 'core',block(-.24,.24,lo,hi,-.1,.1)
    yield 'tongue',bored(-.32,.24,-.18,.18,-.1,.1,.005)
    # Installed hardwood key flexes from one bore centre to the other.
    sections = []
    for z,x in [(-.32,0),(-.24,0),(-.1,.0025),(-.08,.005),(.08,.005),(.1,.0025),(.24,0),(.32,0)]:
        sections.extend([(x+u,v,z) for u,v in [(-.037,-.04),(.037,-.04),(.037,.04),(-.037,.04)]])
    faces = [(2,1,0),(0,3,2),(28,29,30),(30,31,28)]
    for i in range(28):
        j = i-3 if i%4==3 else i+1
        faces.extend([(i,j,j+4),(j+4,i+4,i)])
    yield 'peg',trimesh.Trimesh(sections,faces,process=False)


def turret():
    for k in range(5):
        a,b = [(7,6),(7,6),(5.5,4.5),(5.5,4.5),(4,3)][k]
        y = 8+4*k
        if k:
            yield from dai.stair(y-4,(-1)**k)
            yield from dai.deck(a+.24,b+.24,y,b+.24+(1.5 if k%2==0 else 0))
            for x in (-2.5,2.5):
                yield 'plug',block(x-.4,x+.4,y-.12,y,-.4,.4)
            if k==4:
                yield 'landing',block(-1.5,-.1,y-.12,y,-2.4,2.4)
        else:
            for i in range(50):
                yield 'board',block(-7.24,7.24,7.88,8,-6.25+i*.25,-6+i*.25)
        for z in (-b,b):
            for sign in (-1,1):
                for role,m in corner():
                    m.apply_scale([-sign,1,1])
                    yield role,m.apply_translation([sign*a,y+2.88,z])
            yield 'tie',block(-a+.24,a-.24,y+2.64,y+3.12,z-.18,z+.18)
            yield 'keta',block(-a-.24,a+.24,y+3.18,y+3.52,z-.24,z+.24)
        for x in (-a,a):
            yield 'plate',block(x-.24,x+.24,y+3.18,y+3.52,-b+.24,b-.24)
        for role,m in dai.walls(a,b,y,1,(1,) if k<2 else ()):
            yield ('lacquer' if role=='plaster' and k<4 else role),m
        if k<4:
            for sign in (-1,1):
                yield 'belt',block(-a-.24,a+.24,y+3.52,y+3.88,sign*(b+.3)-.06,sign*(b+.3)+.06)
                yield 'belt',block(sign*(a+.3)-.06,sign*(a+.3)+.06,y+3.52,y+3.88,-b-.36,b+.36)
        if k in (1,3):
            yield from sori(a+1.8,b+1.8,3.1,1.35,y+3.63,8)
            yield from dai.hafu(-b-1.8,y+3.82,k==3)
    yield from sori(6,5,4.88,3.7,27.52,12)
    yield 'ridge',block(-1.4,1.4,31.22,31.68,-.22,.22)


def drop():
    """Open-bottom box. Twin cantilevers land on the outer girder."""
    for x in (-1.36,1.36):
        yield 'outrigger',block(x-.14,x+.14,11.52,11.88,-5.8,-4.1)
        yield 'cheek',block(x-.12,x+.12,11.88,14.42,-5.8,-4)
    yield 'apron',block(-1.24,1.24,11.88,14.42,-5.8,-5.63)
    for i in range(16):
        m = block(-1.6+.2*i,-1.4+.2*i,14.42,14.58,-6,-4)
        m.vertices[:,1] += .38*(m.vertices[:,2]+5.8)
        yield 'hood',m


def wing():
    for k in range(2):
        y = 8+4*k
        for i in range(13):
            x = 7.44+3*i
            yield from placed(wedged_bent(4,0,y,y+3.18),x,0,True)
            yield 'keta',block(x-.2,x+.2,y+3.18,y+3.52,-4.2,4.2)
        for z in np.linspace(-4,4,11):
            yield 'girder',block(7.24,43.44,y-.48,y-.12,z-.1,z+.1)
        for i in range(144):
            x = 7.24+i*.25
            yield 'board',block(x,x+.25,y-.12,y,-4.2,4.2)
        for i in range(12):
            x = 8.94+3*i
            for s in (-1,1):
                z = s*4
                if k and s<0 and i in (1,5,10):
                    yield from placed(drop(),x,0)
                    yield 'lintel',block(x-1.3,x+1.3,y+2.42,y+3.18,z-.1,z+.1)
                    continue
                for j in range(13):
                    u = x-1.3+.2*j
                    yield 'lacquer',block(u,u+.2,y,y+1,z-.08,z+.08)
                yield 'plaster',block(x-1.3,x+1.3,y+2,y+3.18,z-.08,z+.08)
                for u in np.linspace(x-1.26,x+1.26,13):
                    yield 'renji',block(u-.04,u+.04,y+1,y+2,z-.08,z+.08)
        for lo,hi in [(-3.8,-1),(1,3.8),(-1,1)]:
            yield 'plaster',block(43.36,43.52,y+(2.5 if not k and lo==-1 else 0),y+3.18,lo,hi)
    for i in range(40):
        x = 43.44+.28*i
        yield 'step',block(x,x+.28,0,8-.2*i,-1,1)
    for x in np.arange(7.44,44,3):
        yield 'strut',block(x-.14,x+.14,15.52,17.78,-.14,.14)
    for z in (-4,4):
        yield 'plate',block(7,44,15.52,16,z-.14,z+.14)
    for s in (-1,1):
        for i in range(160):
            x = 7+i*.24
            for j in range(12):
                m = block(x,x+.24,15.52,15.68,.46*j,.46*(j+1))
                m.vertices[:,1] += .44*(5.52-m.vertices[:,2])
                m.apply_scale([1,1,s])
                yield 'kawara',m
                if i%3==0:
                    yield 'taruki',m.copy().apply_translation([0,-.16,0])
    yield 'ridge',block(7,45.6,17.94,18.28,-.21,.21)


def members():
    for i in range(14):
        for j in range(26):
            x = -7.24+14.48*j/8 if j<8 else 7.24+36.2*(j-8)/18
            m = block(x,x+(14.48/8 if j<8 else 36.2/18),i*7.52/14,(i+1)*7.52/14,-1,1)
            flare = 3.6*(1-m.vertices[:,1]/7.52)**2
            m.vertices[:,2] *= (6.25 if j<8 else 4.2)+flare
            edge = m.vertices[:,0]<7.24
            m.vertices[edge,0] -= flare[edge]*(7.24-m.vertices[edge,0])/14.48
            yield 'ishi',m
    yield 'sleeper',block(-7.24,7.24,7.52,7.88,-6.25,6.25)
    yield from turret()
    yield from wing()
