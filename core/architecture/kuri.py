"""Zen kuri study. Thirteen great scissorless bents flank a continuous smoke slot."""
import numpy as np
from .kigumi import block, solid, sori, wedged_bent, _U, _V, _W
from .renritsu import placed
from .uto import bored


def crane():
    """A removable crosspin carries two pierced straps astride the nuki."""
    for s in (-1,1):
        strap = bored(-.09,.09,-.42,.09,.1,.22,0)
        yield 'strap',strap.apply_scale([2,2,s]).apply_translation([0,7.69,0])
    yield 'pin',block(-.08,.08,7.61,7.77,-.36,.36)
    yield 'shaft',block(-.14,.14,2.4,6.85,-.22,.22)
    for y in (2.54,6.75,6.92):
        yield 'binding',block(-.19,.19,y,y+.08,-.24,.24)
    for s in (-1,1):
        yield 'bail',block(-.04,.04,1.66,2.4,s*.72-.04,s*.72+.04)
    yield 'bar',block(-.04,.04,2.32,2.4,-.68,.68)
    # Flared open kettle and rolled lip, shared radial cuts.
    import trimesh
    base = trimesh.creation.cylinder(radius=.36,height=.08,sections=32)
    yield 'iron',base.apply_transform([[1,0,0,0],[0,0,1,1.14],[0,-1,0,0],[0,0,0,1]])
    for j in range(32):
        a = (j+_W)*np.pi/16
        for y,h,r,d in [(1.1,.54,.43,.26),(1.64,.1,.69,.07)]:
            radius = r+d*_V-.07*(1-_U)
            yield 'iron',solid(np.column_stack((radius*np.cos(a),y+h*_V,radius*np.sin(a))))


def range_bay():
    for j in range(5):
        y = .22*j
        w = 1.55-.12*j
        for s in (-1,1):
            yield 'clay',block(-w,w,y,y+.22,s*.68-.34,s*.68+.34)
        if j==4:
            yield 'clay',block(-w,w,y,y+.22,-.34,.34)
    for j in range(7):
        yield 'ember',block(-1,1,0,.08,-.31+.09*j,-.24+.09*j)
    yield from crane()


def bent(z):
    yield from wedged_bent(12,z,.36,8)
    for s in (-1,1):
        yield 'ishi',block(s*12-.54,s*12+.54,0,.36,z-.54,z+.54)
        # Bevel the crown of each strut against the principal soffit.
        for x in (2.25,6,9):
            post = block(x-.22,x+.22,7.61,18,z-.18,z+.18)
            v = post.vertices
            v[v[:,1]>10,1] = 20-v[v[:,1]>10,0]
            yield 'strut',post.apply_scale([s,1,1])
        for x,b in [(2.47,5.78),(6.22,8.78),(9.22,11.8)]:
            u = x+(b-x)*_U
            yield 'brace',solid(np.column_stack((u,7.61+(b-u)*.85+.39*_V,z-.15+.3*_W))).apply_scale([s,1,1])
        u = 2+10.2*_U
        yield 'principal',solid(np.column_stack((u,20-u+.55*_V,z-.22+.44*_W))).apply_scale([s,1,1])
        yield 'ventpost',block(s*1.83-.17,s*1.83+.17,17.6,20.6,z-.17,z+.17)
    yield 'collar',block(-2,2,17.2,17.6,z-.22,z+.22)


def roof():
    for s in (-1,1):
        for j in range(11):
            x = 2.12+.98*j
            yield 'purlin',block(s*x-.12,s*x+.12,20.67-x,21-x,-20,20)
        for j in range(100):
            z = -20+.4*j
            u = 2+12*_U
            yield 'taruki',solid(np.column_stack((u,21.12-u+.2*_V,z+.13+.14*_W))).apply_scale([s,1,1])
            for k in range(30):
                u = 2+.4*(k+_U)
                for role,d,t,h in [('kawara',0,.4,0),('roll',.15,.1,.14)]:
                    yield role,solid(np.column_stack((u,21.32-u+h+.14*_V,z+d+t*_W))).apply_scale([s,1,1])
        for j in range(7):
            y = 18.65+j*.26
            yield 'louver',block(s*2.04-.04,s*2.04+.04,y,y+.12,-18.2,18.2)
        yield 'keta',block(s*1.83-.22,s*1.83+.22,20.6,21,-19,19)
    yield from placed(sori(20,4,3.96,2.5,21,12),0,0,True)
    yield 'ridge',block(-.19,.19,23.5,23.96,-16.2,16.2)


def envelope():
    for s in (-1,1):
        for j in range(12):
            z = -18+3*j
            for y,h in [(0,2),(4,7.3)]:
                yield 'plaster',block(s*12-.08,s*12+.08,y,h,z+.2,z+2.8)
            for i in range(16):
                a = z+.25+i*.16
                yield 'renji',block(s*12-.1,s*12+.1,2,4,a,a+.065)
        for i in range(96):
            x = -12+i*.25
            z = s*18.32
            y = 5 if -3<=x<3 else 0
            yield 'board',block(x,x+.247,y,7.9,z-.09,z+.09)
            yield 'gable',block(x,x+.25,7.9,20.55-max(2,abs(x+.125)),z-.09,z+.09)
        for y in (5,7.7,10,12.3,14.6,16.9):
            w = min(12,20.55-y)
            yield 'belt',block(-w,w,y,y+.24,s*18.51-.1,s*18.51+.1)
        for x in (-3,3):
            yield 'jamb',block(x-.21,x+.21,0,17.5,s*18.79-.18,s*18.79+.18)
        # Low flanking preparation galleries with slatted worktops.
        for x in (7,9):
            for z in range(-16,17,2):
                yield 'leg',block(s*x-.1,s*x+.1,0,.92,z-.1,z+.1)
        for j in range(12):
            x = s*(6.9+.2*j)
            yield 'board',block(x-.098,x+.098,.92,1.02,-16.5,16.5)


def members():
    yield 'ishi',block(-15,15,-.54,0,-21,21)
    for z in range(-18,19,3):
        yield from bent(z)
        if z and abs(z)<=12:
            yield from placed(range_bay(),0,z)
    yield from envelope()
    yield from roof()
