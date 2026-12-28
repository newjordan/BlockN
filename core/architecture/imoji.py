"""Mountain bell casters' gantry. Static poses along paired timber rails."""
import numpy as np
from .kigumi import block, solid, sori, wedged_bent, tokyo, _U, _V, _W
from .hakama_shoro import bonsho, rod
from .uto import bored


def truck():
    # Four quarter-turns of the inner socket, eight felloes to each flat.
    yield 'spindle',block(-.16,.16,24.44,24.76,-3.1,3.1)
    for z in (-2.6,2.6):
        for j in range(32):
            a = (j+_U)*np.pi/16
            r = .16/np.maximum(abs(np.cos(a)),abs(np.sin(a)))
            r += (.6-r)*_V
            yield 'felloe',solid(np.column_stack((r*np.sin(a),24.6+r*np.cos(a),z-.18+.36*_W)))
        # End cotter passes through the split spindle extension.
        s = np.sign(z)
        for x in (-.16,.06):
            yield 'prong',block(x,x+.1,24.44,24.76,*sorted([3.1*s,3.26*s]))
        yield 'tip',block(-.16,.16,24.44,24.76,*sorted([3.26*s,3.4*s]))
        key = block(-.06,.06,24.18,25,*sorted([3.1*s,3.26*s]))
        key.vertices[:,0] *= 1+.45*np.maximum(0,key.vertices[:,1]-24.76)
        yield 'cotter',key
        yield 'collar',bored(-.08,.08,-.08,.08,*sorted([2.78*s,3.1*s]),0).apply_scale([4,4,1]).apply_translation([0,24.6,0])


def crab():
    for x in (-1.8,1.8):
        for role,m in truck():
            yield role,m.apply_translation([x,0,0])
    for z in (-1.6,1.6):
        yield 'sled',block(-2.3,2.3,24.76,25.2,z-.24,z+.24)
    yield 'drum',rod([0,25.8,-2],[0,25.8,2],.6)
    for s in (-1,1):
        yield 'fall',rod([s*.6,25.8,s*.62],[0,16,s*.62],.075)
    yield 'pin',block(-.16,.16,15.84,16.16,-.95,.95)
    yield 'eye',bored(-.14,.14,-.25,.14,-.25,.25,0).apply_scale([4,4,1]).apply_translation([0,16,0])
    yield from bonsho()


def bridge():
    for z in (-2.6,2.6):
        for x in (-13.4,13.4):
            yield "pier",block(x-.4,x+.4,0,19.4,z-.4,z+.4)
            yield "tie",block(*sorted([x,x*1.25]),13,13.6,z-.24,z+.24)
        for y in (19.4,23.4):
            yield 'chord',block(-13.8,13.8,y,y+.6,z-.35,z+.35)
        for j in range(9):
            x = 3.4*j-13.6
            yield 'strut',block(x-.2,x+.2,20,23.4,z-.3,z+.3)
            if j<8:
                web = block(x+.2,x+.7,20,23.4,z-.2,z+.2)
                web.vertices[:,0] += 2.5*(_V if j%2 else 1-_V)
                yield 'web',web


def tower():
    for i,w in enumerate((8,7,6)):
        h = i*10
        for z in np.linspace(-w,w,7):
            yield from wedged_bent(w,z,h,h+8)
            for s in (-1,1):
                for role,m in tokyo(0,h+8,0,s):
                    m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[1,-1]
                    yield role,m.apply_translation([s*w,0,z])
        for s in (-1,1):
            x = s*w
            yield 'keta',block(x-.28,x+.28,h+8.64,h+9,-w-.5,w+.5)
            for j in range(30):
                a = -w+j*w/15
                yield 'renji',block(a,a+.12,h+3,h+7,s*w+.21,s*w+.35)
                yield 'board',block(a,a+w/15,h,h+3,s*w+.21,s*w+.35)
        for j in range(40):
            yield 'deck',block(-w,w,h+9,h+10,-w+j*w/20,-w+(j+1)*w/20)
        yield from sori(w+2,w+2,3 if i<2 else w+1.6,1.8 if i<2 else 5,h+8.2,rows=12)
    yield "mast",block(-.4,.4,30,33.2,-.4,.4)
    yield 'ridge',block(-.48,.48,33.2,33.8,-.48,.48)


def members(travel=0):
    if abs(travel)>10:
        raise ValueError('outside casting aisle')
    for s in (-1,1):
        for role,m in tower():
            yield role,m.apply_translation([24*s,0,0])
    for j in range(7):
        w = 34+j*1.4
        d = 12+j*1.4
        yield 'ishi',block(-w,w,-2*j-2,-2*j,-d,d)
    for j in range(48):
        a = (j+_W)*np.pi/24
        r = 3.5+.6*_U
        yield 'mould',solid(np.column_stack((r*np.cos(a),4*_V,r*np.sin(a))))
    yield from bridge()
    for role,m in crab():
        yield role,m.apply_translation([travel,0,0])
