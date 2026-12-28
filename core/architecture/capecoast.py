"""Cape Coast ceremonial canoe arsenal. Imagined wave vaults and keel dogs, metres Y up."""
import numpy as np
from .elmina import canoe
from .garan import place, slope
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def clamp():
    # Dogs bear against a removable launch keel. Drive wedges down from above.
    yield 'bed',cut_stock([-2,-.9,-.38,.38,.9,2],[0,.36],[-.36,-.16,.16,.36],
                          lambda i,j,k: k!=1 or i not in (1,3))
    for s in (-1,1):
        dog = cut_stock([.26,.38,.72],[0,.36,.86],[-.16,.16],lambda i,j,k:i or j)
        x,y,z = dog.vertices.T
        x[x>.7] += .04-np.minimum(y[x>.7],.36)/4.5
        yield 'dog',dog.apply_scale([s,1,s])
        key = block(.72,.9,0,.36,-.16,.16)
        x,y,z = key.vertices.T
        x[x<.8] += .04-y[x<.8]/4.5
        yield 'key',key.apply_scale([s,1,s])


def launch():
    for role,m in canoe():
        yield role,m.apply_translation([0,.35,0])
    yield 'runner',block(-.26,.26,.36,.95,-8,8)
    for z in range(-7,8,2):
        yield from place(clamp(),0,z)
    for i in range(10):
        z = 14-4*i
        h = -.38*max(0,i-5)
        for s in (-1,1):
            yield 'way',block(1.6*s-.2,1.6*s+.2,h-.38,h,z-4,z)
            yield 'walk',block(2.6*s-.54,2.6*s+.54,h-.38,h-.18,z-4,z)
        for j in range(4):
            t = z-j-.5
            yield 'sleeper',block(-3.2,3.2,h-.64,h-.38,t-.16,t+.16)
            for x in (-2,2):
                yield 'pile',block(x-.13,x+.13,-2.6,h-.64,t-.13,t+.13)


def vault(rise):
    def wave(x,z):
        return 7+(rise+.055*z*z)*np.cos(np.pi*x/16)

    for z in range(-10,15,3):
        for s in (-1,1):
            x = s*7.5
            yield 'post',block(x-.25,x+.25,-2.6,6.5,z-.25,z+.25)
            for j in range(6):
                y = 4.35+.34*j
                yield ['red','gold','green'][j%3],block(x-.32,x+.32,y,y+.18,z-.32,z+.32)
            yield 'knee',timber((x,3,z),(s*4,6.5,z),.16)
            for i in range(8):
                a,b = sorted([s*i,s*(i+1)])
                yield slope('arch',a,b,z-.21,z+.21,lambda x,t:wave(x,t)-.52,.52)
                if i in (2,4,6):
                    yield 'hanger',block(s*i-.09,s*i+.09,7,wave(i,z)-.52,z-.09,z+.09)
                    yield 'web',timber((s*i,7,z),(s*(i-2),wave(i-2,z)-.52,z),.085)
        yield 'tie',block(-8,8,6.5,7,z-.22,z+.22)
        yield 'king',block(-.16,.16,7,wave(0,z)-.52,z-.16,z+.16)
    for i in range(-8,9):
        for j in range(-12,16):
            yield slope('purlin',i-.085,i+.085,j,j+1,wave,.16)
    for i in range(-24,24):
        a,b = i/3,(i+1)/3
        for j in range(-12,16):
            yield slope('lath',a,b,j,j+.11,lambda x,z:wave(x,z)+.16,.11)
            for k in (0,.5):
                role = ('gold','green','red')[i%3] if j in (-12,-11,14,15) else ('reed' if (i+j)%4 else 'straw')
                yield slope(role,a,b,j+k,j+k+.5,lambda x,z:wave(x,z)+.27,.13)
        for z in (-12,16):
            yield slope('pendant',a,b,z-.08,z+.08,lambda x,t:wave(x,t)-.6-.22*(i%2),.85+.22*(i%2))
    for x in (-3.5,3.5):
        yield from place(launch(),x,0)


def members():
    for i in (-1,0,1):
        yield from place(vault(12 if not i else 7),16.4*i,0)
