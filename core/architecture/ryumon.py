"""Ryūmon — three cliff zendō above a plunge pool. Metres, Y up."""
import numpy as np
from . import zendo
from .garan import place
from .kigumi import block
from .uto import bored


AXES = range(-24,25,4)


def truss():
    """Local nose datum. Twin horizontal chords capture a raking blade.

    Cut the through mortise AFTER pitching the blade. Top face of the
    transverse key slopes 1:20; bottom and both side faces stay square.
    """
    for role,a,b in [('left',-.76,-.32),('right',.32,.76),('blade',-.32,.32)]:
        m = bored(-.8,22 if role=='blade' else 29,-.6,.6,a,b,0)
        v = m.vertices.copy()
        d,y,x = v.T
        bore = abs(d)<.1
        if role=='blade':
            y[~bore] -= .72*d[~bore]
        y[bore] *= 2
        top = bore & (y>0)
        y[top] += x[top]/20
        d[bore] *= 2
        # Rotate the bored face into YZ, preserving handedness.
        m.vertices[:] = np.column_stack((-x,y,d))
        yield role,m
    key = block(-1,1,-.08,.08,-.08,.08)
    v = key.vertices
    top = v[:,1]>0
    v[top,1] -= v[top,0]/20
    yield 'oakkey',key
    for d in (4,8,12,16,20):
        m = block(-.32,.32,0,.6,d-.3,d+.3)
        v = m.vertices
        base = v[:,1]==0
        v[base,1] -= .72*v[base,2]-.6
        yield 'web',m


def hermitage(height):
    for x in AXES:
        for role,m in truss():
            yield role,m.apply_translation([x,-1.3,-13])
    for i in range(31):
        # Clear the raised leading tip of the pitched blade.
        z = -12.75 if i==1 else i-14.5
        yield 'transom',block(-25,25,-.7,.12,z-.22,z+.22)
    for x in np.linspace(-24.75,24.75,67):
        yield 'sleeper',block(x-.15,x+.15,.12,.86,-15,16)
    for i in range(12):
        z = 13+.25*i
        yield 'landing',block(-25,25,.86,1,z,z+.25)
    for i in range(8):
        z = -15+.25*i
        yield 'landing',block(-25,25,.86,1,z,z+.25)
    for role,m in zendo.members():
        if role not in ("ishi","tread"):
            yield role,m
    # The tails pass into a rock bench; blade ends bear on its vertical face.
    for i in range(-7,7):
        yield 'ishi',block(i*4,i*4+4,-height,-.7,9,19+(3*i)%5)
        yield 'crag',block(i*4,i*4+4,-height,-height*.74,5+i%3,9)


def cataract():
    yield 'pool',block(-47,47,-1,0,-46,31)
    # Spring emerges beneath the crown hall, between the two inner blades.
    for j in range(-14,14):
        x = .2*j
        run = 27+.45*(j*5%9)
        for k in range(32):
            t,u = k/32,(k+1)/32
            m = block(x,x+.2,25*(1-u*u),25*(1-t*t),30,31)
            v = m.vertices
            f = np.sqrt(1-v[:,1]/25)
            v[:,2] -= run*f
            v[:,0] *= 1+2*f*f
            yield ('spray' if j%4==0 else 'stream'),m
        for k in range(5):
            z = 30-run-k*.7
            yield 'foam',block(x*3,x*3+.6,0,.22+.14*((j+3*k)%6),z-.7,z+.7)


def members():
    yield from cataract()
    for x,z,turn,h in [(0,22,0,46),(-38,-16,1,23),(38,-16,3,23)]:
        for role,m in place(hermitage(h),x,z,turn):
            yield role,m.apply_translation([0,h,0])
