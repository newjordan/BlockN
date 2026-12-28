"""Bima-inspired ceremonial rice towers. Invented crossed baffles, metres Y up."""
import numpy as np
from .banjarmasin import prism
from .garan import place
from .kigumi import block


def capital():
    """Two pairs of forked boards, opposed scarf seams crossed over a square neck."""
    yield 'shoulder',block(-.4,.4,-.45,0,-.4,.4)
    yield 'neck',block(-.2,.2,0,.4,-.2,.2)
    for tier,r in enumerate((1.25,1.05)):
        plan = [(-.16,-r),(r,-r),(r,r),(.16,r),(0,.2),(.2,.2),(.2,-.2),(0,-.2)]
        half = prism(plan,[(0,1,6),(0,6,7),(6,1,2),(6,2,5),(5,2,3),(5,3,4)])
        half.apply_scale([1,1/3,1]).apply_translation([0,.2*tier,0])
        for turn in (tier,tier+2):
            yield from place([(('cross' if tier else 'shield'),half.copy())],0,0,turn)


def canopy():
    """One hip field; equal radial subdivisions align the diagonal seams."""
    def patch(a,b,i,h,t):
        m = block(a,b,h,h+t,i,i+1)
        x,y,z = m.vertices.T
        radius = 8-.24*z
        x *= radius
        y += 11+.22*z+.006*z**2
        z[:] = -radius
        return m
    for i in range(32):
        for j in range(-12,12):
            yield ('straw' if (i+j)%5 else 'husk'),patch(j/12,(j+1)/12,i,0,.16)
        for j in range(-4,5):
            yield 'rib',patch(j/5-.018,j/5+.018,i,-.23,.23)
        yield 'hip',patch(-1,-.95,i,0,.32)
        yield 'hip',patch(.95,1,i,0,.32)
    # Eave at 6.08 m radius (course 8).
    ring = block(-6.08,6.08,12.5,12.914,-6.24,-5.92)
    x,y,z = ring.vertices.T
    top = y>12.6
    y[top] += (z[top]+6.08)*.316/.24
    x *= -z/6.08
    yield 'ring',ring
    for j in range(-6,7):
        yield 'stud',block(j-.09,j+.09,9.25 if j==0 else 6,12.5,-6.09,-5.91)
    for j in range(-24,24):
        x = j*.25
        bottom = 9.25 if -4<=j<4 else 6
        yield 'reed',block(x,x+.246,bottom,12.48,-6.16,-6.09)
        for k in range(6):
            y = 9.53+k*.47
            m = block(x,x+.25,y,y+.18,-6.23,-6.16)
            m.vertices[:,1] += (-1 if j%2 else 1)*.8*(m.vertices[:,0]-x-.125)
            yield ('red' if k%2 else 'gold'),m
    for y in (9.26,12.24):
        yield 'belt',block(-6.24,6.24,y,y+.14,-6.32,-6.16)


def tower():
    for x in (-5,0,5):
        yield 'joist',block(x-.29,x+.29,5.25,5.8,-6.45,6.45)
        yield 'girder',block(-6.45,6.45,4.7,5.25,x-.34,x+.34)
        for z in (-5,0,5):
            yield 'ishi',block(x-.75,x+.75,0,.5,z-.75,z+.75)
            yield 'stilt',block(x-.34,x+.34,.5,3.85,z-.34,z+.34)
            for role,m in capital():
                yield role,m.apply_translation([x,4.3,z])
    for i in range(-25,25):
        yield 'board',block(-6.25,6.25,5.8,6,i*.25,i*.25+.249)
    for side in range(4):
        yield from place(canopy(),0,0,side)
    for x in (-3,3):
        for z in (-3,3):
            for i in range(16):
                a = 1.55+i*.018
                for s in (-1,1):
                    yield 'bin',block(x-a,x+a,6+i*.2,6.2+i*.2,z+s*a-.05,z+s*a+.05)
                    yield 'bin',block(x+s*a-.05,x+s*a+.05,6+i*.2,6.2+i*.2,z-a,z+a)
    yield 'mast',block(-.32,.32,6,25,-.32,.32)
    for i in range(12):
        r = .9-.065*i
        yield ('red' if i%2 else 'gold'),block(-r,r,25+i*.24,25.24+i*.24,-r,r)


def members():
    for x in (-36,0,36):
        for z in (-36,0,36):
            scale = 1 if x or z else 1.65
            for role,m in tower():
                u,y,v = m.vertices.copy().T*scale
                m.vertices[:] = np.column_stack(((u-v)/np.sqrt(2)+x,y,(u+v)/np.sqrt(2)+z))
                yield role,m
