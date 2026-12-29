"""Imaginary Wakayama switchback palace. Five covered flights, sixty metres of rise."""
import numpy as np
from .kigumi import block, solid, sori, mitesaki, _U, _V, _W
from .woolhall import cut_stock, brace


def splice(center):
    """Three square cogs and two cross keys in a pitched half lap.

    Cut in plumb coordinates before shearing so shoulders stay vertical.
    Each key crosses the seam on a low flat between teeth.
    """
    xs = [-12]+[center+x for x in (-2,-1.65,-1.25,-.9,-.7,-.2,.2,.7,.9,1.25,1.65,2)]+[12]
    ys = [-1,-.64,-.54,-.44,-.32,0]
    def owner(i,j,k):
        if i in (4,8) and j in (1,2):
            return 'key'
        if i==0 or i<12 and j<(4 if i in (2,6,10) else 2):
            return 'heel'
        return 'toe'
    for role in ('heel','toe'):
        m = cut_stock(xs,ys,[-.28,.28],lambda *p: owner(*p)==role)
        m.vertices[:,1] += .5*m.vertices[:,0]
        yield role,m
    for i in (4,8):
        m = cut_stock(xs[i:i+2],ys[1:4],[-.52,-.28,.28,.52],lambda *p: True)
        m.vertices[:,1] += .5*m.vertices[:,0]
        yield 'key',m


def flight():
    for z,c in zip((-3,-1,1,3),(-3,1,-1,3)):
        for role,m in splice(c):
            yield role,m.apply_translation([0,0,z])
    for i in range(60):
        x = -12+.4*i
        yield 'tread',block(x,x+.4,x/2+.2,x/2+.4,-3.6,3.6)
        # Triangular packing below each tread, truncated at a 20 mm nose.
        for z in (-3,-1,1,3):
            u = x+.38*_U
            yield 'packer',solid(np.column_stack((u,u/2+(.2-(u-x)/2)*_V,z-.28+.56*_W)))
        for s in (-1,1):
            z = 3*s
            if i%10:
                yield 'pale',block(x+.14,x+.26,x/2+.4,x/2+1.47,z-.05,z+.05)
            for j in range(16):
                v = (j+_W)/16 if s>0 else (j+1-_W)/16
                u = x+.4*_U
                y = u/2+5.6+2.5*(1-v)**1.5
                yield 'kawara',solid(np.column_stack((u,y+.14*_V,s*4.8*v)))
                if not i%2:
                    yield 'taruki',solid(np.column_stack((u,y-.22+.22*_V,s*4.8*v)))
        yield 'ridge',block(x,x+.4,8.24,8.54,-.18,.18).apply_transform(PITCH)
    for s in (-1,1):
        z = s*3
        for h in (1.47,5.24):
            yield 'scarlet',block(-12,12,h,h+.22,z-.16,z+.16).apply_transform(PITCH)
    for i in range(6):
        x = -11.8+4*i
        h = x/2
        for s in (-1,1):
            z = s*3
            yield 'scarlet',block(x-.16,x+.16,h+.3,h+4.8,z-.16,z+.16)
            yield 'gold',block(x-.2,x+.2,h+4.4,h+4.54,z-.2,z+.2)
            yield 'lamp',block(x-.22,x+.22,h+3.6,h+4.8,s*2.35-.22,s*2.35+.22)
        yield 'nuki',block(x-.17,x+.17,h+4.8,h+5.24,-4.2,4.2)
        yield 'king',block(x-.15,x+.15,h+5.24,h+7.88,-.16,.16)


PITCH = np.eye(4)
PITCH[1,0] = .5


def landing(level):
    h = 4+12*level
    for x in (-5,0,5):
        for z in range(-12,13,4):
            yield 'ishi',block(x-.75,x+.75,0,.6,z-.75,z+.75)
            yield 'pile',block(x-.38,x+.38,.6,h-1,z-.38,z+.38)
            for y in range(2,h-5,6):
                if z<12:
                    m = brace(z,y,0,4,6)
                    m.vertices[:,[0,2]] = m.vertices[:,[2,0]]
                    m.vertices[:,0] += x+.39
                    m.invert()
                    yield 'brace',m
                yield 'tie',block(x-.51,x+.51,y-.18,y+.18,z-.51,z+.51)
        yield 'summer',block(x-.4,x+.4,h-1,h-.25,-13,13)
    for i in range(104):
        yield 'board',block(-6,6,h-.25,h,i/4-13,i/4-12.75)
    for t in range(2+level%2+(level==5)):
        y = h+9*t
        a,b = 5-t,12-2*t
        for s in (-1,1):
            x = s*a
            for z in (np.linspace(-b,b,7) if t else (-12,-4,0,4,12)):
                yield 'scarlet',block(x-.26,x+.26,y,y+5.8,z-.26,z+.26)
                for role,m in mitesaki(-z,y+5.8,x,s):
                    m.vertices[:,[0,2]] = m.vertices[:,[2,0]] * [1,-1]
                    yield role,m
                for j in range(3):
                    yield 'gold',block(x-.29,x+.29,y+5+j*.24,y+5.1+j*.24,z-.29,z+.29)
            yield 'keta',block(x-.3,x+.3,y+7.6,y+8,-b-1,b+1)
            for j in range(32):
                u = -a+j*a/16
                yield 'plaster',block(u,u+a/16,y,y+5.8,s*b-.08,s*b+.08)
                yield 'renji',block(u,u+.07,y+1,y+4.8,s*(b+.11)-.04,s*(b+.11)+.04)
        yield from sori(a+2,b+2,3,1.8,y+7.5,10)
        yield 'floor',block(-a,a,y+8.7,y+9,-b,b)
    y += 9
    yield from sori(a+1,b+1,a+.95,4,y,12)
    yield 'ridge',block(-.28,.28,y+4,y+4.6,a-b-1,b-a+1)


def members():
    span = list(flight())
    for i in range(6):
        s = (-1)**i
        for role,m in landing(i):
            yield role,m.apply_translation([-18*s,0,16*i-8])
        if i==5:
            break
        for role,m in span:
            p = m.copy()
            p.vertices[:,[0,2]] *= s
            yield role,p.apply_translation([0,9.8+12*i,16*i])
        for x in (-10,0,10):
            y = 8.8+12*i+s*x/2
            for z in (-3,3):
                yield 'pier',block(x-.38,x+.38,0,y-.8,16*i+z-.38,16*i+z+.38)
            m = block(-.37,.37,-.8,0,-4,4).apply_transform(PITCH)
            m.vertices[:,0] *= s
            m.vertices[:,2] *= s
            yield 'bearer',m.apply_translation([x,y,16*i])
