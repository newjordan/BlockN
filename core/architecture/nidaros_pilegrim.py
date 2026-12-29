"""Nidaros pilgrimage court — conjectural five-lantern pine stave ensemble, Y up."""
import numpy as np
from .kigumi import block
from .woolhall import cut_stock, brace


def turn(i):
    c,s = (1,0,-1,0)[i],(0,1,0,-1)[i]
    return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]])


def scissors(draw=0):
    """Opposite half-laps cover the entire crossing diamond; pins pull to opposite faces."""
    for i in (0,2):
        xs = [-6.6,-6.1,-5.9,-5.4]
        ys = [-.4,-.1,.1,.4]
        leg = cut_stock(xs+[-.4,.4,3],ys,[-.24,0,.24],
                        lambda a,b,c: not (a==1 and b==1 or a==4 and c==1))
        fork = cut_stock(xs,[-2,*ys,.65],[-.5,-.24,.24,.5],
                         lambda a,b,c: not (b and c==1 or a==1 and b==2))
        pin = block(-6.1,-5.9,-.1,.1,draw-.72,draw+.72)
        for name,m in [('fork',fork),('leg',leg),('pin',pin)]:
            x,y,z = m.vertices.T
            y[:] += np.where(y==-2,10,16+x)
            yield name,m.apply_transform(turn(i))


def arm(length):
    for j in range(32):
        yield 'board',block(j*.5-8,j*.5-7.51,.32,.6,8,length)
    for z in range(10,length,4):
        for role,m in scissors():
            yield role,m.apply_translation([0,0,z])
        for s in (-1,1):
            x = s*6
            yield 'ishi',block(x-.8,x+.8,0,.32,z-.8,z+.8)
            yield 'mast',block(x-.46,x+.46,.6,7.7,z-.46,z+.46)
            yield 'knee',brace(x,5,z,-s*2,2.6)
            yield 'gold',block(x-.46,x+.46,7.7,8,z-.51,z+.51)
            principal = block(0,8,22.4,22.8,-.19,.19)
            principal.vertices[:,1] -= principal.vertices[:,0]
            yield 'principal',principal.apply_transform(turn(0 if s==1 else 2)).apply_translation([0,0,z])
            yield 'stave',block(7.6*s-.18,7.6*s+.18,.6,14.8,z-.18,z+.18)
        yield 'tie',block(-5.54,5.54,7.6,8,z-.22,z+.22)
    for s in (-1,1):
        for j in range((length-8)*4):
            z = 8+j*.25
            yield 'screen',block(7.85*s-.09,7.85*s+.09,.6,11 if j%8 else 14.55,z,z+.24)
        for j in range(4):
            x = s*(1+2*j)
            p = block(x-.17,x+.17,22.8,23.2,8,length)
            p.vertices[:,1] -= abs(p.vertices[:,0])
            yield 'purlin',p
        for j in range((length-8)*2):
            z = 8+j*.5
            for k in range(16):
                m = block(k*.5,k*.5+.5,23.2,23.36,z,z+.5)
                x,y,_ = m.vertices.T
                y[:] -= x
                x[:] *= s
                if s<0:
                    m.invert()
                yield 'shingle' if (k+j)%3 else 'slate',m
    yield 'ridge',block(-.2,.2,23.36,23.9,8,length)
    for n in range(-19,20):
        x = n*.4
        yield 'gable',block(x-.19,x+.19,6 if abs(n)<6 else .6,23.2-abs(x),length,length+.24)
    for s in (-1,1):
        yield 'portal',block(s*2.2-.22,s*2.2+.22,.6,6,length,length+.55)
        yield 'gold',brace(s*3,11,length+.4,-3*s,6)


def nave(levels):
    yield 'board',block(-8,8,.32,.6,-8,8)
    for i in range(4):
        for role,m in arm(24 if i%2 else 36):
            yield role,m.apply_transform(turn(i))
        yield 'mast',block(6.5,7.5,.6,24,6.5,7.5).apply_transform(turn(i))
    for tier in range(levels):
        h,r = 24+6*tier,8-tier
        for i in range(4):
            rot = turn(i)
            yield 'ring',block(-r,r,h,h+.6,r-1,r).apply_transform(rot)
            for j in range(-r+1,r):
                yield 'light',block(j-.43,j+.43,h+.6,h+3,r-.62,r-.5).apply_transform(rot)
                yield 'stave',block(j-.12,j+.12,h+.6,h+3,r-.5,r-.23).apply_transform(rot)
            for k in range(12):
                a = r+1.25-k*.25
                m = block(-a,a,h+3+k*.25,h+3.25+k*.25,a-.5,a)
                x,y,z = m.vertices.T
                x[:] *= z/a
                yield 'slate' if k%2 else 'shingle',m.apply_transform(rot)
            yield 'ring',block(-r+1,r-1,h+5.7,h+6,r-2,r-1).apply_transform(rot)
    h += 6
    for k in range(28):
        a = (r-1)*(1-k/28)
        m = block(-a,a,h+.55*k,h+.55*(k+1),-a,a)
        m.vertices[m.vertices[:,1]>h+.55*k] *= [(28-k-.92)/(28-k),1,(28-k-.92)/(28-k)]
        yield 'spire',m
    yield 'gold',block(-.16,.16,h+15.4,h+18,-.16,.16)
    yield 'gold',block(-1,1,h+17,h+17.28,-.14,.14)


def members():
    for i,(x,z) in enumerate([(0,0),(-56,-44),(56,-44),(-56,44),(56,44)]):
        for role,m in nave(5 if not i else 2):
            yield role,m.apply_translation([x,0,z])
