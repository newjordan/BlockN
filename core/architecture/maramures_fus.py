"""Fus — imagined Maramureș hill monastery, spindle porches and scissor lanterns."""
from math import pi, tan
import numpy as np
from .woolhall import block, cut_stock, brace
from .garan import place


def scissors(taper=.08):
    """Half lap in diagonal coordinates u=x-y, v=x+y. Wedge narrows into tower."""
    if not .02 <= taper <= .14:
        raise ValueError('key draft')
    for i in range(3):
        def axis(long):
            if i==2:
                return [-.18,.18]
            a = [-.55,-.18,.18,.55]
            return [-9,*a,9] if long else a
        def keep(j,k,l):
            if i==2:
                return True
            a,b = (j,k) if i==0 else (k,j)
            return a in (0,4) or (l==i and not (a==2 and b==1))
        m = cut_stock(axis(i==0),axis(i==1),[-.74,-.4,0,.4,.74] if i==2 else [-.4,0,.4],keep)
        u,v,z = m.vertices.T.copy()
        edge = abs(u)==.18
        u[edge] *= 1-taper*z[edge]/.18
        if i==0:
            v[abs(v)==9] += u[abs(v)==9]
        if i==1:
            u[abs(u)==9] += v[abs(u)==9]
        m.vertices = np.column_stack(((u+v)/2,(v-u)/2,z))
        yield ('rise','fall','wedge')[i],m


def spindle(x,z,h):
    """Continuous square shaft twisted through a half turn between stop collars."""
    for a,b in ((.5,1.4),(h-.9,h)):
        yield 'shoe',block(x-.39,x+.39,a,b,z-.39,z+.39)
    m = cut_stock([-.3,.3],np.linspace(1.4,h-.9,33),[-.3,.3],lambda *_:True)
    u,y,v = m.vertices.T.copy()
    a = pi*(y-1.4)/(h-2.3)
    m.vertices = np.column_stack((x+u*np.cos(a)-v*np.sin(a),y,z+v*np.cos(a)+u*np.sin(a)))
    yield 'twist',m


def spire(levels):
    for s in (-1,1):
        for t in (-1,1):
            x,z = 5.5*s,5.5*t
            yield 'mast',block(x-.45,x+.45,.5,15,z-.45,z+.45)
    for j in range(levels+1):
        h = 15+10*j
        for turn in range(4):
            def face():
                yield 'plate',block(-6,5,h,h+.5,-6,-5)
                yield 'plate',block(-5,6,h+.5,h+1,-6,-5)
                if j==levels:
                    return
                yield 'oak',block(-6,-5.05,h+1,h+10,-6,-5.05)
                for role,m in scissors():
                    yield role,m.apply_translation([0,h+5.5,-5.5])
                for k in range(-14,15):
                    yield 'rail',block(.35*k-.06,.35*k+.06,h+1,h+2.4,-6.24,-6.1)
                for y in (h+1,h+2.4):
                    yield 'gold',block(-5.8,5.8,y-.13,y+.13,-6.3,-5.97)
            yield from place(face(),0,0,turn)
    for i in range(24):
        yield 'deck',block(-6+i*.5,-5.501+i*.5,h+1,h+1.2,-6,6)
    # Radial outriggers tie the flared skirt back to the square head deck.
    for k in range(8):
        r = block(-.16,.16,h+.65,h+1,3.8,8.38)
        yield "outrigger",r.apply_transform(rotation(k))
    height = 13+4*levels
    for i in range(height*2):
        def radius(k):
            t = k/(2*height)
            return .18+5.9*(1-t)+2.2*(1-t)**12
        a,b = radius(i+1),radius(i)
        n = max(1,round(1.55*b))
        for j in range(n):
            m = block(2*j/n-1,2*(j+.99)/n-1,0,.15,a,b)
            x,y,z = m.vertices.T
            x *= tan(pi/8)*z
            y += h+1+i*.5+.5*(b-z)/(b-a)
            role = 'copper' if i%12==0 else ('ash','smoke','silver')[(i+j*2)%3]
            for k in range(8):
                yield role,m.copy().apply_transform(rotation(k))
        for k in range(8):
            rib = block(-.07,.07,-.35,0,a,b)
            rib.vertices[:,1] += h+1+i*.5+.5*(b-rib.vertices[:,2])/(b-a)
            yield 'rib',rib.apply_transform(rotation(k))
    top = h+1+height
    yield 'gold',block(-.16,.16,top-.6,top+3,-.16,.16)
    yield 'gold',block(-1,1,top+1.8,top+2,-.15,.15)


def rotation(k):
    c,s = np.cos(k*pi/4),np.sin(k*pi/4)
    return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]])


def members():
    for i in range(10):
        yield 'grass',block(-50+i,50-i,-10+i,-9+i,-32+i,32-i)
    for i in range(144):
        x = -36+i*.5
        yield 'deck',block(x,x+.496,0,.5,-14,14)
    for x in (-24,0,24):
        yield from place(spire(3 if not x else 1),x,0)
    for turn in (0,2):
        def aisle():
            for x in range(-36,37,4):
                yield from spindle(x,-13,6)
                yield from spindle(x,-8,9)
                for s in (-1,1):
                    if abs(x+s)<36:
                        yield 'knee',brace(x+s*.35,4,-13,1.5*s,2)
                yield 'tie',block(x-.18,x+.18,9,9.5,-8.4,0)
            yield 'gold',block(-36.4,36.4,6,6.5,-13.4,-12.6)
            yield 'gold',block(-36.4,36.4,9,9.5,-8.5,-7.5)
            for x in range(-35,36):
                yield 'screen',block(x-.07,x+.07,8.5,9,-8.1,-7.9)
                for a,b,y,slope in ((-15,-8,5.7,.4),(-8,-6 if min(abs(x-c) for c in (-24,0,24))<=6 else 0,9.5,.91)):
                    r = block(x-.09,x+.09,-.22,0,a,b)
                    r.vertices[:,1] += y+slope*(r.vertices[:,2]-a)
                    yield 'rafter',r
            for i in range(30):
                z = -15+i*.5
                for j in range(144):
                    x = j*.5-36
                    if z>=-6 and min(abs(x+.25-a) for a in (-24,0,24))<6:
                        continue
                    m = block(x,x+.495,0,.15,z,z+.5)
                    m.vertices[:,1] += 5.7+(m.vertices[:,2]+15)*.4
                    if i>=14:
                        m.vertices[:,1] += 1+.51*(m.vertices[:,2]+8)
                    yield ('ash','silver','smoke')[(j+i*2)%3],m
            for j in range(18):
                for z in (-12,-8,-4):
                    yield 'board',block(-36,-35.6,.5+.45*j,.95+.45*j,z,z+4)
            for j in range(32):
                x = j*2-31
                for z in (-4,-2):
                    yield 'shoe',block(x-.12,x+.12,.5,1,z-.15,z+.15)
                yield 'seat',block(x-.32,x+.32,1,1.15,-4.5,-1.5)
            for i in range(144):
                for j in range(4):
                    yield ('linen' if (j+i)%4==0 else 'madder'),block(i*.5-36,i*.5-35.5,.5,.54,-.35*(j+1),-.35*j)
        yield from place(aisle(),0,0,turn)
