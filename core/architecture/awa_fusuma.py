"""Awa Fusuma — speculative shrine stage for a three-scene puppet play. Y up, metres."""
from math import sin, cos
from .awa_ningyo import puppet
from .garan import place
from .nagahama import roof
from .woolhall import block, cut_stock


def track():
    """Four-metre shikii. Lift both tapered pins, then the rebated audience lip."""
    xs = [-2,-1.49,-1.31,1.31,1.49,2]
    zs = [-.5,-.37,-.23,-.1,.1,.4]
    bed = cut_stock(xs,[0,.16,.3,.56],zs,lambda i,j,k:
                    (j==0 or j==1 and k>=3 or k==4) and not (i%2 and k==1))
    lip = cut_stock(xs,[.16,.56],zs[:4],lambda i,j,k:not (i%2 and k==1))
    parts = [('bed',bed),('lip',lip)]
    for x in (-1.4,1.4):
        parts.append(('drift',block(x-.09,x+.09,0,.68,-.37,-.23)))
    for role,m in parts:
        for p in m.vertices:
            if -.38<p[2]<-.22 and 1.3<abs(p[0])<1.5:
                p[0] += .04*p[1]*(1 if abs(p[0])>1.4 else -1)*(1 if p[0]>0 else -1)
        yield role,m


def pigment(x,y,d):
    """Gold cloud, twilight and moonlight behind three profiles of the mountains."""
    if y<1+.34*cos(x*1.4+d):
        return 'foam' if sin(19*y+x)>0.8 else 'river'
    if y<2+.65*sin(x+d):
        return 'pine'
    peak = 5.45-.64*abs(x-3*d+3)
    if y<peak:
        return 'snow' if y>4.45+.24*cos(4*x) else 'indigo'
    if (x-6+d*6)**2+(y-4.6)**2<1.12:
        return 'sun' if d!=2 else 'snow'
    return ('gold','rose','night')[d]


def scenery():
    for d in range(3):
        z = 2+d*1.2
        for x in range(-22,23,4):
            for flip in (False,True):
                for role,m in track():
                    if flip:
                        m.vertices[:,0:2] *= -1
                    yield role,m.apply_translation([x,10 if flip else 3,z])
        for s in (-1,1):
            a = -12 if s<0 else 0
            for y in (3.3,9.3):
                yield 'rail',block(a,a+12,y,y+.36,z-.09,z+.09)
            for x in (a,a+11.8):
                yield 'stile',block(x,x+.2,3.66,9.3,z-.09,z+.09)
            for i in range(58):
                x = a+.2+i*.2
                for j in range(30):
                    y = 3.66+j*.188
                    yield pigment(x+.1,y-3.566,d),block(x,x+.2,y,y+.188,z-.065,z+.065)


def pavilion(w,l,h,r,n,upper=False):
    for x in range(-w+3,w-2,4):
        for z in (-l+3,l-3):
            if w==31 and z<0 and abs(x)<14:
                continue
            foot = h-7.29+6*(1-abs(z)/(l+2))**1.55+.6*(x/(w+2))**8 if upper else .6
            if not upper:
                yield "ishi",block(x-.62,x+.62,0,.6,z-.62,z+.62)
            yield 'red',block(x-.36,x+.36,foot,h-1.6,z-.36,z+.36)
            for j in range(3):
                a,b = (.55+.47*j,.44) if j!=1 else (.44,1.26)
                y = h-1.6+.4*j
                yield 'gold' if j==1 else 'nuki',block(x-a,x+a,y,y+.4,z-b,z+b)
        yield 'beam',block(x-.22,x+.22,h-.4,h,-l+1,l-1)
        for z in range(-l+2,l-1,2):
            top = h+.6+r*(1-abs(z)/l)**1.55+.6*(x/w)**8-.28
            yield 'strut',block(x-.16,x+.16,h,top,z-.17,z+.17)
    for z in (-l+3,l-3):
        yield 'fascia',block(1-w,w-1,h-.4,h,z-.3,z+.3)
    yield from place(roof(l,w,h+.6,r,n,4*w),0,0,1)


def members():
    yield 'court',block(-49,49,-.35,0,-35,16)
    yield 'transfer',block(-17,17,10.3,11.6,-9.6,-8.4)
    for x in (-26,0):
        yield 'apronbase',block(x,x+26,0,2.8,-6,7)
    for i in range(130):
        yield 'board',block(-26+i*.4,-25.6+i*.4,2.8,3,-6,7)
    for x in (-24,0):
        yield 'lintel',block(x,x+24,10,11.6,1.4,5)
    for x in (-24.6,24.6):
        yield 'red',block(x-.6,x+.6,3,11.6,1.4,5)
    for i in range(-4,5):
        yield from place(puppet(),i*3,-2+cos(i),2)
    for i in range(16):
        yield 'tread',block(-6,6,0,(i+1)*3/16,-14+i*.5,-13.5+i*.5)
    yield from pavilion(31,12,12,11,42)
    for s in (-1,1):
        for i in range(60):
            x = s*(13+i*.2)
            yield 'red' if i%3 else 'plum',block(x-.1,x+.1,3,11.6,.7,.92)
        for j in range(25):
            z = -32+j*.68
            y = (25-j)*.13
            yield 'seat',block(min(7*s,26*s),max(7*s,26*s),0,y,z,z+.68)
            for i in range(19):
                x = s*(7.5+i)
                yield 'tatami',block(x-.48,x+.48,y,y+.08,z,z+.64)
        for j in range(3):
            yield from place(pavilion(11-2*j,10-2*j,10+8*j,6,22,j>0),38*s,-22)
    yield from scenery()
