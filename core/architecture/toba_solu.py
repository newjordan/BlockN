"""Solu — speculative Batak Toba regatta, two banks of thatched spectator stands."""
import numpy as np
from .woolhall import cut_stock, block


def carrier(h=12,w=.06):
    """Rattan bands return through separate ports beneath the fork crotch."""
    xs = [-.6,-.3,.3,.6]
    ys = [-h,-.42,-.42+w,0,.7]
    zs = [-.5,-.25-w,-.25,.25,.25+w,.5]
    yield 'fork',cut_stock(xs,ys,zs,lambda i,j,k: not (j==3 and i==1 or j==1 and k in (1,3)))
    yield 'seat',block(-.3,.3,0,.7,-.5,.5)
    for k in (1,3):
        yield 'lash',cut_stock([-.6-w,-.6,.6,.6+w],ys[1:]+[.7+w],zs[k:k+2],
                               lambda i,j,k: i!=1 or j in (0,3))


def crest(z):
    return np.interp(z, [4*i+d for i in range(-3,4) for d in (-.5,.5)],
                     [16+.85*i*i for i in range(-3,4) for _ in range(2)])


def roof():
    lines = sorted(set(range(-12,13))|{4*i+d for i in range(-3,4) for d in (-.5,.5) if abs(4*i+d)<12})
    for a,b in zip(lines,lines[1:]):
        for i in range(-18,18):
            for base,depth,role in [(0,.26,('fibre','palm','ink')[(i*7+int(a*2))%3]),
                                    (-.24,.24,'rib')]:
                if role=='rib' and not (a%4==0 or b%4==0):
                    continue
                m = block(i/2,(i+1)/2,base,base+depth,a,b)
                x,y,z = m.vertices.T
                t = np.maximum(0,(abs(x)-1)/8)
                y += 9+(crest(z)-7.8)*(1-t)**1.35
                yield role,m
    for i in range(-3,3):
        m = block(-.3,.3,0,.7,4*i+.5,4*i+3.5)
        m.vertices[:,1] += crest(m.vertices[:,2])
        yield 'spine',m


def stand():
    for z in range(-36,37,4):
        h = crest((z+12)%24-12)
        for role,m in carrier(h-3):
            yield role,m.apply_translation((0,h,z))
        for x in (-9,0,9):
            yield 'pile',block(x-.44,x+.44,-2,2,z-.44,z+.44)
            if x:
                yield 'post',block(x-.2,x+.2,3,8.76,z-.2,z+.2)
        yield 'tie',block(-10,10,2,2.8,z-.4,z+.4)
        yield 'purlin',block(-1,1,h+.76,h+.96,z-.49,z+.49)
    for j in range(-36,36):
        yield 'board',block(-10,10,2.8,3,j,j+1)
        if j%4 not in (1,2):
            for i in range(9):
                x = 1+i*.8
                yield 'riser',block(x,x+.8,3,3.4+.33*i,j,j+1)
                yield 'red',block(x,x+.8,3.4+.33*i,3.5+.33*i,j,j+1)
        for k in range(8):
            yield ('bone','red','ink','red')[(j+k)%4],block(9.22,9.42,3+k*.65,3.65+k*.65,j,j+1)
    for z in (-24,0,24):
        for role,m in roof():
            yield role,m.apply_translation((0,0,z))
    for s in (-1,1):
        yield "lintel",block(-9,9,8.2,8.5,36.2,36.68).apply_scale([1,1,s])
        for i in range(-18,18):
            for j in range(16):
                m = block(i/2,(i+1)/2,j/16,(j+1)/16,36.51,36.68)
                x,y,z = m.vertices.T
                y[:] = 8.5+y*(.5+15.85*(1-np.maximum(0,(abs(x)-1)/8))**1.35)
                yield ('bone','ink','red','red','ink','bone')[(abs(2*i+1)//2+j)%6],m.apply_scale([1,1,s])


def canoe():
    for j in range(-16,16):
        for i in range(-6,6):
            m = block(i/6,(i+1)/6,-.35,-.26,j,j+1)
            x,y,z = m.vertices.T
            y += x*x+.006*z*z
            x *= 1.2-.0045*z*z
            yield 'red' if i in (-6,5) else 'board',m
        if j%2 and abs(j)<14:
            w = .78*(1.2-.0045*j*j)
            yield 'bench',block(-w,w,.4+.006*j*j,.5+.006*j*j,j-.13,j+.13)


def members():
    yield 'lake',block(-32,32,-2,0,-43,43)
    for s in (-1,1):
        for role,m in stand():
            yield role,m.apply_translation((21,0,0)).apply_scale([s,1,1])
    for i in range(-2,3):
        for role,m in canoe():
            yield role,m.apply_translation((4*i,0,6*i))
