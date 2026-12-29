"""Kanda Matsuri — speculative seven-bridge mikoshi treasury, metres Y up."""
from .kigumi import block, sori, tokyo
from .woolhall import cut_stock, brace


def yoke(draw=0):
    """Two through pendants on one crosshead. Broad ends draw outwards."""
    if draw < 0:
        raise ValueError('tusks seated')
    yield 'crosshead',cut_stock([-6,-2.32,-1.68,1.68,2.32,6],[5.5,6.3],
                                [-.45,-.24,.24,.45],lambda i,j,k: k!=1 or i%2==0)
    for s in (-1,1):
        m = cut_stock([-.32,-.21,-.13,.13,.21,.32],[1,1.25,1.75,6.3,6.6,6.94],
                      [-.24,.24],lambda i,j,k: not (j==1 and 1<=i<=3 or j==3 and i==2))
        key = block(-.13,.13,6.3,6.6,-.8,.8)
        for role,p in [('pendant',m),('tusk',key)]:
            x,y,z = p.vertices.T
            y[y==6.6] += s*.16*z[y==6.6]
            yield role,p.apply_translation([2*s,0,s*draw if role=='tusk' else 0])


def shrine(levels):
    for s in (-1,1):
        yield 'pole',block(s*2-.21,s*2+.21,1.25,1.75,-6,6)
        for role,m in yoke():
            yield role,m.apply_translation([0,0,s*4])
        for t in (-1,1):
            x,z = s*5.5,t*4
            yield 'mast',block(x-.35,x+.35,0,5.5,z-.35,z+.35)
            yield 'knee',brace(x,3,z,-s*1.8,2.5)
            yield 'verm',block(x-.31,x+.31,6.3,7.36,z-.31,z+.31)
            yield from tokyo(x,7.36,z,t)
            for n in range(6):
                a = 3.4+n*.32
                yield 'lantern',block(s*a-.13,s*a+.13,4.4,5.4,z-.14,z+.14)
                yield 'gold',block(s*a-.15,s*a+.15,5.4,5.5,z-.16,z+.16)
    yield 'gold',block(-2.7,2.7,1.75,2.05,-2.7,2.7)
    for s in (-1,1):
        for j in range(-10,11):
            a = j*.22
            yield 'verm',block(a-.055,a+.055,2.05,4.32,s*2.3-.06,s*2.3+.06)
            yield 'verm',block(s*2.3-.06,s*2.3+.06,2.05,4.32,a-.055,a+.055)
        yield 'paper',block(-2.24,2.24,2.05,4.32,2.18*s-.06,2.18*s+.06)
        yield 'paper',block(2.18*s-.06,2.18*s+.06,2.05,4.32,-2.12,2.12)
    for role,m in sori(3.3,3.3,3,1.8,4.5,3):
        yield ('gold' if role=='kawara' else role),m
    yield 'gold',block(-.3,.3,6.3,7,-.3,.3)
    for i in range(levels):
        h,r = 8+5*i,9-i
        for s in (-1,1):
            yield 'nuki',block(-r+.5,r-.5,h-.3,h,s*4-.2,s*4+.2)
        top = i==levels-1
        yield from sori(r,r,r-.42 if top else 3,4 if top else 2,h,4)
        if top:
            for j in range(11):
                w = .62-.045*j
                yield 'gold',block(-w,w,h+4+.36*j,h+4.36+.36*j,-w,w)
        else:
            b = r-3
            yield 'ridge',block(-b,b,h+1.95,h+2.24,-b,b)
            for s in (-1,1):
                for j in range(-10,11):
                    a = j*(b-.45)/10
                    yield 'verm',block(a-.1,a+.1,h+2.24,h+5,s*(b-.28)-.1,s*(b-.28)+.1)
                    yield 'verm',block(s*(b-.28)-.1,s*(b-.28)+.1,h+2.24,h+5,a-.1,a+.1)
                yield 'plaster',block(-b+.5,b-.5,h+2.24,h+4.82,s*(b-.54)-.1,s*(b-.54)+.1)
                yield 'plaster',block(s*(b-.54)-.1,s*(b-.54)+.1,h+2.24,h+4.82,-b+.65,b-.65)


def bridge(height,levels):
    for z in (-24,0,24):
        for role,m in shrine(levels if not z else 1):
            yield role,m.apply_translation([0,height,z])
    for j in range(-80,80):
        yield 'board',block(-8,8,height-.25,height,j*.5,j*.5+.49)
    for z in range(-40,41,4):
        yield 'nuki',block(-8,8,height-.95,height-.25,z-.23,z+.23)
        for x in (-6,-2,2,6):
            yield 'ishi',block(x-.65,x+.65,0,.65,z-.65,z+.65)
            yield 'pile',block(x-.4,x+.4,.65,height-1.6,z-.4,z+.4)
            yield 'knee',brace(x,height-4,z,-1.55 if x>0 else 1.55,3.05)
    for s in (-1,1):
        for x in (2*s,6*s):
            yield 'sill',block(x-.36,x+.36,height-1.6,height-.95,-40.3,40.3)
        for j in range(-80,81):
            yield 'verm',block(7.7*s-.08,7.7*s+.08,height,height+1.24,.5*j-.08,.5*j+.08)
        yield 'verm',block(7.7*s-.14,7.7*s+.14,height+1.24,height+1.4,-40,40)
        for j in range(height*5):
            z = s*(40.2+j*.4)
            yield 'tread',block(-7,7,height-.2*(j+1),height-.2*j,z-.2,z+.2)
            # Housed stair carriages: three risers deep, clipped at grade.
            if j+1 < height*5:
                for x in (-5,0,5):
                    yield 'sill',block(x-.2,x+.2,max(0,height-.2*(j+4)),
                                       height-.2*(j+1),z-.2,z+.2)
            if j%5==0:
                yield 'pile',block(-6.8,6.8,0,height-.2*(j+4),z-.15,z+.15)


def members():
    for i in range(-3,4):
        for role,m in bridge(16-3*abs(i),5-abs(i)):
            yield role,m.apply_translation([21*i,0,0])
