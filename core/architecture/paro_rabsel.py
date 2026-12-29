"""Imagined Bhutanese valley monastery. Sliding corbel courses under painted rabsel."""
from .garan import place
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def corbel(flare=.07):
    """Slide each upper billet in from outside; its uncut nose stops at the lower end."""
    for i,role in enumerate(('root','reach','beak')):
        h = .4*i
        nose = -1-.65*i
        m = cut_stock([-.32,-.1,.1,.32],[h-.16,h,h+.24,h+.4],
                      [nose,nose+.65,1], lambda a,b,c:
                      (i>0 and a==1 and c==1) if b==0 else
                      not (i<2 and b==2 and a==1))
        x,y,_ = m.vertices.T
        for level in ([h-.16] if i else [])+([h+.24] if i<2 else []):
            mask = (y==level)&(abs(x)==.1)
            x[mask] *= 1+10*flare
        yield role,m


def facade():
    for x in range(-9,10,3):
        yield from place(corbel(),x,-12)
        yield 'red',block(x-.18,x+.18,1.4,4.65,-14.1,-13.74)
        for j,w in enumerate((.26,.42,.68)):
            yield ('gold','jade','red')[j],block(x-w,x+w,4.05+j*.2,4.25+j*.2,-14.2,-13.65)
    yield 'board',block(-9.4,9.4,1.2,1.4,-14.25,-11)
    for s in (-1,1):
        yield 'red',block(*sorted((9.15*s,9.4*s)),1.4,4.65,-14,-12)
        yield 'plaster',block(*sorted((9.4*s,(12 if s>0 else 11)*s)),0,5,-12,-11)
    for i in range(6):
        x = -9+3*i
        yield 'jade',block(x+.18,x+2.82,1.4,2.36,-14,-13.85)
        for j in range(7):
            a = x+.3+.4*j
            yield 'gold',block(a-.08,a+.08,1.55,2.24,-14.09,-14)
            if j<6:
                yield 'red',block(a+.12,a+.28,2.36,4.12,-14,-13.85)
        for h in (2.36,3.7,4):
            yield 'red',block(x+.18,x+2.82,h,h+.1,-14.08,-13.8)
    yield 'red',block(-9.4,9.4,4.65,5,-14.3,-11)
    yield 'gold',block(-9.4,9.4,4.76,4.85,-14.38,-14.3)


def roof():
    for j in range(18):
        for i in range(36):
            m = block(-1+i/18,-1+(i+1)/18,0,.13,-16+.8*j,-15.2+.8*j)
            x,y,z = m.vertices.T
            x *= -z
            y += 8+.36*z
            yield ('slate','rust','tile')[(j+i*i)%3],m
    for i in range(-18,18):
        u = i/18
        yield 'rafter',timber((16*u,2.1,-16),(1.6*u,7.28,-1.6),.2)
    for i in range(-10,11,5):
        yield 'red',block(i-.28,i+.28,0,3.6,-10.28,-9.72)
    yield 'plate',block(-10,10,3.6,4.05,-10.3,-9.7)


def tower(n):
    yield 'ishi',block(-12,12,0,1,-12,12)
    for j in range(5):
        yield 'tread',block(-2,2,0,.2*(j+1),-14+.4*j,-13.6+.4*j)
    for k in range(n):
        h = 1+5*k
        for t in range(4):
            if k:
                for role,m in place(facade(),0,0,t):
                    yield role,m.apply_translation([0,h-1.4,0])
            else:
                for s in (-1,1):
                    yield from place([('plaster',block(*sorted((2*s,(12 if s>0 else 11)*s)),1,4.6,-12,-11))],0,0,t)
                yield from place([('red',block(-2,2,4.25,4.6,-12,-11))],0,0,t)
        for x in (-6,0,6):
            for z in (-6,0,6):
                yield 'red',block(x-.27,x+.27,h,h+4.4,z-.27,z+.27)
                yield 'gold',block(x-.45,x+.45,h+4,h+4.4,z-.45,z+.45)
            yield 'beam',block(x-.32,x+.32,h+4.4,h+4.8,-11,11)
        for j in range(88):
            z = j/4-11
            for a,b in ([(-11,8),(10,11)] if -4<=z<4 and k<n-1 else [(-11,11)]):
                yield 'board',block(a,b,h+4.8,h+5,z,z+.25)
        if k<n-1:
            for j in range(25):
                yield 'step',block(8,10,h+.2*j,h+.2*j+.2,-4+.32*j,-3.68+.32*j)
            for x in (8.1,9.9):
                yield 'string',timber((x,h,-4),(x,h+4.8,4),.3)
        for x in (-4,-2,2,4):
            for j in range(10):
                yield 'mat',block(x-.78,x+.78,h,h+.09,j-5,j-4.08)
        for j in range(7):
            w = 4-.46*j
            yield 'gold' if j%2 else 'red',block(-w,w,h+.42*j,h+.42*(j+1),9-w*.42,9+w*.42)
    top = 1+5*n
    for t in range(4):
        for role,m in place(roof(),0,0,t):
            yield role,m.apply_translation([0,top,0])
    yield 'mast',block(-.5,.5,top,top+7.4,-.5,.5)
    for j in range(10):
        w = 1.8-.18*j
        yield 'gold',block(-w,w,top+7.4+.46*j,top+7.86+.46*j,-w,w)


def members():
    yield 'grass',block(-66,66,-4,0,-56,52)
    yield from place(tower(7),0,18,scale=1.65)
    for s in (-1,1):
        for z,n in ((18,4),(-22,3)):
            yield from place(tower(n),46*s,z)
        for j in range(24):
            x = 18*s
            yield 'post',block(x-.12,x+.12,0,9,-51+2*j,-50.76+2*j)
            for i in range(6):
                yield ('jade','red','gold','plaster')[j%4],block(x-.5,x+.5,3+i,3.94+i,-51.1+2*j,-51+2*j)
    for j in range(52):
        yield 'path',block(-8,8,0,.04,-56+j,-55.06+j)
