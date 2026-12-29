"""Konpira-inspired festival theatre. Invented nine-seri choreography, metres Y up."""
from .awa_fusuma import pavilion, pigment
from .awa_ningyo import puppet
from .garan import place
from .woolhall import block, cut_stock


WAYS = (-12,0,12)


def collar():
    """Recessed front gate on two ears; paired top-driven kusabi."""
    x = [-.6,-.47,-.33,-.26,-.18,.18,.26,.33,.47,.6]
    z = [-.5,-.42,-.26,-.18,.18,.5]
    y = [0,.48,1.2,1.68]
    def solid(i,j,k):
        return not (i==4 and k==3 or i in (1,7) and k==1)
    def gate(i,j,k):
        return k<=2 and (3<=i<=5 or j==1)
    for name,front in [('jaw',False),('gate',True)]:
        m = cut_stock(x,y,z,lambda i,j,k:solid(i,j,k) and gate(i,j,k)==front)
        yield name,taper(m)
    for a in (-.47,.33):
        yield 'kusabi',taper(block(a,a+.14,0,1.91,-.42,-.26))


def taper(m):
    for p in m.vertices:
        if .32<abs(p[0])<.48 and -.43<p[2]<-.25:
            p[0] += .018*p[1]*(1 if abs(p[0])>.4 else -1)*(1 if p[0]>0 else -1)
    return m


def traps():
    for z in WAYS:
        for x in WAYS:
            for s in (-1,1):
                for t in (-1,1):
                    yield from place(collar(),x+s*1.1,z+t*1.1)
            yield 'seri',block(x-1.96,x+1.96,5.75,6,z-1.96,z+1.96)
            for s in (-1,1):
                a = x+s*1.1
                for t in (-1,1):
                    b = z+t*1.1
                    yield 'slide',block(a-.16,a+.16,.04,5.75,b-.16,b+.16)
            for r,m in place(puppet(),x,z,2):
                yield r,m.apply_translation([0,3,0])


def members():
    yield 'court',block(-36,36,-4.5,-4,-34,29)
    for z in WAYS:
        for x in WAYS:
            for s in (-1,1):
                a = x+s*1.1
                for t in (-1,1):
                    b = z+t*1.1
                    yield 'sill',cut_stock([a-.6,a-.18,a+.18,a+.6],[-4,0],
                        [b-.5,b-.18,b+.18,b+.5],lambda i,j,k:i!=1 or k!=1)
            for i in range(20):
                b = z-6+i*.4 if i<10 else z+2+(i-10)*.4
                yield 'board',block(x-2,x+2,5.75,6,b,b+.4)
            for b in (z-5,z-3,z+3,z+5):
                yield 'joist',block(x-2,x+2,5.4,5.75,b-.16,b+.16)
                for a in (x-1.7,x+1.7):
                    yield 'post',block(a-.15,a+.15,-4,5.4,b-.15,b+.15)
    yield 'apronbase',block(-26,26,-4,5.75,18,22)
    for i in range(130):
        yield 'board',block(-26+i*.4,-25.6+i*.4,5.75,6,18,22)
    for i in range(120):
        x = -12+i*.2
        for j in range(30):
            yield pigment(x,j*.2,1),block(x,x+.2,6+j*.28,6.28+j*.28,21,21.2)
    for s in (-1,1):
        for i in range(70):
            a = s*(12.1+i*.2)
            yield ('pine','red','hair')[i//5%3],block(a-.1,a+.1,6,14.4,20.9,21.3)
        for edge,w in [(2,8),(14,12)]:
            for j in range(36):
                z = j-18
                h = 5.1+(35-j)*.067
                a,b = sorted((edge*s,(edge+w)*s))
                yield 'seat',block(a,b,-4,h,z,z+1)
                for i in range(w):
                    yield 'tatami',block(a+i+.02,a+i+.98,h,h+.08,z,z+.96)
        for level in (10,13.5):
            a,b = sorted((26*s,30*s))
            yield 'balcony',block(a,b,level-.36,level,-22,22)
            for i in range(176):
                z = -22+i*.25
                yield 'red',block(26*s-.06,26*s+.06,level,level+1,z,z+.08)
            yield 'gold',block(26*s-.1,26*s+.1,level+1,level+1.12,-22,22)
        for z in range(-20,21,4):
            yield 'red',block(29*s-.25,29*s+.25,-4,17.6,z-.25,z+.25)
    yield 'foundation',block(-32,32,-4,0,-34,-33)
    for z in (-24,-23,23,-30):
        for a,b in ([(-30,-14),(14,30)] if z<0 else [(-30,30)]):
            yield 'foundation',block(a,b,-4,0,z-.5,z+.5)
    yield 'transfer',block(-17,17,14.6,17.6,-23.6,-22.4)
    yield from pavilion(31,26,18,12,64)
    yield from place(pavilion(19,6,12,6,18),0,-27)
    for i in range(30):
        yield 'tread',block(-14,14,-4,(i+1)*.2,-33+i*.5,-32.5+i*.5)
    yield from traps()
