"""South Nias Omo Sebua study: splayed walls above crossed subfloor bents."""
from .kigumi import block
from .woolhall import cut_stock
from .garan import slope, place


def foot():
    """Oblique through socket. Rack both cheeks and the cross-key with the tenon."""
    xs = [-2,-.38,-.13,.13,.38,2]
    ys = [0,.39,.61,1]
    zs = [-.66,-.25,.25,.66]
    bed = cut_stock(xs,ys,zs,lambda i,j,k: not (k==1 and 1<=i<=3 or i==2 and j==1))
    v = bed.vertices
    inside = abs(v[:,0])<1
    v[inside,0] += v[inside,1]-1
    yield 'sleeper',bed
    leg = cut_stock([-.56,*xs[1:-1],.56],ys+[7],[-.42,-.25,.25,.42],
                    lambda i,j,k: j==3 or k==1 and 1<=i<=3 and not (j==1 and i==2))
    for role,m in [('raker',leg),('key',block(-.13,.13,.39,.61,-.94,.94))]:
        m.vertices[:,0] += m.vertices[:,1]-1
        yield role,m


def bent():
    for s in (-1,1):
        for d in (-1,1):
            x = s*6-d*3
            yield 'ishi',block(x-2.1,x+2.1,-.45,0,.8*d-.75,.8*d+.75)
            yield from place(foot(),x,.8*d,0 if d==1 else 2)
    for x in range(-12,13,4):
        yield 'ishi',block(x-.85,x+.85,-.45,0,-.7,.7)
        yield 'pile',block(x-.47,x+.47,0,7,-.36,.36)
    for z in (-.82,0,.82):
        yield 'cap',block(-12.6,12.6,7,7.6,z-(.45 if z else .37),z+(.45 if z else .37))
    yield 'tie',block(-13,13,12,12.5,-.26,.26)
    for x in (-10,-6,6,10):
        yield 'pillar',block(x-.3,x+.3,8.2,12,-.3,.3)
    for x in range(-12,13,3):
        yield 'prop',block(x-.19,x+.19,12.5,skin(x,0)-.65,-.18,.18)
    for s in (-1,1):
        a,b = sorted((12*s,14*s))
        yield slope("principal",a,b,-.2,.2,lambda x,z:skin(x,z)-.65,.45)
        for i in range(4):
            a,b = sorted((s*3*i,s*3*(i+1)))
            yield slope('principal',a,b,-.2,.2,lambda x,z:skin(x,z)-.65,.45)


def skin(x,z):
    return 35-2.25*abs(x)+.045*x*x


def roof():
    for s in (-1,1):
        for i in range(42):
            a,b = sorted((s*i/3,s*(i+1)/3))
            for j in range(168):
                z = j/3-28
                yield slope('palm' if (i*7+j*11)%13<9 else 'fibre',a,b,z,z+1/3,skin,.15)
        for i in range(1,15):
            x = i*s
            yield slope('purlin',x-.11,x+.11,-28,28,lambda x,z:skin(x,z)-.2,.2)
        for z in (-28,28):
            for i in range(14):
                a,b = sorted((s*i,s*(i+1)))
                yield slope('verge',a,b,z-.15,z+.15,lambda x,z:skin(x,z)-.45,.76)
    yield 'ridge',block(-.3,.3,34.8,35.7,-29,29)


def wall(n,door=False):
    """Outward leaning board apron, open grille and polychrome lozenges."""
    for i in range(-n*4,n*4):
        x = i/4
        if door and -2<=x<2:
            continue
        yield 'board',block(x,x+.25,8.2,10,-.1,.1)
        yield 'grille',block(x,x+.09,10,11.7,-.07,.07)
    for y in (9.8,11.7):
        for a,b in ([(-n,-2),(2,n)] if door else [(-n,n)]):
            yield 'rail',block(a,b,y,y+.3,-.18,.18)
    for x in range(-n,n):
        if door and -2<=x<2:
            continue
        for s in (-1,1):
            for d in (-1,1):
                a,b = sorted((x+.5,x+.5+s*.46))
                yield slope('ochre' if d==1 else 'red',a,b,-.19,-.1,
                            lambda t,z:8.9+d*(.46-abs(t-x-.5)),.12)


def members():
    for z in range(-24,25,4):
        yield from place(bent(),0,z)
    for x in range(-12,13):
        yield 'joist',block(x-.17,x+.17,7.6,8,-25,25)
    for j in range(200):
        yield 'floor',block(-12,12,8,8.2,j/4-25,j/4-24.75)
    for s in (-1,1):
        for role,m in wall(25):
            m.vertices[:,2] -= (m.vertices[:,1]-8.2)/4
            yield from place([(role,m)],12*s,0,1 if s==1 else 3)
        yield from place(wall(12,s<0),0,s*25,0 if s<0 else 2)
        for j in range(88):
            y = 12+j/4
            # Invert the quadratic roofline at the top edge of each course.
            r = (2.25-(2.25**2-.18*(35-y-.9))**.5)/.09
            yield 'gableboard',block(-r,r,y,y+.25,s*25-.1,s*25+.1)
            if j%4==0:
                for i in range(-int(r),int(r)):
                    yield 'ochre' if i%2 else 'red',block(i,i+1,y,y+.22,s*25-.2,s*25+.2)
    for i in range(41):
        z = -25-.32*i
        yield 'tread',block(-2,2,8-.2*i,8.2-.2*i,z-.32,z)
    for x in (-2,0,2):
        yield slope('stringer',x-.2,x+.2,-38.12,-25,lambda x,z:7.6+.625*(z+25),.4)
    for j in range(4):
        yield 'red',block(-5+j*.35,5-j*.35,8.2+j*.2,8.4+j*.2,15+j*.4,23)
    for x in (-2,0,2):
        yield 'seat',block(x-.8,x+.8,9,9.6,18,20)
        yield 'ochre',block(x-.8,x+.8,9.6,12,19.7,20)
    yield from roof()
