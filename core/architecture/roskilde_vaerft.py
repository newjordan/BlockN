"""Roskilde royal shipyard study: fan of five sheer-lined oak vaults, Y up."""
from math import cos, sin, pi
from .garan import slope
from .woolhall import cut_stock, brace, block


def crown():
    """Drop twin stepped futtocks into the keel, drive tapered dogs from opposite faces."""
    xs = [-1.5,-1.04,-.8,-.6,-.25,.25,.6,.8,1.04,1.5]
    ys = [0,.32,.56,.82,1,1.4]
    zs = [-.65,-.32,.32,.65]
    def rake(m):
        for p in m.vertices:
            if abs(p[1]-.82)<1e-8:
                p[1] += (.09 if p[0]>0 else -.09)*p[2]
        return m
    def seat(i,j,k):
        return k==1 and (abs(i-4)>=2 and j>=1 or abs(i-4)==1 and j>=4)
    yield 'keel',rake(cut_stock(xs,ys,zs,lambda i,j,k:not seat(i,j,k) and not (i in (1,7) and j==2)))
    for sign in (-1,1):
        yield 'futtock',rake(cut_stock(xs,ys,zs,lambda i,j,k:sign*(i-4)>0 and seat(i,j,k) and not (i in (1,7) and j==2)))
        a,b = sorted((sign*.8,sign*1.04))
        yield 'dog',rake(block(a,b,.56,.82,-.96,.96))


def mould(i):
    a = pi*i/48
    return 1.5+11*sin(a), 1.4-14*(1-cos(a))


def hall(n,h):
    def sheer(z):
        return h+6*(z/(4*n))**4
    for j in range(-n,n+1):
        z = 4*j
        y = sheer(z)
        for role,m in crown():
            yield role,m.apply_translation((0,y,z))
        yield 'tie',block(-13,13,y-14,y-13.36,z-.36,z+.36)
        yield 'king',block(-.32,.32,y-13.36,y,z-.32,z+.32)
        for s in (-1,1):
            x = s*12.45
            yield 'pad',block(x-.85,x+.85,-.6,0,z-.85,z+.85)
            yield 'mast',block(x-.45,x+.45,0,y-14,z-.45,z+.45)
            yield 'knee',brace(x,y-19,z,-4*s,5)
            for i in range(24):
                a,u = mould(i)
                b,v = mould(i+1)
                lo,hi = sorted((s*a,s*b))
                def top(X,Z):
                    return u+(abs(X)-a)*(v-u)/(b-a)
                yield slope('rib',lo,hi,z-.32,z+.32,lambda X,Z:y+top(X,Z)-.76,.76)
                if i in (4,10,16,20):
                    yield 'strut',block(s*a-.12,s*a+.12,y-13.36,y+u-.76,z-.14,z+.14)
                if j==n:
                    continue
                for k in range(4):
                    def skin(X,Z):
                        return top(X,Z)+y+(Z-z)*(sheer(z+4)-y)/4
                    yield slope(('fjord','teal','teal','brass' if i in (3,19) else 'pine')[i%4],lo,hi,z+k,z+k+1,skin,.22)
            if j<n:
                yield slope('plate',x-.29,x+.29,z,z+4,lambda X,Z:y-14.6+(Z-z)*(sheer(z+4)-y)/4,.6)
                for k in range(12):
                    u = x-s*.7
                    yield 'lath',block(u-.06,u+.06,0,6,z+k/3,z+k/3+.15)
                yield 'rail',block(u-.2,u+.2,6,6.25,z,z+4)
        if j<n:
            yield slope('crest',-1.5,1.5,z,z+4,lambda X,Z:y+1.4+(Z-z)*(sheer(z+4)-y)/4,.33)
            yield slope('spine',-.25,.25,z+.65,z+3.35,lambda X,Z:y+(Z-z-.65)*(sheer(z+4)-y)/2.7,1.4)
            for k in range(10):
                yield 'board',block(-13,13,-.3,0,z+k*.4,z+k*.4+.395)
    # Launch cradle with rising stems and open frames for a longship under construction.
    end = 4*n-4
    for z in range(-end,end+1,2):
        t = (z/end)**2
        w = 5.6-5*t
        y = 1+4*t*t
        yield 'stool',block(-.56,.56,0,y-.4,z-.3,z+.3)
        if z<end:
            yield slope('runner',-.27,.27,z,z+2,lambda X,Z:y-.4+(Z-z)*(1+4*((z+2)/end)**4-y)/2,.4)
        for s in (-1,1):
            for i in range(12):
                yield 'frame',brace(s*w*sin(i*pi/24),y+3*(i/12)**2,z,
                    s*w*(sin((i+1)*pi/24)-sin(i*pi/24)),3*(2*i+1)/144)
            if z<end:
                m = block(-.13,.13,0,.28,z,z+2)
                for p in m.vertices:
                    q = (p[2]/end)**2
                    p[0] += s*(5.6-5*q)
                    p[1] += 4+4*q*q
                yield 'gunwale',m
    for s in (-1,1):
        for i in range(16):
            yield 'beak',block(-.42,.42,h+7.73+i*.48,h+8.21+i*.48,
                s*(4*n-.5+2*sin(i*pi/16))-.45,s*(4*n-.5+2*sin(i*pi/16))+.45)


def members():
    for i in range(-2,3):
        for role,m in hall(11-abs(i),36-5*abs(i)):
            a = i*.21
            m.apply_transform([[cos(a),0,sin(a),38*i],[0,1,0,0],[-sin(a),0,cos(a),0],[0,0,0,1]])
            yield role,m
