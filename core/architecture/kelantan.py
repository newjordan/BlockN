"""Kelantan-inspired Balai Besar. Suspended ties and crossed papan pemeleh, Y up."""
from .kigumi import block
from .woolhall import cut_stock


def hanger():
    """A pair of counter-sliding keys under the tie; withdraw upper towards +Z."""
    yield 'tie',cut_stock([-8.4,-.24,.24,8.4],[15,15.8],[-.4,-.22,.22,.4],
                          lambda i,j,k: i!=1 or k!=1)
    yield 'king',cut_stock([-.42,-.24,-.13,.13,.24,.42],[14.27,14.6,15,15.8,25.5],
                           [-.42,-.22,.22,.42],lambda i,j,k: j==3 or
                           (k==1 and 0<i<4 and not (i==2 and j==1)))
    for role,a,b in [('heel',14.6,14.8),('wedge',14.8,15)]:
        m = block(-.13,.13,a,b,-.83,.83)
        _,y,z = m.vertices.T
        y[y==14.8] -= .14*z[y==14.8]
        yield role,m


def slope(a,b,y,h,z,w,t):
    m = block(min(a,b),max(a,b),y,y+t,z,z+w)
    x,v,_ = m.vertices.T
    v[:] += (x-a)*(h-y)/(b-a)
    return m


def bent(z):
    yield from hanger()
    for s in (-1,1):
        for d,h in [(8,15),(13,10),(17,8)]:
            x = s*d
            yield 'ishi',block(x-.62,x+.62,0,.6,-.62,.62)
            yield 'stilt',block(x-.36,x+.36,.6,3.59,-.36,.36)
            yield 'post',block(x-.36,x+.36,4.16,h,-.36,.36)
            for k in range(3):
                r = .44+.18*k
                yield 'collar',block(x-r,x+r,h-1+.24*k,h-.76+.24*k,-.42,.42)
            yield 'brace',slope(x,x-2.5*s,1,3.31,-.14,.28,.28)
        yield 'brace',slope(.42*s,5*s,17,19.5,-.18,.36,.34)
        yield 'principal',slope(.42*s,8*s,25.225,15.75,-.24,.48,.48)
        yield 'outlook',slope(8*s,13*s,12.5,10,-.2,.4,.4)
        yield 'outlook',slope(13*s,17*s,9.6,8,-.2,.4,.4)
        if abs(z)==24:
            for i in range(22):
                x = s*(.6+i*.33)
                yield 'screen',block(x-.135,x+.135,15.8,25.75-1.25*abs(x),-.12,.12)


def roofs(s):
    # Long ridge, two independently pitched gallery skirts and gilded eave teeth.
    for a,b,y,h,n in [(0,9,26.5,15.25,30),(8,14,13.3,10.3,16),(13,18,10.3,8.3,12)]:
        for i in range(162):
            z = -27+i/3
            def strip(l,r,offset,t,w=1/3):
                return slope(s*(a+l*(b-a)),s*(a+r*(b-a)),y+l*(h-y)+offset,
                             y+r*(h-y)+offset,z,w,t)
            if i%3==0:
                yield 'rafter',strip(0,1,-.27,.27,.17)
            for j in range(n):
                yield 'kawara',strip(j/n,(j+1)/n,0,.12)
            x = s*(b+.09)
            m = block(x-.08,x+.08,h-.8-.32*(i%2),h-.21,z,z+1/3)
            _,v,u = m.vertices.T
            u[v<h-.3] = z+1/6+.14*(u[v<h-.3]-z-1/6)
            yield 'gold',m
        x = s*(b+.09)
        yield 'trim',block(x-.09,x+.09,h-.24,h+.18,-27,27)
        for end in (-1,1):
            z = 27*end-.14+s*.14
            ext = 2.4 if not a else 0
            yield 'barge',slope(-ext*s if ext else a*s,b*s,y+1.25*ext,h,z,.28,.42)
            for j in range(1,int(b-a)+1):
                d = a+j-.5
                yield 'gold',slope(s*(d-.24),s*(d+.24),y+(h-y)*(j-.5)/(b-a),
                                   y+(h-y)*(j-.5)/(b-a)+.58,z-.04,.36,.12)


def members():
    yield 'court',block(-23,23,-.45,0,-35,31)
    for z in range(-24,25,4):
        for role,m in bent(z):
            yield role,m.apply_translation([0,0,z])
        yield 'joist',block(-17.4,17.4,3.59,4,-.18+z,.18+z)
    for j in range(140):
        yield 'board',block(-17.5+j/4,-17.25+j/4,4,4.16,-24.5,24.5)
    for j in range(26):
        yield 'tread',block(-4,4,0,(j+1)*.16,-32.3+j*.3,-32+j*.3)
    yield 'ridge',block(-.36,.36,25.5,26.23,-27,27)
    for s in (-1,1):
        yield from roofs(s)
        for d,y in [(8,15.8),(13,10.4),(17,8.4),(17,5),(13,8.8),(8,12.5)]:
            x = s*d
            yield 'nuki',block(x-.21,x+.21,y,y+.35,-25,25)
        for i in range(12):
            z = -24+4*i
            for j in range(12):
                x = 17*s
                u = z+.5+j*.27
                yield 'screen',block(x-.07,x+.07,4.16,5,u,u+.13)
                yield 'screen',block(x-.07,x+.07,6.7+.46*(1-abs(j-5.5)/6),8,u,u+.13)
    # Five receding throne platforms and a pierced sunburst back screen.
    for i in range(5):
        w = 6-.65*i
        yield 'dais',block(-w,w,4.16+i*.2,4.36+i*.2,14+i*.42,23)
    for i in range(-30,31):
        yield 'gold',block(i*.16-.065,i*.16+.065,5.16,11-.004*i*i,22,22.18)
