"""Fukui parade: exhibition wagasa before a giant yaguramon. Metres, Y up."""
from math import sin, cos, tan, pi
import numpy as np
from trimesh.transformations import rotation_matrix
from .garan import place
from .jokamachi import yaguramon
from .renritsu import turret
from .mino import sleeve
from .woolhall import block, cut_stock

SITES = [(x,10+i%2*2,z) for i,z in enumerate((-27,-13,1)) for x in range(-28,29,14)]
A = .32
P = pi/6


def fork(w=.032):
    """Open mouth between two cheeks; square axle carries a round journal."""
    X = [.69,.81,1-w,1+w,1.14]
    Y = [-.15,-w,w,.15]
    Z = [-.18,-.08,.08,.18]
    yield 'fork',cut_stock(X,Y,Z,lambda i,j,k:not ((i and k==1) or (i==2 and j==1)))
    yield 'drift',block(1-w,1+w,-w,w,-.21,.21)
    yield 'bush',journal(.16,w,.055,True,False)


def journal(width,r,R,inside,outside):
    m = sleeve(width,r,R,inside,outside)
    m.vertices[:] = m.vertices[:,[1,2,0]]+[1,0,0]
    return m


def polar(stock,p,a=0,t=0):
    M = rotation_matrix(-a,[0,1,0]) @ rotation_matrix(t,[0,0,1],[1,0,0])
    M[:3,3] += p
    for role,m in stock:
        yield role,m.apply_transform(M)


def hub():
    for j in range(12):
        m = block(.27,.69,-.15,.15,-1,1)
        m.vertices[:,2] *= m.vertices[:,0]*tan(P/2)
        yield from polar([('collar',m),*fork()],(0,0,0),j*P)


def arm(long):
    yield 'eye',journal(.14,.058,.091,False,True)
    if long:
        for s in (-1,1):
            yield 'bamboo',block(1.091,6,-.056,.056,.053*s-.017,.053*s+.017)
        yield 'rivet',journal_pin()
    else:
        yield 'stay',block(1.091,3.42,-.042,.042,-.034,.034)
        yield 'knuckle',journal(.068,.035,.08,False,True).apply_translation([2.5,0,0])


def journal_pin():
    return journal(.072,.009,.033,False,False).apply_translation([2.5,0,0])


def paper(i):
    for j in range(48):
        for k in range(16):
            r = .22+k*(1+5*cos(A)-.22)/16
            m = block(r,r+(1+5*cos(A)-.22)/16,0,.025,j*P/4,(j+1)*P/4)
            v = m.vertices
            d,h,a = v.T.copy()
            v[:] = np.column_stack([d*np.cos(a),h+.1+(1-d)*tan(A),d*np.sin(a)])
            color = ('crimson','azure','plum')[i%3]
            if k in (1,14): color = 'foil'
            elif k in (5,6,7,8,9) and (j+k)%4<2 or k==12: color = 'ivory'
            yield color,m


def groups():
    for i,site in enumerate(SITES):
        p = np.array(site,dtype=float)
        q = p-[0,5*sin(A),0]
        yield i,'runner',q,0,polar(hub(),q)
        for j in range(12):
            a = j*P
            offset = np.array([cos(a),0,sin(a)])
            yield i,'rib',p+offset,a,polar(arm(True),p,a,-A)
            yield i,'brace',q+offset,a,polar(arm(False),q,a,A)
        yield i,'skin',p,0,polar(paper(i),p)


def architecture():
    yield 'court',block(-36,36,-.7,0,-35,35)
    yield from place(yaguramon(),0,22,scale=2.8)
    for s in (-1,1):
        yield from place(turret(s,False,3),25*s,22)
    for x,y,z in SITES:
        yield 'pad',block(x-1,x+1,0,.6,z-1,z+1)
        for j in range(12):
            m = block(.005,.265,.6,y+.15,-1,1)
            m.vertices[:,2] *= m.vertices[:,0]*tan(P/2)
            yield from polar([('shaft',m)],(x,0,z),j*P)
        yield "finial",block(x-.31,x+.31,y+.15,y+.56,z-.31,z+.31)
        yield from polar(hub(),(x,y,z))


def members():
    yield from architecture()
    for *_,stock in groups():
        yield from stock
