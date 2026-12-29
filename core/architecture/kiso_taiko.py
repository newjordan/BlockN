"""Kiso forest fête, speculative double-start hinoki procession around nine drums."""
from math import sin, cos, tau
from .aizu_spiral import eaves
from .hida_school import rotation, sector
from .kigumi import block
from .woolhall import cut_stock

BAY = tau/96
RISE = .125


def root():
    """Drop-in hammerhead in the helical curb; vertical oak peg through its neck."""
    x = [9.8,10,10.24,10.48,10.64,11,15]
    y = [-.78,-.46,-.16,0]
    z = [-1,-.8,-.48,-.23,.23,.48,.8,1]
    def tongue(i,k):
        return (i==1 and 1<=k<=5) or (2<=i<=4 and 2<=k<=4)
    def bore(i,k):
        return i==3 and k==3
    yield 'curb',cut_stock(x,y,z,lambda i,j,k: i<5 and j<2 and
                           not (j==1 and tongue(i,k) or bore(i,k)))
    yield 'blade',cut_stock(x,y,z,lambda i,j,k: (j==2 or j==1 and
                            (i==5 or tongue(i,k))) and not bore(i,k))
    yield 'peg',block(10.48,10.64,-.87,0,-.23,.23)


def wind(mesh,i,start):
    r,h,t = mesh.vertices.T.copy()
    mesh.vertices[:,0] = r*cos(BAY/2)
    mesh.vertices[:,1] = h+RISE*(i+.5+t/2)
    mesh.vertices[:,2] = r*t*sin(BAY/2)
    return mesh.apply_transform(rotation((i+.5+48*start)*BAY))


def procession():
    stock = list(root())
    for r in (10.85,14.85):
        for t in (-.75,-.25,.25,.75):
            stock.append(('pale',block(r-.048,r+.048,0,1.1,t-.09,t+.09)))
        for h in (.42,1.1):
            stock.append(('rail',block(r-.085,r+.085,h,h+.1,-1,1)))
    stock.append(('runner',block(14.26,14.7,-.78,-.46,-1,1)))
    for start in range(2):
        for i in range(384):
            for role,m in stock:
                yield role,wind(m.copy(),i,start)
            if i%4==0:
                yield 'bearer',wind(block(9.45,15.64,-1.22,-.78,-.62,.62),i,start)
                yield 'lamp',wind(block(14.68,15.02,1.2,1.76,-.34,.34),i,start)
        for i in range(5):
            a = (48*start+i)*BAY
            yield 'landing',sector(6.9,15,47.6,.4,a,a+BAY)
            yield 'tie',sector(5.6,15.5,47.13,.47,a,a+.022)
            a = (48*start-1-i)*BAY
            yield 'approach',sector(10,15,-1.5,1.5-.3*i,a,a+BAY)
    for i in range(0,96,4):
        a = (i+.5)*BAY
        for r in (9.57,15.32):
            yield 'post',sector(r-.19,r+.19,-1.5,49.1,a-.18/r,a+.18/r)


def members():
    yield from procession()
    yield 'shinbashira',block(-.56,.56,-2,65,-.56,.56)
    for i in range(24):
        a,b = i*tau/24,(i+1)*tau/24
        yield 'ishi',sector(.5,18,-2,.5,a,b)
        yield 'post',sector(5.38,5.94,-1.5,57.36,a-.04,a+.04)
        for j in range(9):
            h = 6*j
            yield 'nuki',sector(.53,7,h-.74,.5,a-.03,a+.03)
            yield 'board',sector(.56,6.9,h-.24,.24,a,b)
            yield 'bracket',sector(5.32,7.6,h+4+(3.86 if j==8 else 0),.42,a-.036,a+.036)
            yield 'masu',sector(6.8,7.48,h+4.42+(3.86 if j==8 else 0),.4,a-.044,a+.044)
            if j<8:
                yield 'fascia',sector(8.7,8.96,h+3.92,.44,a,b)
            if not (j==8 and i in (0,1,12,13)):
                for k in range(6):
                    u = a+k*(b-a)/6
                    yield 'renji',sector(5.97,6.06,h,4,u,u+.014)
                    yield 'paper',sector(5.92,5.97,h,4,u,u+(b-a)/6)
            # Vertical taiko: staves swell out to a brass hoop at mid-height.
            for y,slope in [(h,.19),(h+1.6,-.19)]:
                for k in range(4):
                    u = a+k*(b-a)/4
                    m = sector(3,3.18,y,1.6,u,u+(b-a)/4)
                    for p in m.vertices:
                        p[::2] *= 1+(p[1]-h if slope>0 else h+3.2-p[1])*.06
                    yield 'stave',m
            yield 'gold',sector(3.45,3.53,h+1.52,.16,a,b)
            yield 'skin',sector(.55,3.23,h+3.2,.09,a,b)
    for j in range(8):
        yield from eaves(5.9,8.96,5.7+6*j,-.46,192)
    yield from eaves(.54,16.6,60,-.46,288)
    for i in range(9):
        r = 1.53-.11*i
        yield 'gold',block(-r,r,60+i*.54,60.2+i*.54,-r,r)
