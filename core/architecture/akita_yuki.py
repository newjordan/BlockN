"""Akita Yuki: imagined winter Kantō arena. Eight diamond vaults, metres, Y up."""
from math import pi, sin, cos
from .kigumi import block
from .woolhall import cut_stock, brace
from .garan import slope


def matched_skin(*args):
    # Use the same quad diagonal above and below each twisted end cell.
    m = cut_stock(*args)
    for i in range(0,len(m.faces),2):
        if m.face_normals[i,1]<-.99:
            a,b,c = m.faces[i]
            d = m.faces[i+1,2]
            m.faces[i:i+2] = [(b,c,d),(b,d,a)]
    return m


def scissor():
    """Diagonal stocks in u,v coordinates. Both shoulders house half the depth."""
    a = [-.75,-.15,-.05,.05,.15,.75]
    y = [-.32,0,.32]
    yield 'lower',matched_skin(a,y,a[1:-1],lambda i,j,k:
        i in (0,4) or (j==0 and (i,k)!=(2,1)))
    yield 'upper',matched_skin(a[1:-1],y,a,lambda i,j,k:
        k in (0,4) or (j==1 and (i,k)!=(1,2)))
    yield 'drift',cut_stock(a[2:4],[-.56,*y,.32+.04],a[2:4],lambda *p:True)


def node(stock,x,z,peak):
    """Tangent plane at each station; bisect adjacent pitches across butt ends."""
    for role,blank in stock:
        mesh = blank.copy()
        for p in mesh.vertices:
            u,h,v = p
            dx = u+v
            rise = peak-(x*x+2*x*dx)/10
            if abs(u)==.75 or abs(v)==.75:
                step = 2*(u if abs(u)==.75 else v)
                rise -= step*(dx-step/2)/10
            p[:] = x+dx,h+rise,z+v-u
        yield role,mesh


def lamps(x,y,z,n):
    yield 'bamboo',block(x-.08,x+.08,y,y+n*.95+.25,z-.08,z+.08)
    for i in range(n):
        h = y+.95*(i+1)
        r = min(5,n-i)*.8
        yield 'bamboo',block(x-r,x+r,h,h+.08,z-.06,z+.06)
        for j in range(-min(5,n-i),min(5,n-i)):
            a = x+(j+.5)*.8
            yield 'akari' if (i+j)%3 else 'red',block(a-.28,a+.28,h-.79,h,z-.24,z+.24)
            yield 'ink',block(a-.21,a+.21,h-.85,h-.79,z-.18,z+.18)


def vault(stock,peak):
    for i in range(-6,7):
        for j in range(-10,11):
            if (i+j)%2==0:
                yield from node(stock,1.5*i,1.5*j,peak)
    eave = peak-8.1-.32
    for s in (-1,1):
        x = s*9
        for z in range(-15,16,3):
            yield 'ishi',block(x-.68,x+.68,-.9,0,z-.68,z+.68)
            yield 'hashira',block(x-.35,x+.35,0,eave-1.1,z-.35,z+.35)
            for d in (-1,1):
                if abs(z+d)<16:
                    yield 'knee',brace(0,eave-3.3,0,d*1.45,2.2).apply_transform(
                        [[0,0,-1,x],[0,1,0,0],[1,0,0,z],[0,0,0,1]])
        cap = block(x-.45,x+.45,eave-1.1,eave,-16,16)
        for p in cap.vertices:
            if p[1]==eave:
                p[1] -= x*(p[0]-x)/5
        yield 'keta',cap
        for j in range(6):
            r = 5+j*.6
            yield 'bench',block(*sorted((s*r,s*(r+.6))),0,.38*(j+1),-14,14)
        for z in (-12,0,12):
            yield from lamps(s*4,0,z+1.5,4)
    for i in range(-40,40):
        for j in range(-16,16):
            yield slope('snow' if j%5 else 'seam',i/4,(i+1)/4,j,j+1,
                        lambda x,z:peak+.41-x*x/10,.16)
    for z in (-15,15):
        for i in range(-40,40):
            yield slope('barge',i/4,(i+1)/4,z-.25,z+.25,lambda x,b:peak-.65-x*x/10,.42)
    for j in range(-64,64):
        yield 'board',block(-10,10,-.22,0,j/4,j/4+.25)


def members():
    stock = list(scissor())
    for k in range(8):
        c,s = cos(k*pi/4),sin(k*pi/4)
        for role,m in vault(stock,22 if k%2==0 else 16):
            yield role,m.apply_transform([[c,0,-s,-42*s],[0,1,0,0],[s,0,c,42*c],[0,0,0,1]])
    for i in range(8):
        r = 12-i*.5
        yield 'stage',block(-r,r,i*.4-.4,i*.4,-r,r)
    for i in range(-1,2):
        for j in range(-2,3):
            yield from lamps(8*i,2.8,4*j,32-5*(abs(i)+abs(j)))
