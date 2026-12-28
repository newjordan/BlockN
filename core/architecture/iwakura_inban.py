"""Iwakura mountain print terraces. Invented twin lead-screw presses, Y up, metres."""
import numpy as np
import trimesh
from .kigumi import block, sori, wedged_bent, tokyo
from .woolhall import cut_stock



def thread(nut=False):
    """Triangular thread. Mesh diagonals follow the helix, one sample per 1/16 turn."""
    n = 16
    layers = n*(2 if nut else 10)
    vertices, faces = [], []

    def ring(y,r):
        a = np.arange(n)*2*np.pi/n
        ids = np.arange(n)+len(vertices)
        vertices.extend(zip(r*np.cos(a),np.full(n,y),-r*np.sin(a)))
        return ids

    def strip(a,b):
        for i in range(n):
            faces.extend([(a[i-1],a[i],b[i]),(a[i-1],b[i],b[i-1])])

    for j in range(layers+1):
        r = .13+.07*abs((np.arange(n)-j)%n-8)/8
        row = ring(.015*j,r+(.016 if nut else 0))
        if j:
            strip(prev,row)
        else:
            first = row
        prev = row
    if nut:
        faces = [f[::-1] for f in faces]
        bottom,top = ring(0,.36),ring(.48,.36)
        strip(bottom,top)
        strip(first,bottom)
        strip(top,row)
    else:
        for i in range(1,n-1):
            faces.extend([(first[0],first[i+1],first[i]),(row[0],row[i],row[i+1])])
    return trimesh.Trimesh(vertices,faces,process=False)


def press(turns=0):
    if not 0 <= turns <= 5:
        raise ValueError('outside stroke')
    h = 1.48+.24*turns
    for x in (-1,1):
        yield 'foot',block(x-.32,x+.32,0,.7,-.76,.76)
        yield 'screw',thread().apply_translation([x,1,0])
        rot = trimesh.transformations.rotation_matrix(turns*2*np.pi,[0,1,0])
        yield 'nut',thread(True).apply_transform(rot).apply_translation([x,h,0])
        for s in (-1,1):
            yield 'grip',block(-.08,.08,0,.14,s*.56-.21,s*.56+.21).apply_transform(rot).apply_translation([x,h+.17,0])
    yield 'bed',block(-1.5,1.5,.7,1,-.8,.8)
    yield 'paper',block(-.65,.65,1,1.2,-.66,.66)
    yield 'platen',cut_stock([-1.5,-1.23,-.77,.77,1.23,1.5],[h-.28,h],[-.8,-.23,.23,.8],
                             lambda i,j,k: j==0 and not (i in (1,3) and k==1))
    yield 'stop',block(-1.4,1.4,3.4,3.62,-.32,.32)


def hall(levels):
    for level in range(levels):
        y = 5*level
        for i in range(-4,5):
            # Rotate through-ties across the drying nave.
            for role,m in wedged_bent(8,0,y,y+4.76):
                m.vertices[:,:] = np.column_stack((-m.vertices[:,2]+6*i,m.vertices[:,1],m.vertices[:,0]))
                yield role,m
            if level==levels-1:
                for s in (-1,1):
                    yield from tokyo(6*i,y+4.76,8*s,s)
        for s in (-1,1):
            yield 'keta',block(-25,25,y+4.76,y+5,8*s-.22,8*s+.22)
            for i in range(200):
                x = -25+i*.25
                a,b = sorted((s*(0 if not level else 3),s*9))
                yield 'board',block(x,x+.25,y-.24,y,a,b)
            for i in range(-4,4):
                x = 6*i+3
                if not level:
                    for role,m in press((i+4)%6):
                        yield role,m.apply_translation([x,y,5*s])
                else:
                    for u in (-2.5,2.5):
                        yield 'rack',block(x+u-.08,x+u+.08,y,y+3.6,6*s-.12,6*s+.12)
                    for j in range(3):
                        h = y+1.2*(j+1)
                        yield 'rod',block(x-2.6,x+2.6,h-.08,h,6*s-.08,6*s+.08)
                        for k in range(7):
                            u = x-2.4+.69*k
                            yield 'paper' if (i+k+j)%5 else 'indigo',block(u,u+.62,h-1,h,6*s-.1,6*s-.08)
            if level:
                yield 'rail',block(-23,23,y+1,y+1.14,3*s-.1,3*s+.1)
                for x in range(-23,24):
                    yield 'baluster',block(x-.05,x+.05,y,y+1,3*s-.05,3*s+.05)
        if level:
            for s in (-1,1):
                a,b = sorted((s*23,s*25))
                yield 'landing',block(a,b,y-.24,y,-3,3)
            for i in range(25):
                x = (-1)**level*(15.16+i*.32)
                yield 'tread',block(x-.16,x+.16,y-5+i*.2,y-4.8+i*.2,-3,3)
    for s in (-1,1):
        a,b = sorted((9*s,12*s))
        yield 'porch',block(-25,25,-.24,0,a,b)
    h = levels*5
    for s in (-1,1):
        yield 'purlin',block(-25,25,h+.42,h+2.47,8*s-.18,8*s+.18)
    for x in range(-24,25,6):
        yield 'beam',block(x-.2,x+.2,h,h+.42,-9,9)
        yield 'king',block(x-.23,x+.23,h+.42,h+7 if abs(x)<=12 else h+3.45,-.23,.23)
    yield 'ridge',block(-16,16,h+7,h+7.32,-.32,.32)
    yield from sori(28,12,11.9,6,h+1.5,18)


def members():
    for i in range(3):
        z,y = 36*i,7*i
        yield 'ishi',block(-28,28,-3,y-.24,z-12,z+12)
        for role,m in hall(i+2):
            yield role,m.apply_translation([0,y,z])
        if i:
            for j in range(35):
                a = z-24+j*12/35
                yield 'tread',block(-4,4,-3,y-7+.2*(j+1),a,a+12/35)
