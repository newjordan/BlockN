"""Hochgericht: the Eltz jury bridge, gaol and scalloped court of appeal."""
from collections import Counter
from math import cos, sin, pi
from .historic import sector_mesh
from .muenzhaus import masonry, AXIS, SIDES
from .schatz import Z

CENTER = AXIS + Z


def tribunal(c, X, Y, N, roof):
    wall, floor, block = masonry(c, X, Y, N, 'justice')
    for i in range(10):
        wall(422,Z+i-4.5,36,1,0,12,[(9*s,7.43,0,3.6,.49,f'span:{i}:{s}') for s in SIDES],role='tuf')
    floor(422,Z,36,10,12,12.4)
    for s in SIDES:
        wall(422,Z+s*4.5,36,1,12.4,22,[(4*j,1.42,13.6,19,.48,f'jury:{s}:{j}') for j in range(-4,5)])
        for j in range(-4,5):
            x = 422+4*j
            wall(x,Z+s*4.5,.22,.56,13.6,20.46,role='tracery')
            for k in range(2):
                a = x+k*1.4-.7
                block('basalt',a,Z+s*3,1.34,1,12.4,12.94)
                block('framing',a,Z+s*3.46,1.34,.16,12.94,14,verdict=('stall',s,j,k))
                block('pinnacle',a,Z+s*3.35,.31,.08,13.44,13.8)
            wall(x,Z+2*s,4,.28,12.4,13.36,role='dress')
    for j in range(8):
        wall(408+4*j,Z,.6,8,12.4,22,[(0,3.4,12.4,17.8,.5,f'order:{j}')],'z')
    roof(404,440,-CENTER-5,-CENTER+5,13.2,22,hip=.12,overhang=0)

    # Stone partitions carry the two side aisles. A pair of passages flank
    # the central descending stair and reunite on its eastern landing.
    for i in range(22):
        wall(452,Z+i-10.5,24,1,0,1.2,role='crag')
    floor(452,Z,24,22,1.2,1.6)
    floor(452,Z,24,22,12,12.4,[(443,461,Z-1.2,Z+1.2)])
    for i in range(60):
        x,y = 443.15+.3*i,12.4-.18*i
        if i<59:
            wall(x,Z,.3,2.4,1.6,y-.18,axis='z',role='curtain')
        block('stair',x,Z,.3,2.4,y-.18,y,verdict=('step',i))
    for s in SIDES:
        wall(452,Z+s*1.51,18,.62,1.6,12,role='curtain')
        wall(452,Z+s*1.4,18,.4,12.4,13.5,role='dress')
        wall(452,Z+s*10.5,24,1,1.6,30.4,
             [(4*j-10,.44,4,6,.32,f'slit:{s}:{j}') for j in range(6)] +
             [(4*j-10,1.2,12.4 if (s,j)==(1,5) else 15,26,.52,f'high:{s}:{j}') for j in range(6)])
        wall(452,Z+s*5,24,.8,1.6,12,[(4*j-10,1.34,1.6,4.6,.52,f'cell:{s}:{j}') for j in range(6)])
        for j in range(6):
            x = 442+4*j
            # Sliding grille parked to one side of the arched doorway.
            for n in range(6):
                block('press_iron',x-.04-.24*n,Z+s*5,.09,.14,1.6,4.6,verdict=('bar',s,j,n))
            for y in (2,3.7,4.5):
                block('press_iron',x-.65,Z+s*5,1.4,.2,y,y+.1)
            block('basalt',x-.8,Z+s*8,1.2,2.9,1.6,2.1)
            block('dress',x-.8,Z+s*9,1.2,.7,2.1,2.32,verdict=('pillow',s,j))
            if j:
                wall(x-2,Z+s*7.7,.66,4.6,1.6,12,axis='z')
                wall(x-2,Z+s*3.21,.66,2.78,1.6,12,[(0,1,1.6,8,.36,f'pass:{s}:{j}')],'z')
            if (s,j)==(1,5):
                continue
            wall(x,Z+s*10.5,.23,.48,15,27.24,role='tracery')
            wall(x,Z+s*11.6,1,1.2,0,22,role='curtain')
            wall(x,Z+s*11.36,.8,.72,22,27,role='dress')
        wall(452+11.65*s,Z,.7,20,1.6,12,axis='z')
        for j in range(3):
            wall(452,Z+s*(6.4+j),14,.96,12.4,13+.45*j,role='dress')
            for k in range(10):
                block('framing',445.7+1.4*k,Z+s*(6.4+j),1.34,.8,13+.45*j,13.14+.45*j)
    wall(440.5,Z,1,20,12.4,30.4,[(0,1.65,12.4,17,.62,'portal')],'z')
    for j in range(4):
        wall(442+j*7,Z,.86,20,12.4,30.4,[(0,8.5,12.4,20.4,.46,f'great:{j}')],'z',role='tuf')
    roof(440,464,-CENTER-11,-CENTER+11,21.6,37,hip=.28,overhang=0)

    def wedge(role,i,r,R,h,t,tag,rt=None,Rt=None):
        a = i*pi/32-pi/2
        mesh = sector_mesh(464,-CENTER,r,R,a,a+pi/32,h,t,rt,Rt)
        u,v,w = mesh.vertices.T.copy()
        mesh.vertices[:] = list(zip(X(u),Y(v-8.8),N(w)))
        c.mesh(role,mesh,verdict=tag)

    # Concentric radial foundations, judicial bench and meridional conch ribs.
    for i in range(32):
        for j in range(20):
            for k in range(3):
                wedge('crag',i,max(.01,k*3.66),(k+1)*3.66,j*.6,(j+1)*.6,None)
        for k in range(5):
            wedge('dress',i,max(.01,k*2.2),(k+1)*2.2,12,12.4,('bed',i,k))
        for j in range(16):
            wedge('tracery' if i%4==0 else 'hall',i,9.7 if i%4==0 else 10,11,12.4+j*.5,12.9+j*.5,None)
        for j in range(16):
            a,b = j*pi/32,(j+1)*pi/32
            r = 9.7 if i%4==0 else 10
            wedge('tracery' if i%4==0 else ('dress' if j%3 else 'tower'),i,r*cos(a),11*cos(a),
                  20.4+10*sin(a),20.4+10*sin(b),('shell',i,j),max(.01,r*cos(b)),max(.08,11*cos(b)))
        if 4<=i<28:
            for j in range(3):
                for k,(r,R) in enumerate(((5+.42*j,7.3),(7.3,9.6))):
                    wedge('stair',i,r,R,12.4+.18*j,12.58+.18*j,('dais',i,j,k))
            wedge('tower',i,6.6,7.4,12.94,14,('bench',i))
            wedge('pinnacle',i,6.5,7.5,14,14.12,('rim',i))
            wedge('basalt',i,8.25,9.3,12.94,13.5,None)
            wedge('framing',i,9.1,9.3,13.5,15.4-abs(i-15.5)*.1,None)


def mark(p):
    a = p.parameters
    return ('key',a['opening_id']) if a.get('justice') and a.get('keystone') else a.get('verdict')


def schedule():
    yield 'key','portal'
    for name,n in [('order',8),('great',4)]:
        for i in range(n):
            yield 'key',f'{name}:{i}'
    for s in SIDES:
        for i in range(10):
            yield 'key',f'span:{i}:{s}'
        for j in range(-4,5):
            yield 'key',f'jury:{s}:{j}'
            for k in range(2):
                yield 'stall',s,j,k
        for j in range(6):
            for name in ('slit','high','cell','pass'):
                if j or name!='pass':
                    yield 'key',f'{name}:{s}:{j}'
            yield 'pillow',s,j
            for n in range(6):
                yield 'bar',s,j,n
    for i in range(60):
        yield 'step',i
    for i in range(32):
        for k in range(5):
            yield 'bed',i,k
        for j in range(16):
            yield 'shell',i,j
        if 4<=i<28:
            yield 'bench',i
            yield 'rim',i
            for j in range(3):
                for k in range(2):
                    yield 'dais',i,j,k


def intact(parts):
    return Counter(t for p in parts if (t:=mark(p))) == Counter(schedule())


def route():
    for i in range(81):
        yield 402.75+i*.5,CENTER,12.4
    for i in range(60):
        yield 443.15+.3*i,CENTER,12.4-.18*i
    for s in SIDES:
        for i in range(7):
            yield 442.5,CENTER+s*i*.5,12.4
            yield 462,CENTER+s*i*.53,1.6
            yield 465,CENTER+s*i*.5,12.4
        for i in range(46):
            yield 442.5+i*.5,CENTER+3*s,12.4
        for i in range(40):
            yield 462-i*.5,CENTER+3.2*s,1.6
        for j in range(6):
            for i in range(12):
                yield 442.6+j*4,CENTER+s*(3.2+.5*i),1.6
    for i in range(8):
        yield 465+.5*i,CENTER,12.4
    for i in range(3):
        yield 469.21+.42*i,CENTER,12.58+.18*i
