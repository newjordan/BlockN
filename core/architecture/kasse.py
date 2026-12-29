"""Dreikasse: suspended audit walk, three counting courts and common vault."""
from collections import Counter
from math import cos, sin, pi
from .historic import hull, sector_mesh
from .lanzen import START, D
from .muenzhaus import AXIS, SIDES, masonry

LINE = START + 46
Z = LINE - AXIS


def accounts(c, X, Y, N, roof):
    wall, floor, block = masonry(c, X, Y, N, 'kasse')
    for k in range(3):
        x,s,n = 500+36*k, (-1)**k, 10+5*k
        # Paired polygonal chains; each cross bearer is hung at both ends.
        for i in range(20):
            a = x-28+i
            for j in SIDES:
                b = Z+2*j
                def height(t):
                    return 26+.068*(t-10)**2
                pts = [(X(a+u),Y(height(i+u)+v*.13-8.8),N(-AXIS-b+w*.12))
                       for u in (0,1) for v in SIDES for w in SIDES]
                c.mesh('press_iron',hull(pts),audit=('chain',k,j,i))
                for q in range(4):
                    h = (height(i)-22.6)/4
                    block('press_iron',a,b,.14,.14,22.6+q*h,22.6+(q+1)*h,audit=('rod',k,j,i,q))
                block('framing',a,Z+j*1.1,.3,2.2,22.46,22.86,audit=('bearer',k,j,i))
                block('dress',a+.5,Z+j,1,2,22.86,23.2,audit=('deck',k,j,i))
                block('pinnacle',a+.5,b,1,.2,24.24,24.42)
                for t in range(1,4):
                    block('press_iron',a+.25*t,b,.06,.08,23.2,24.24)
        # Rock shelves recede in five-riser increments. The transverse
        # tunnel leaves an open gorge beneath each family table.
        end = 19+4*k
        low = 23.2-.18*n
        mid = Z+s*(end-5)/2
        for i in range(end+5):
            b = Z+s*(i-4.5)
            wall(x,b,16,1,0,low-.4,[(0,5.4,0,8,.48,f'foot:{k}:{i}')],role='tuf')
            if i<9:
                wall(x,b,16,1,low-.4,22.8,role='crag')
        floor(x,Z-.5*s,16,9,22.8,23.2)
        floor(x,Z+s*(end+4)/2,16,end-4,low-.4,low)
        for i in range(n):
            b,h = Z+s*(4.16+.32*i),23.2-.18*i
            if i+1<n:
                wall(x,b,4,.32,low,h-.18,role='dress')
            for j in SIDES:
                block('stair',x+j,b,2,.32,h-.18,h,audit=('step',k,i,j))
        for j in SIDES:
            wall(x+7.5*j,Z-.5*s,1,9,23.2,34,[(0,1.88,23.2,28,.56,f'entry:{k}:{j}')],'z')
            wall(x+7.5*j,Z+s*(end+2)/2,1,end-4,low,34,
                 [(4*t,1.26,24,30,.53,f'side:{k}:{j}:{t}') for t in range(-1-k//2,2+k//2)],'z')
            wall(x+4.5*j,Z+s*4.5,5,1,low,24.3,role='dress')
            for i in range(3+k):
                b = Z+s*(10+3*i)
                for a in SIDES:
                    wall(x+4*j,b+a*.81,2,.32,low,low+.92,role='tower')
                block('basalt',x+4*j,b,2,2.4,low+.92,low+1.1,audit=('table',k,j,i))
                for q in range(6):
                    for r in range(1+(q+i*2)%6):
                        block('pinnacle',x+j*(3.36+.25*q),b,.18,.18,low+1.1+.07*r,low+1.17+.07*r)
            for i in range(end+3):
                # Half-width springing pilasters beneath the barrel edges.
                block('dress',x+6.88*j,Z+s*(i-3.5),.24,1,33.6,34)
        for i,(b,h) in enumerate(((-4.5,23.2),(end-.5,low))):
            wall(x,Z+s*b,14,1,h,34,[(4*t,1.32,24,30,.5,f'end:{k}:{i}:{t}') for t in (-1,0,1)])
        for i in range(end+5):
            wall(x,Z+s*(i-4.5),16,1,34,41.5,[(0,6.72,34,34.1,.6,f'vault:{k}:{i}')])
        roof(x-8,x+8,-AXIS-mid-(end+5)/2,-AXIS-mid+(end+5)/2,32.7,45+k*3,axis='z',hip=.22,overhang=0)

    # West-facing landings: each forty-tread turn loses exactly one storey.
    def wedge(i,r,R,y,h,tag):
        m = sector_mesh(590,-LINE,r,R,i*D,(i+1)*D,y,h)
        a,b,d = m.vertices.T.copy()
        m.vertices[:] = list(zip(X(a),Y(b-8.8),N(d)))
        c.mesh('stair',m,audit=tag)

    for i in range(20):
        wall(590,Z+i-9.5,20,1,0,1.2,role='crag')
    for k in range(4):
        y = 23.2-7.2*k
        floor(590,Z,20,20,y-.4,y,[(584.4,595.6,Z-5.6,Z+5.6)] if k<3 else [])
        for j in SIDES:
            wall(590,Z+9.5*j,20,1,y,y+6.8,[(4*i,.56,y+1,y+4,.42,f'slit:{k}:{j}:{i}') for i in range(-2,3)])
            opening = [(0,1.8,y,y+4,.5,f'strong:{j}')] if not k else []
            wall(590+9.5*j,Z,1,18,y,y+6.8,opening,'z')
            for i in range(7):
                a,b = 582.8+2.4*i,Z+7.6*j
                block('basalt',a,b,2,1.6,y,y+1.36,audit=('coffer',k,j,i))
                floor(a,b,2,1.6,y+1.36,y+1.6)
                for t in SIDES:
                    block('pinnacle',a+.65*t,b,.14,1.68,y+1.6,y+1.66)
                    for side in SIDES:
                        block('pinnacle',a+.65*t,b+.82*side,.14,.04,y,y+1.6)
        for i in range(48):
            for q in range(12):
                wedge(i,.01,2,y+.6*q,y+.6*(q+1),('core',k,i,q))
        if k==3:
            break
        for i in range(20,68):
            h = y-.18*max(0,i-27)
            wedge(i,1.97,3.4,h-.36,h,('inner',k,i))
            wedge(i,3.4,5.63,h-.36,h,('turn',k,i))
            if i>=28:
                wedge(i,5.22,5.6,h,h+1,('rail',k,i))
    roof(580,600,-LINE-10,-LINE+10,21.2,54,hip=.49,overhang=0)


def mark(p):
    a = p.parameters
    return ('key',a['opening_id']) if a.get('kasse') and a.get('keystone') else a.get('audit')


def intact(parts):
    tags = Counter(t for p in parts if (t:=mark(p)))
    return len(tags)==3978 and all(v==1 for v in tags.values())


def route():
    for i in range(238):
        yield 468+.5*i,LINE,23.2
    for k in range(3):
        x,s,n = 500+36*k,(-1)**k,10+5*k
        for i in range(8):
            yield x,LINE+s*.5*i,23.2
        for i in range(n):
            for j in SIDES:
                yield x+j,LINE+s*(4.16+.32*i),23.2-.18*i
        for i in range(20+4*k):
            yield x,LINE+s*(4.2+.32*n+.5*i),23.2-.18*n
        for i in range(20,68):
            a = (i+.5)*D
            for r in (2.6,3.6,4.6):
                yield 590+r*cos(a),LINE-r*sin(a),23.2-7.2*k-.18*max(0,i-27)
    for i in range(26):
        yield 583,LINE-6.25+.5*i,1.6
