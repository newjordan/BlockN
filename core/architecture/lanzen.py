"""Lanzenstein: shield stair, murder galleries and helical lance armoury."""
from collections import Counter
from math import cos, sin, pi
from .historic import sector_mesh
from .muenzhaus import AXIS, SIDES, masonry
from .gericht import CENTER

X0, START, D = 462, CENTER+11, pi/24


def armoury(c, X, Y, N, roof):
    wall, floor, block = masonry(c, X, Y, N, 'lanzen')
    z = START-AXIS
    for k in range(6):
        h, a = 12.4-1.8*k, z+4*k
        for j in range(10):
            y, b = h-.18*j, a+.16+.32*j
            wall(X0,b,6,.32,0,y-.2,role='crag')
            for i in range(3):
                block('stair',460+2*i,b,2,.32,y-.2,y,arms=('step',k,j,i))
        wall(X0,a+3.6,6,.8,0,h-2,role='crag')
        floor(X0,a+3.6,6,.8,h-2,h-1.8)
        for s in SIDES:
            wall(X0+s*3.5,a+2,1,4,0,21,[(0,1.33,h+1,h+5,.51,f'light:{k}:{s}')],'z')
            # Tapered heraldic field below the cross and central boss.
            x = X0+s*2.8
            wall(x,a+2,.4,.36,h-.9,21,axis='z',role='dress')
            for j in range(8):
                w = min(1.58,.32+.34*j)
                block('casement' if k%2 else 'tower',x-s*.28,a+2,.16,w,h+.4+.28*j,h+.68+.28*j,
                      arms=('shield',k,s,j))
            block('pinnacle',x-s*.4,a+2,.08,.18,h+.4,h+2.64)
            block('pinnacle',x-s*.4,a+2,.08,1.8,h+1.7,h+1.88)
            block('press_iron',x-s*.5,a+2,.16,.42,h+1.58,h+2)
        wall(X0,a+3.6,6,.58,h-1.8,21,[(0,2.44,h-1.8,16,.5,f'order:{k}')])
    roof(458,466,-START-24,-START,12.2,19,axis='z',hip=.12,overhang=0)

    # Each side has ten open drop slots between stepped consoles.
    g = z+30
    for j in range(12):
        wall(X0,g+j-5.5,16,1,0,1.2,role='crag')
    floor(X0,g,16,12,1.2,1.6)
    for s in SIDES:
        wall(X0,g+s*5.5,16,1,1.6,18,[(0,2.4,1.6,7,.5,f'gate:{s}')])
        wall(X0+s*7.5,g,1,10,1.6,18,[(3*j,.52,4,12,.44,f'loop:{s}:{j}') for j in (-1,0,1)],'z')
        for j in range(11):
            for i in range(4):
                d = .5+i*.42
                block('dress',X0+s*(8+d/2),g-5+j,d,.46,16.4+.5*i,16.9+.5*i,arms=('console',s,j,i))
            wall(X0+s*9.5,g-5+j,.6,1,18.4,19.2,axis='z',role='tower')
            if not j%2:
                wall(X0+s*9.5,g-5+j,.6,1,19.2,20.6,axis='z',role='curtain')
        for i in range(6):
            wall(X0+s*(2.5+i),g,1,10,1.6,18,[(0,3.8,1.6,10,.46,f'guard:{s}:{i}')],'z',role='tuf')
    for j in range(10):
        wall(X0,g+j-4.5,4,1,10,18,[(0,1.6,10,11,.36,f'vault:{j}')])
    floor(X0,g,16,12,18,18.4)
    for s in SIDES:
        wall(X0,g+s*5.6,16,.8,18.4,19.6,role='dress')
        for j in range(8):
            wall(455+2*j,g+s*5.6,1,.8,19.6,21,role='tower')

    t = z+46
    def sector(role,i,r,R,y,top,tag=None):
        m = sector_mesh(X0,-AXIS-t,r,R,i*D,(i+1)*D,y,top)
        u,v,w = m.vertices.T.copy()
        m.vertices[:] = list(zip(X(u),Y(v-8.8),N(w)))
        c.mesh(role,m,arms=tag)

    for j in range(20):
        wall(X0,t+j-9.5,20,1,0,1.2,role='crag')
    for k in range(4):
        y = 1.6+k*7.2
        floor(X0,t,20,20,y-.4,y,[(456.4,467.6,t-5.6,t+5.6)] if k else [])
        for s in SIDES:
            for axis in ('x','z'):
                across = axis=='x'
                holes = [(4*j,1.12,y+1,y+4.64,.48,f'{axis}:{k}:{s}:{j}') for j in range(-2,3)]
                if not across and s>0 and k==3:
                    holes[2] = (0,1.8,y,y+4,.46,"audit")
                if across and s<0 and not k:
                    holes[2] = (0,1.8,y,y+4,.58,'door')
                wall(X0 if across else X0+s*9.5,t+s*9.5 if across else t,
                     20 if across else 1,1 if across else 18,y,y+6.8,holes,axis)
        for i in range(48):
            for j in range(12):
                sector('tower',i,.02,2,y+.6*j,y+.6*(j+1))
            if k and 8<=i<16:
                sector('dress',i,2,5.62,y-.4,y,('rest',k,i))
        if k==3:
            break
        for i in range(40):
            h = y+.18*(i+1)
            sector('stair',16+i,1.94,5.6,h-.36,h,('rise',k,i))
            sector('dress',16+i,4.8,5.6,h,h+.54,('socket',k,i))
            a = (16.5+i)*D
            x,b = X0+5.2*cos(a),t-5.2*sin(a)
            block('framing',x,b,.12,.12,h+.54,h+4.54,arms=('shaft',k,i))
            for j in range(4):
                d = .34-.08*j
                block('pinnacle' if i%5==0 else 'press_iron',x,b,d,d,h+4.54+.16*j,h+4.7+.16*j,
                      arms=('blade',k,i,j))
    roof(452,472,-START-56,-START-36,21.2,46,hip=.49,overhang=0)


def mark(p):
    a = p.parameters
    return ('key',a['opening_id']) if a.get('lanzen') and a.get('keystone') else a.get('arms')


def intact(parts):
    from itertools import product
    tags = Counter(t for p in parts if (t:=mark(p)))
    keys = [t for t in tags if t[0]=='key']
    if len(keys)!=128:
        return False
    expected = Counter(keys)
    for name,axes in [('step',(6,10,3)),('shield',(6,SIDES,8)),('console',(SIDES,11,4)),
                      ('rest',(range(1,4),range(8,16))),('rise',(3,40)),('socket',(3,40)),
                      ('shaft',(3,40)),('blade',(3,40,4))]:
        expected.update((name,*ids) for ids in product(*(range(a) if isinstance(a,int) else a for a in axes)))
    return tags==expected


def route():
    for i in range(10):
        yield X0,START-5+.5*i,12.4
    for k in range(6):
        for j in range(10):
            yield X0,START+4*k+.16+.32*j,12.4-1.8*k-.18*j
        for b in (3.4,3.8):
            yield X0,START+4*k+b,10.6-1.8*k
    for i in range(34):
        yield X0,START+24.25+.5*i,1.6
    for k in range(3):
        for i in range(48):
            a = (8.5+i)*D
            for r in (2.6,3.5,4.4):
                yield X0+r*cos(a),START+46-r*sin(a),1.6+7.2*k+.18*max(0,i-7)
