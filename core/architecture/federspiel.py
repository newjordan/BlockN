"""Federspiel: the hawking court beyond the Eltz wine house."""
from collections import Counter
from math import cos, sin, pi
from .historic import sector_mesh
from .muenzhaus import AXIS, SIDES, masonry

TURN = pi/16
CENTER = 136.4


def flight(c,X,Y,N,roof):
    wall,floor,block = masonry(c,X,Y,N,'mews')
    for i in range(6):
        wall(97,i-2.5,24,1,0,12,[(6*j,4.8,0,5,.56,f'hawk:{i}:{j}') for j in SIDES],role='curtain')
    floor(97,0,24,6,12,12.4)
    for s in SIDES:
        wall(97,2.7*s,24,.6,12.4,13.5,role='dress')
        for i in range(12):
            wall(86+2*i,2.7*s,1,.6,13.5,14.25,role='tower')
    # Three transverse wind tunnels below the flight lawn.
    for i in range(36):
        wall(121.5,i-17.5,25,1,0,12,[(8*j,3.25,0,7.6,.65,f'wind:{i}:{j}')
                                        for j in (-1,0,1)],role='crag')
    floor(121.5,0,25,36,12,12.4)
    for s in SIDES:
        for j in range(7):
            wall(121.5,s*(11.5+j),25,1,12.4,17.2,role='curtain')
        floor(121.5,14.5*s,25,7,17.2,17.6)
        for i in range(27):
            t=12.4+5.2*(i+1)/28
            if i:
                wall(111.5,s*(3.05+.3*i),3,.3,12.4,t-5.2/28,role='dress')
            block('stair',111.5,s*(3.05+.3*i),3,.3,t-5.2/28,t,falcon=('step',s,i))
        for x in (109.5,113.5):
            for i in range(9):
                wall(x,s*(3.35+.9*i),.8,.9,12.4,14+i*.56,role='dress')
        for k in range(2):
            y,z = 12.4+k*5.2,5+k*6
            top = y+4.8+2*k
            wall(124,s*z,20,.8,y,top,[(4*j-8,1.53,y,y+2.55+k,.43,f'eyrie:{s}:{k}:{j}')
                                      for j in range(5)])
            for j in range(5):
                x = 116+4*j
                # Comb partitions leave an uninterrupted inner keeper's walk.
                for edge in ([x-2,x+2] if not j else [x+2]):
                    wall(edge,s*(z+4.5),.46,3,y,top,axis='z')
                for side in SIDES:
                    block('dress',x+side*.83,s*(z+4.45),.42,.58,y,y+1.15)
                block('casement',x,s*(z+4.45),2.45,.24,y+1.15,y+1.36,falcon=('perch',s,k,j))
                for bar in range(-3,4):
                    block('framing',x+bar*.36,s*(z+5.85),.07,.12,y+1.55,y+3.7+k)
                block('casement',x,s*(z+5.85),3.6,.25,y+1.4,y+1.55)
                block('casement',x,s*(z+5.85),3.6,.25,y+3.7+k,y+3.85+k)
            if k:
                wall(124,s*17.5,20,1,y,top,[(4*j-8,1.32,y+1.55,y+3.8,.44,f'light:{s}:{j}') for j in range(5)])
                roof(113.75,134.25,-AXIS-s*14.5-3.75,-AXIS-s*14.5+3.75,top-8.8,top-1,hip=.17)
            else:
                floor(124,s*7.8,20,6.4,top,top+.4)
                wall(124,s*5,20,.8,top+.4,top+1.45,role='dress')

    def stone(role,r,R,a,b,y,t,tag=None,end=None):
        mesh=sector_mesh(CENTER,-AXIS,r,R,a,b,y,t,*(end or (None,None)))
        x,h,n=mesh.vertices.T.copy()
        mesh.vertices[:]=list(zip(X(x),Y(h-8.8),N(n)))
        c.mesh(role,mesh,falcon=tag)

    # Open drum, rising through two and a half revolutions to a lure balcony.
    for j in range(32):
        a = j*TURN
        for i in range(16):
            stone('tower',.01,2.4,a,a+TURN,i*.75,(i+1)*.75)
        for i in range(25):
            stone('dress',.01,.84,a,a+TURN,12+i*.8,12.8+i*.8)
        stone('cornice',.01,1.6,a,a+TURN,32,32.6)
        stone('cornice',1.6,3.3,a,a+TURN,32,32.6,('cap',j))
        for i in range(16):
            r,R=3.4-.2*i,3.2-.2*i
            stone('spire',r-.13,r,a,a+TURN,32.6+i*.775,32.6+(i+1)*.775,end=(max(.01,R-.13),R))
        for i in range(6):
            if (j in (14,15,16,17) and not i) or (j in (0,1,30,31) and i==5):
                continue
            y=12+i*3.33
            stone('dress',2.4,2.88,a,a+TURN,y,y+.48)
            if j%4==2:
                stone('tower',2.4,2.85,a,a+TURN,y+.48,y+3.33)
    for i in range(81):
        a,y=pi+i*TURN,12.4+i*.19
        stone('stair',.82,2.4,a-TURN/2,a+TURN/2,y-.4,y,('vice',i))
    for i in range(5):
        wall(141.4,i-2,5,1,0,27.2,[(0,1.6,0,22,.5,f'lure:{i}')],role='tower')
    floor(141.35,0,5.1,5,27.2,27.6)
    for s in SIDES:
        wall(141.4,s*2.25,5,.5,27.6,28.7,role='dress')
    wall(143.65,0,.5,4,27.6,28.7,axis='z',role='dress')
    block('casement',143,1.5,.2,.2,27.6,32)
    block('casement',144,1.5,2.2,.2,31.8,32)
    block('pinnacle',145,1.5,.06,.06,29.8,31.8)
    block('framing',145,1.5,.36,.95,29.45,29.8,falcon='lure')


def mark(p):
    a=p.parameters
    return ("key",a["opening_id"]) if a.get("mews") and a.get("keystone") else a.get("falcon")


def intact(parts):
    keys=[f'hawk:{i}:{j}' for i in range(6) for j in SIDES]+[f'lure:{i}' for i in range(5)]
    keys += [f'wind:{i}:{j}' for i in range(36) for j in (-1,0,1)]
    expected=Counter(['lure'])
    for s in SIDES:
        keys.extend(f'light:{s}:{j}' for j in range(5))
        keys.extend(f'eyrie:{s}:{k}:{j}' for k in range(2) for j in range(5))
        expected.update(('perch',s,k,j) for k in range(2) for j in range(5))
        expected.update(('step',s,i) for i in range(27))
    expected.update(('key',key) for key in keys)
    expected.update(('vice',i) for i in range(81))
    expected.update(('cap',i) for i in range(32))
    return Counter(t for p in parts if (t:=mark(p)))==expected


def route():
    for i in range(102):
        yield 83.25+.5*i,AXIS,12.4
    for s in SIDES:
        for i in range(6):
            yield 111.5,AXIS+s*(.25+.45*i),12.4
        for i in range(27):
            yield 111.5,AXIS+s*(3.05+.3*i),12.4+5.2*(i+1)/28
        for k in range(2):
            y=12.4+k*5.2
            for i in range(46):
                yield 111.5+.46*i,AXIS+s*(1+k*11.5),y
            for j in range(5):
                for i in range(19-11*k):
                    yield 116+4*j,AXIS+s*(1+k*11.5+.4*i),y
    for i in range(81):
        a=pi+i*TURN
        for r in (1.25,1.65,2.15):
            yield CENTER+r*cos(a),AXIS-r*sin(a),12.4+i*.19
    for i in range(10):
        yield 138.85+.45*i,AXIS,27.6
