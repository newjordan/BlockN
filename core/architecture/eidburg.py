"""Eidburg: the oath bridge and four storeys of the Eltz regalia keep."""
from collections import Counter
from math import pi, cos, sin
from .historic import sector_mesh
from .muenzhaus import masonry, AXIS, SIDES
from .schatz import Z

D = pi/24
C = 392


def regalia(c,X,Y,N,roof):
    wall,floor,block = masonry(c,X,Y,N,'oath')
    for i in range(60):
        x,y = 326.15+.3*i,1.78+.18*i
        wall(x,Z,.3,3,0,y-.18,axis='z',role='crag')
        block('stair',x,Z,.3,3,y-.18,y,regal=('rise',i))
        for s in SIDES:
            wall(x,Z+s*1.8,.3,.6,0,y+1.1,role='curtain')
    for i in range(12):
        wall(362,Z+i-5.5,36,1,0,12,[(12*j,3,0,8,.6,f'flood:{i}:{j}') for j in (-1,0,1)],role='curtain')
    floor(362,Z,36,12,12,12.4)
    for s in SIDES:
        wall(362+s*17.5,Z,1,12,12.4,24,[(0,1.7,12.4,16,.56,f'gate:{s}')],'z')
        wall(362,Z+s*5.5,34,1,12.4,24,[(4*j,1.42,14,21,.44,f'witness:{s}:{j}') for j in range(-3,4)])
        for j in range(-3,4):
            wall(362+j*4,Z+s*5.5,.24,.56,14,22.45,role='dress')
            for i in range(3):
                x=362+j*4+(i-1)*1.12
                block('basalt',x,Z+3.6*s,1,.94,12.4,12.96)
                block('casement',x,Z+4*s,1,.17,12.96,14.2,regal=('seat',s,j,i))
    # Transverse orders abut the long window walls.
    for j in range(6):
        wall(352+j*4,Z,.68,10,12.4,24,[(0,4.42,12.4,18.8,.53,f'order:{j}')],'z')
    roof(344,380,-AXIS-Z-6,-AXIS-Z+6,15.2,24,hip=.16,overhang=0)
    for i in range(24):
        wall(C,Z+i-11.5,24,1,0,12,[(8*j,3,0,8,.6,f'rock:{i}:{j}') for j in (-1,0,1)],role='crag')

    def stone(role,i,r,R,y,t,tag):
        m=sector_mesh(0,0,r,R,i*D,(i+1)*D,y,t)
        u,v,w=m.vertices.T.copy()
        m.vertices[:]=list(zip(X(C+u),Y(v-8.8),N(-AXIS-Z+w)))
        c.mesh(role,m,regal=tag)

    for k in range(4):
        y=12.4+7.2*k
        t=y+(6.8 if k<3 else 10)
        floor(C,Z,24,24,y-.4,y,[(386,398,Z-6,Z+6)] if k else [])
        for s in SIDES:
            door=[(0,1.64,y,y+3,.54,'keep')] if s<0 and not k else []
            wall(C+s*11.5,Z,1,24,y,t,door+[(0,1.54,y,y+3,.54,f"end:{s}:{k}:{j}") if s==1 and not k and j==1 else (4*j,.68,y+1.6,t-2,.4,f'end:{s}:{k}:{j}') for j in (-2,-1,1,2)],'z')
            for row,r in enumerate((7,11.5)):
                wall(C,Z+s*r,22,1,y,t,[(4*j,1.38 if not row else .6,y+1.5*row,t-2,.46,f'cell:{s}:{k}:{row}:{j}') for j in range(-2,3)])
            for j in range(-2,3):
                x,z=C+4*j,Z+10*s
                block('basalt',x,z,2.6,1.2,y,y+.6)
                for n in range(3):
                    a=x+.8*(n-1)
                    block('casement',a,z,.66,.84,y+.6,y+1.22)
                    block('pinnacle',a,z,.76,.88,y+1.22,y+1.38,regal=('seal',k,s,j,n))
                    block('press_iron',a,z-.43*s,.22,.1,y+.85,y+1.3)
        # The outer ends of the treads are socketed in a continuous C-shaped drum.
        for i in range(40):
            for j in range(12):
                stone('curtain',28+i,5.94,6.45,y-.4+.6*j,y+.2+.6*j,('drum',k,i,j))
        # Eight sectors make a level west landing. The other forty climb one storey.
        for i in range(8):
            if k:
                stone('dress',20+i,3.45,6.24,y-.4,y,('landing',k,i))
            stone('tower',20+i,3.45,3.7,y,y+1,('rail',k,i))
        if k<3:
            for i in range(40):
                h=y+.18*(i+1)
                stone('stair',28+i,3.45,6,h-.36,h,('flight',k,i))
                for j,r in enumerate((3.45,5.76)):
                    stone('tower',28+i,r,r+.24,h,h+1,('guard',k,i,j))
    roof(380,404,-AXIS-Z-12,-AXIS-Z+12,35.2,54,hip=.46,overhang=0)
    # Twin independent sheaves carry a broad cage without twisting its sill.
    for s in SIDES:
        wall(C,Z+s*1.85,.8,.6,12.4,40,role='dress')
    for j in range(3):
        block('press_iron',C,Z+(j-1)*1.4,.36,1.4,39.4,39.76,regal=('shaft',j))
    for s in SIDES:
        for i in range(24):
            m=sector_mesh(0,0,.16 if i%3==0 else 1.23,1.48,i*pi/12,(i+1)*pi/12,-.14,.14)
            u,v,w=m.vertices.T.copy()
            m.vertices[:]=list(zip(X(C+u),Y(30.78+w),N(-AXIS-Z-.8*s-v)))
            c.mesh('framing',m,regal=('wheel',s,i))
        for side,b in [(-1,22.2),(1,33.8)]:
            for i in range(8):
                d=(39.58-b)/8
                block('pinnacle',C+1.48*side,Z+.8*s,.1,.1,b+d*i,b+d*(i+1),regal=('rope',s,side,i))
        for i in range(7):
            block('press_iron',C-2.38+.3*i,Z+.8*s,.08,.08,19.8,22,regal=('bar',s,i))
    for i in range(2):
        block('framing',C-1.48,Z,2,1.8,19.6+i*2.4,19.8+i*2.4,regal=('cage',i))
    block('pinnacle',C-1.48,Z,1,.9,19.8,20.6,regal=('jewel',))
    for i in range(12):
        block('basalt',C+1.48,Z,1,1.8,33.6-.2*i,33.8-.2*i,regal=('ballast',i))


def mark(p):
    a=p.parameters
    return ('key',a['opening_id']) if a.get('oath') and a.get('keystone') else a.get('regal')


def schedule():
    from itertools import product
    for name,n in [('rock',24),('flood',12)]:
        for i,j in product(range(n),range(-1,2)):
            yield 'key',f'{name}:{i}:{j}'
    yield 'key','keep'
    for i in range(6):
        yield 'key',f'order:{i}'
    for s in SIDES:
        yield 'key',f'gate:{s}'
        for j in range(-3,4):
            yield 'key',f'witness:{s}:{j}'
        for k in range(4):
            for j in (-2,-1,1,2):
                yield 'key',f'end:{s}:{k}:{j}'
            for row,j in product(range(2),range(-2,3)):
                yield 'key',f'cell:{s}:{k}:{row}:{j}'
    for name,axes in [('rise',(60,)),('seat',(SIDES,range(-3,4),3)),('seal',(4,SIDES,range(-2,3),3)),
                      ('drum',(4,40,12)),('landing',(range(1,4),8)),('rail',(4,8)),('flight',(3,40)),('guard',(3,40,2)),
                      ('shaft',(3,)),('wheel',(SIDES,24)),('rope',(SIDES,SIDES,8)),('bar',(SIDES,7)),
                      ('cage',(2,)),('jewel',()),('ballast',(12,))]:
        for indices in product(*(range(a) if isinstance(a,int) else a for a in axes)):
            yield (name,*indices)


def intact(parts):
    return Counter(t for p in parts if (t:=mark(p)))==Counter(schedule())


def route():
    z=AXIS+Z
    for i in range(60):
        yield 326.15+.3*i,z,1.78+.18*i
    for i in range(86):
        yield 344.25+.5*i,z,12.4
    for k in range(4):
        y=12.4+k*7.2
        for i in range(8):
            a=(20.5+i)*D
            yield C+4.7*cos(a),z-4.7*sin(a),y
        for s in SIDES:
            for i in range(18):
                yield 384,z+s*.5*i,y
            for i in range(33):
                yield 384+i*.5,z+8.5*s,y
        for i in range(7):
            yield 384+.5*i,z,y
        if k<3:
            for i in range(40):
                a=(28.5+i)*D
                for r in (4,4.7,5.4):
                    yield C+r*cos(a),z-r*sin(a),y+.18*(i+1)
