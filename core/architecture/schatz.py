"""Schatzhaus: three treasuries around an open hoist at the Eltz mews."""
from collections import Counter
from math import pi
from .historic import sector_mesh
from .muenzhaus import AXIS, SIDES, masonry

Z = -7


def treasury(c,X,Y,N,roof):
    wall,floor,block = masonry(c,X,Y,N,'treasury')
    for i in range(6):
        wall(144,Z+i-2.5,20,1,0,12,[(5*s,3.85,0,7.2,.65,f'toll:{i}:{s}') for s in SIDES],role='curtain')
    floor(144,Z,20,6,12,12.4)
    for s in SIDES:
        wall(144,Z+2.7*s,20,.6,12.4,13.6,role='dress')
        for x in range(135,154,2):
            if abs(x-144)>2:
                wall(x,Z+2.7*s,1,.6,13.6,14.4,role='tower')
        wall(144,Z+2.7*s,4,.6,13.6,21,[(0,.27,14.2,16,.35,f'slit:{s}')])
        wall(144+1.6*s,Z,.8,4.8,12.4,21,[(0,1.46,12.4,16,.58,f'guard:{s}')],'z')
    floor(144,Z,4,6,21,21.4)
    roof(142,146,-AXIS-Z-3,-AXIS-Z+3,12.6,19,axis='z',hip=.3,overhang=0)
    for i in range(20):
        wall(166,Z+i-9.5,24,1,0,12,[(8*j,3,0,7.8,.54,f'vault:{i}:{j}') for j in (-1,0,1)],role='crag')
    for k in range(3):
        y=12.4+6*k
        top=y+(5.6 if k<2 else 9)
        holes=[]
        if k:
            z=Z+8*(2*k-3)
            holes=[(160.56,171.44,z-1,z+1),(163,169,Z-2,Z+2)]
            for i in range(34):
                x,t=166+(3-2*k)*(.32*i-5.28),y-6+6*(i+1)/35
                block('stair',x,z,.32,2,t-6/35,t,hoist=('step',k,i))
            for s in SIDES:
                wall(166,z+1.2*s,10.88,.4,y-6,y-.4,role='curtain')
                wall(166,z+1.2*s,10.88,.4,y,y+1,role='dress')
        floor(166,Z,24,20,y-.4,y,holes)
        for s in SIDES:
            door=[(0,1.55,y,y+3,.5,'entry')] if not k and s<0 else ([(0,1.55,y,y+3,.5,'armoury_exit')] if not k else [])
            wall(166+11.5*s,Z,1,20,y,top,door+[(j*4,.72,y+1.5,y+3,.4,f'end:{s}:{k}:{j}') for j in (-2,-1,1,2)],'z')
            for row,d in enumerate((5,9.5)):
                openings=[]
                for j in range(6):
                    r=1.4 if not row or k==2 else .45
                    sill=y if not row else y+1.45
                    openings.append((4*j-10,r,sill,y+3+k//2*2,.44,f'audit:{k}:{s}:{row}:{j}'))
                    if k==2:
                        wall(156+j*4,Z+s*d,.2,.48,y+1.45,y+6,role='dress')
                        block('dress',156+j*4,Z+s*d,.2,.48,y+6,y+6.5,hoist=('mullion',row,s,j))
                        if row or j not in (0,5):
                            wall(156+j*4,Z+s*d,2.8,.48,y+1.25,y+1.45,role='dress')
                        else:
                            wall(156+j*4,Z+s*d,.2,.48,y,y+1.45,role='dress')
                wall(166,Z+d*s,24,1,y,top,openings)
            # Banded coffers face the hoist across the delivery aisle.
            for j in range(8):
                x,z=158.3+2.2*j,Z+s*3.82
                for layer in range(2):
                    for offset in SIDES:
                        block('casement',x,z+.275*offset,2,.55,y+.5*layer,y+.5*(layer+1))
                block('framing',x,z,2.12,1.2,y+1,y+1.15,hoist=('lid',k,s,j))
                for side in SIDES:
                    block('pinnacle',x+.7*side,z,.1,1.22,y,y+1.18)
    roof(154,178,-AXIS-Z-10,-AXIS-Z+10,24.6,39,hip=.26,overhang=0)
    # Journal piers carry a spoked sheave in the vertical plane. Opposite
    # tangents suspend the receiving cage and a stack of ballast plates.
    for s in SIDES:
        wall(166,Z+2.3*s,.8,.6,12.4,31.4,role='dress')
    block('casement',166,Z,.42,5.2,30.6,31,hoist='axle')
    for j in range(32):
        a=j*pi/16
        for r,R,b,t,kind in [(1.45,1.7,a,a+pi/16,'rim')]+([(.18,1.45,a-.07,a+.07,'spoke')] if not j%4 else []):
            mesh=sector_mesh(0,0,r,R,b,t,-.18,.18)
            u,v,w=mesh.vertices.T.copy()
            mesh.vertices[:]=list(zip(X(166+u),Y(22+w),N(-AXIS-Z-v)))
            c.mesh('framing',mesh,hoist=(kind,j))
    for s,bottom in [(-1,15.1),(1,24.4)]:
        x=166+1.7*s
        for i in range(8):
            h=(30.8-bottom)/8
            block('pinnacle',x,Z,.1,.1,bottom+i*h,bottom+(i+1)*h,hoist=('chain',s,i))
        for i in range(2 if s<0 else 0):
            block('framing',x,Z,2,2, bottom-.18-i*2.3,bottom-i*2.3,hoist=('deck',i))
        if s>0:
            for i in range(10):
                block('dress',x,Z,1.25,1.5,bottom-.22*(i+1),bottom-.22*i,hoist=('weight',i))
        else:
            for side in SIDES:
                for i in range(7):
                    block('casement',x+.9*side,Z+.3*i-.9,.09,.09,12.62,14.92,hoist=('bar',side,i))


def mark(p):
    a=p.parameters
    return ('key',a['opening_id']) if a.get('treasury') and a.get('keystone') else a.get('hoist')


def intact(parts):
    keys=['entry','armoury_exit']+[f'vault:{i}:{j}' for i in range(20) for j in (-1,0,1)]
    expected=Counter(['axle'])
    for s in SIDES:
        keys.extend([f'slit:{s}',f'guard:{s}']+[f'toll:{i}:{s}' for i in range(6)])
        for k in range(3):
            keys.extend(f'end:{s}:{k}:{j}' for j in (-2,-1,1,2))
            keys.extend(f'audit:{k}:{s}:{r}:{j}' for r in range(2) for j in range(6))
            expected.update(('lid',k,s,i) for i in range(8))
        expected.update(('mullion',r,s,i) for r in range(2) for i in range(6))
        expected.update(('bar',s,i) for i in range(7))
        expected.update(('chain',s,i) for i in range(8))
    expected.update(('step',k,i) for k in (1,2) for i in range(34))
    expected.update(('key',key) for key in keys)
    for kind,n in [('deck',2),('weight',10),('rim',32),('spoke',8)]:
        expected.update((kind,i*4 if kind=="spoke" else i) for i in range(n))
    return Counter(t for p in parts if (t:=mark(p)))==expected


def route():
    z=AXIS+Z
    for i in range(60):
        yield 133.5+.5*i,z,12.4
    for k in range(3):
        y=12.4+6*k
        for s in SIDES:
            for i in range(39):
                yield 156.5+.5*i,z+s*2.75,y
                yield 166+s*9.5,z-8+16*i/38,y
        if k<2:
            s=2*k-1
            for i in range(9):
                for side in SIDES:
                    yield 166+side*(9.5-.47*i),z+s*8,y+(6 if side==-s else 0)
            for i in range(34):
                yield 166-s*(.32*i-5.28),z+s*8,y+6*(i+1)/35
