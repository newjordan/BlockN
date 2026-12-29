"""python -m scripts.mamasa_langi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mamasa_langi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='bc351e',gold='ffb730',ivory='ffe4aa',coal='32212a',grass='798350',
                  bamboo='9b612d',honey='c88436',rib='edb55f',ridge='472719',wall='cd672b',
                  uru='b14e2a',spine='e99742',wedge='19cebe',path='b4a37b',rafter='de7734')
    name = 'mamasa_langi'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.34,.78,-1],[0,10,0],150,None),
             ('interior',[.48,.27,-1],[0,8,50],18,None),
             ('section',[1,0,0],[0,14,50],38,None),
             ('joinery',[.55,.48,-1],[0,15.4,50],5.9,None)]

    def filters(i):
        if i==3:
            mask = np.isin(r,['uru','spine','wedge'])&(abs(x)<1)&(abs(tri[:,:,2]-50).max(1)<1.51)&(abs(z-50)<1.49)
            ends = (r=="spine")&(abs(x)<1)&(abs(abs(z-50)-1.5)<1e-5)
            normals = np.cross(tri[ends,1]-tri[ends,0],tri[ends,2]-tri[ends,0])
            mask[ends] = normals[:,2]*(z[ends]-50)>0
            tri[r=='spine',:,1] += 1.4
            tri[r=='wedge',:,0] += 2
            return mask
        if i==2:
            return (abs(x)<7.9)&(z>33)&(x<.3)&(r!='grass')
        if i==1:
            return (x<4.9)&(x>-8)&(z>44)&(z<61)&(~np.isin(r,['grass','pad','red','gold','ivory','coal','bamboo','rib','honey']))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
