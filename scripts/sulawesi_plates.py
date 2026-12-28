"""python -m scripts.sulawesi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sulawesi import members, lift
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='56775f',bamboo='bc8842',straw='d3a762',binding='815028',crest='492420',
                  red='cb3821',ochre='ffb72c',black='362526',ivory='ffe4ab',mast='99361c',
                  fork='a85829',tongue='409687',upper='ee4620',lower='ffbf24',screen='b34725')
    path = OUT/'sulawesi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.85,.64,-1],[0,11,0],187,None),
             ('interior',[.24,.39,-1],[0,9,0],30,(2,-5)),
             ('section',[1,0,0],[0,15,0],47,None),
             ('joinery',[1,.75,-.78],[0,lift(16.5)+.23,16.5],7.2,None)]
    x,y,z = tri.mean(1).T
    central = (abs(x)<33)&(abs(z)<14)&(roles!='court')
    # Undo the transverse council house placement for the detail views.
    def filters(i):
        if i==0:
            return np.ones(len(tri),bool)
        if i==1:
            tri[central] = tri[central][:,:,[2,1,0]]*[1,1,-1]/1.6
        u,v,w = tri.mean(1).T
        if i==1:
            return central&(w<11)&(v<19)&~np.isin(roles,['straw','binding','bamboo','rib'])
        if i==2:
            return central&(u<.32)
        keep = central&(w>15)&np.isin(roles,['fork','upper','lower','tongue'])
        tri[keep&(roles=='tongue'),:,1] += 1.45
        tri[keep&(roles=='upper'),:,0] += 2.2
        tri[keep&(roles=='lower'),:,0] -= 2.2
        return keep
    compare('sulawesi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
