"""python -m scripts.saimaa_aalto_plates [--reload]"""
import sys
import numpy as np
from core.architecture.saimaa_aalto import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lake='416881',jade='258579',pine='255661',gold='ffb332',ash='ffc933',rowan='bf3726',heel='cb7432',ray='ffca71',spring='ae4226',bow='874321',pipe='daab58',tier='97583a',seat='ffcb79',back='902a25',apron='c18a58')
    name = 'saimaa_aalto'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[1,.63,-.57],[32,10,0],112,None),
             ('interior',[.39,.31,-1],[14,16,0],40,None),
             ('section',[0,0,-1],[35,15,0],80,None),
             ('joinery',[.58,.39,-1],[1.5,6.9,0],10,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,['heel','sill','ash','rowan'])&(abs(tri[:,:,2]).max(1)<=np.where(np.isin(r,["ash","rowan"]),1.181,.821))
            keep &= ~np.isin(r,["ash","rowan"]) | (np.ptp(tri[:,:,2],axis=1)>2) | (abs(z)>1.17)
            tri[r=='ash',:,2] -= 2
            tri[r=="rowan",:] += [2,0,2]
            tri[r=='heel',:,1] += 1.5
            return keep
        if i==1:
            return (z>-.8)&(x<31)&(r!='lake')
        if i==2:
            return ((z>=-.8)&(z<6)&(r!="lake"))|(r=="board")
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
