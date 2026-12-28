"""python -m scripts.bima_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bima import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(straw='bd813e',husk='d7994e',red='cd3216',gold='ffc644',reed='dda969',
                  hip='573024',shield='d45521',cross='ffb635',neck='80aca5',bin='be6531',belt='4a2522')
    path = OUT/'bima.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.37,.49,-1],[0,15,0],123,None),
             ('interior',[.55,.59,-1],[0,8,0],18,None),
             ('section',[0,0,-1],[0,14,0],32,None),
             ('joinery',[.6,.78,-1],[0,4.45,0],4.8,None)]
    def filters(i):
        if i==0:
            return np.ones(len(tri),bool)
        if i==1:
            u,_,v = tri.copy().transpose(2,0,1)
            tri[:,:,0] = (u+v+72)/np.sqrt(2)
            tri[:,:,2] = (v-u)/np.sqrt(2)
        x,y,z = tri.mean(1).T
        local = (abs(x)<9)&(abs(z)<9)
        if i==1:
            return local & (y<13)&~np.isin(roles,['rib','hip','straw','husk'])&((tri[:,:,2].min(1)>-5.85)|(y<6))
        if i==2:
            return local & ((z>=0)|np.isin(roles,['mast','girder','joist','board'])|(abs(z)<1.4))
        keep = local & (abs(x)<2)&(abs(z)<2)&np.isin(roles,["shoulder","neck","shield","cross","stilt"])
        for role,axis,h in [('shield',0,.12),('cross',2,.56)]:
            m = roles==role
            tri[m,:,axis] += .52*np.sign((x if axis==0 else z)[m,None])
            tri[m,:,1] += h
        return keep
    compare('bima',tri,rgb,views,filters)


if __name__=='__main__':
    main()
