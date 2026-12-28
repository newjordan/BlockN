"""python -m scripts.sutragura_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sutragura import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mast='923d21',rail='c84220',finial='f9bf42',case='913324',label='ffd988',
                  shelf='cb7f42',tray='ca5131',chain='efb849',eye='dd8123',pin='464052',
                  folio='f1d994',bridge='e7a463',landing='cb8851',renji='873621',arm='bc4219',
                  lug='b25323',hashira='c87035',outrigger='d05b27',ring='ab3b1a')
    path = OUT/'sutragura.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.36,-1],[0,13,0],34,None),
             ('interior',[.24,.74,-1],[0,10,1],21,None),
             ('section',[0,0,-1],[0,13,0],32,(2,1.3)),
             ('joinery',[.66,.43,-1],[1.8,14.57,2.15],3.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,1].max(1)<17.1)&(z>-5)&~np.isin(roles,['plaster','renji','rail','ring'])
        if i==3:
            keep = (x>0)&(x<3)&(z>1)&(z<3)&np.isin(roles,['pin','lug','eye','chain','hashira','nuki','kusabi','folio','tray'])
            tri[roles=='kusabi',:,2] -= .64
            tri[roles=='pin',:,0] += .65
            return keep
        return np.ones(len(tri),bool)
    compare('sutragura',tri,rgb,views,filters)


if __name__=='__main__':
    main()
