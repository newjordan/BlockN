"""python -m scripts.hakata_yamakasa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hakata_yamakasa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='db3922',blue='226baa',jade='138379',purple='893c89',ivory='fff2cd',
                  vermilion='ed4932',gold='ffba24',pole='d48242',cross='ab4723',shoe='168b90',
                  stop='ffbd24',brace='ec9950',seat='ac3621',rib='e99c37',mast='943e21')
    path = OUT/'hakata_yamakasa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.34,-1],[0,16,6],119,None),
             ('interior',[.55,.55,-1],[0,4,0],20,None),
             ('section',[0,0,-1],[0,23,0],50,None),
             ('joinery',[.85,-.57,1],[0,1,6.9],5.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<7)&(abs(z)<9.1)&(y<7.11)&(roles!="deck")&(~np.isin(roles,['kawara','vermilion'])|(z>0))
        if i==2:
            return (abs(x)<7)&(z>-.4)&(z<9.1)
        if i==3:
            keep = (abs(x)<.6)&(z>0)&np.isin(roles,['pole','shoe','stop'])
            rgb[keep] *= 1.48
            tri[keep&(roles=='shoe'),:,1] -= .68
            tri[keep&(roles=='stop'),:,0] += 1
            return keep
        return np.ones(len(x),bool)
    compare('hakata_yamakasa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
