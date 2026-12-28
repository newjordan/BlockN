"""python -m scripts.qiniandian_plates [--reload]"""
import sys
import numpy as np
from core.architecture import qiniandian
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(column='bd3022',collar='ffb134',gold='ffc144',blue='19469c',roll='347cd0',
                  drum='c23221',frieze='20667b',screen='a82c20',marble='eee8d9',dou='18867b',
                  tail='d44923',head='e5a139',belt='215e89',purlin='16726a',rafter='42ab99',altar='dc8923')
    path = OUT/'qiniandian.glb'
    if '--reload' not in sys.argv:
        export(path,qiniandian.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.38,-1],[0,10,0],64,None),
             ('interior',[.38,.32,-1],[0,9,0],24,(2,-2)),
             ('section',[0,0,-1],[0,13,0],46,(2,0)),
             ('joinery',[1,.36,-.38],[15,8.65,0],5.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ~np.isin(roles,['blue','roll','drum','screen','frieze'])
        if i==3:
            keep = (x>12)&(abs(z)<2)&np.isin(roles,['tail','head','dou'])
            tri[keep&(roles=='tail'),:,1] += 1.36
            tri[keep&(roles=='head'),:,1] += .23
            return keep
        return np.ones(len(tri),bool)
    compare('qiniandian',tri,rgb,views,filters)


if __name__=='__main__':
    main()
