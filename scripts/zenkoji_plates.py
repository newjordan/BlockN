"""python -m scripts.zenkoji_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zenkoji import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(amber='ffae27',post='992e18',paper='ffecc6',plate='bd4e22',hijiki='c46831',
                  leaf='ce8240',lock='ffca24',path='d8a668',step='edb660',lining='633527',
                  masu='fca93d',ridge='253243',altar='c8421b',renji='71382a')
    path = OUT/'zenkoji.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.39,-1],[0,10,0],72,None),
             ('interior',[.18,1.6,-1],[0,-2,0],28,None),
             ('section',[0,0,-1],[0,11,0],49,None),
             ('joinery',[.6,1,-.36],[9,-3.3,-9],3.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return np.isin(roles,['step','stringer','leaf','lock','path','sleeper','pad','ishi']) | ((roles=='lining')&(z>0)&(y<-2))
        if i==2:
            keep = tri[:,:,2].max(1)>-9
            tri[keep,:,2] = np.maximum(tri[keep,:,2],-9)
            return keep
        if i==3:
            keep = (x>7)&(z<-7)&np.isin(roles,['leaf','lock'])
            tri[keep&(roles=='lock')] += [0,.81,0]
            return keep
        return np.ones(len(tri),bool)
    compare('zenkoji',tri,rgb,views,filters)


if __name__=='__main__':
    main()
