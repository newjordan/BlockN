"""python -m scripts.kannon_plates [--reload]"""
import sys
import numpy as np
from core.architecture import kannon
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(terrace='89786a',paper='ffcd7c',gilt='fda823',pier='9f3924',baluster='d96427',
                  saddle='6a3323',walk='e3aa63',heel='cf5725',hook='f39c49',crosskey='ffda39',
                  hashira='b74020',landing='ffc476',mast='b26e33',foundation='ae927a')
    path = OUT/'kannon.glb'
    if '--reload' not in sys.argv:
        export(path,kannon.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.54,.46,-1],[0,16,0],64,None),
             ('interior',[.52,.76,-1],[0,10,0],39,(2,-3)),
             ('section',[0,0,-1],[0,17,0],60,(2,0)),
             ('joinery',[.45,.45,-1],[0,5.96,-23.8],1.98,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,1].max(1)<23)&(x*x+z*z<300)
        if i==3:
            keep = (abs(x)<2.4)&(z<-23)&(abs(y-5.96)<.4)&np.isin(roles,['heel','hook','crosskey'])
            tri[roles=='heel'] += [-.09,-.24,0]
            tri[roles=='hook'] += [.09,.24,0]
            tri[roles=='crosskey'] += [0,0,-.52]
            return keep
        return np.ones(len(tri),bool)
    compare('kannon',tri,rgb,views,filters)


if __name__=='__main__':
    main()
