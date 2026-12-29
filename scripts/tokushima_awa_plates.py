"""python -m scripts.tokushima_awa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tokushima_awa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cheek='b83921',arm='138782',pivot='65322a',seat='edac53',
                  hashira='bc3321',masu='188d89',paper='ffdb83',red='ed3520',
                  dance='b07750',hijiki='ee9e32')
    path = OUT/'tokushima_awa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.72,.65,1],[0,11,10],222,None),
             ('interior',[.71,.56,1],[0,6,12],31,None),
             ('section',[1,.04,.06],[0,16,12],37,None),
             ('joinery',[1,.38,.85],[.47,1.77,19.98],1.83,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<14)&(y<12)&(z<24)&(roles!='hashira')
        if i==2:
            keep = (tri[:,:,0].min(1)<1)&(tri[:,:,0].max(1)>-1)&(z<26)
            tri[:,:,0] = np.clip(tri[:,:,0],-1,1)
            return keep
        if i==3:
            keep = (abs(x-.47)<.24)&(abs(z-19.98)<.31)&np.isin(roles,['arm','cheek','kusabi','pivot'])
            tri[keep&(roles=='cheek')&(x<.47)] -= [.15,0,0]
            tri[keep&(roles=='cheek')&(x>.47)] += [.15,0,0]
            tri[keep&(roles=='pivot')] -= [.49,0,0]
            tri[keep&(roles=='kusabi')] += [.49,0,0]
            return keep
        return np.ones(len(x),bool)
    compare('tokushima_awa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
