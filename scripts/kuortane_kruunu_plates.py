"""python -m scripts.kuortane_kruunu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kuortane_kruunu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pine='764025',red='a52d1b',rust='85351f',amber='ffbd58',cream='ffedbf',
                  summer='b65a21',binder='e7a953',drift='15acaa',gold='ffbf32',cross='ffd948',
                  apron='935531',log='934025',spruce='af5235',tar='263746',slate='35495b',
                  ash='435868',seat='bf7435',floor='c78851',step='99918a',earth='708060')
    name = 'kuortane_kruunu'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'amber':[1,.45,.08]})
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.64,.59,-1],[0,15,0],98,None),
             ('interior',[.25,-.44,-1],[0,19,5],36,None),
             ('section',[1,0,0],[0,22,0],93,None),
             ('joinery',[.38,1.25,-1],[9,17,9],8,None)]

    def filters(i):
        if i==3:
            tri[:,:,[0,2]] = tri[:,:,[0,2]].clip(6.3,11.7)
            x0,_,z0 = (tri.min(1)+tri.max(1)).T/2
            mask = np.isin(r,['summer','binder','drift'])&(abs(x0-9)<2.69)&(abs(z0-9)<2.69)
            tri[r=='binder',:,1] += 1.65
            tri[r=='drift',:,1] += 3.45
            return mask
        if i==2:
            return (x<.1)&(r!='earth')
        if i==1:
            return (z>0)&(r!="earth")
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
