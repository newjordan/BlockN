"""python -m scripts.ibutsu_plates [--reload]"""
import sys
import numpy as np
from core.architecture import ibutsu
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pillar='bb391c',pier='983215',chord='de6829',web='e3ae65',runner='733617',
                  stud='ce571c',socket='efbb73',key='ffcf11',clay='d17842',robe='498580',
                  bronze='74aaa1',hair='213a43',lotus='dfac36',gold='ffd344',renji='9e351b',
                  queen='b3371f',ridge='ba6329',lining='53463a',ladle='ef5317')
    path = OUT/'ibutsu.glb'
    if '--reload' not in sys.argv:
        export(path,ibutsu.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.35,-1],[0,15,0],91,None),
             ('interior',[.35,.39,-1],[10,7,0],34,None),
             ('section',[0,.05,-1],[0,16,0],72,None),
             ('joinery',[.64,.66,-1],[21,16.3,7.5],4.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<22)&(z>-8)&(x<20)
        if i==2:
            return ((tri[:,:,2].max(1)>=-.7)&(tri[:,:,2].min(1)<=11))|np.isin(roles,["ishi","dais"]) & (z>=0)
        if i==3:
            keep = (abs(x-21)<1)&(abs(z-7.5)<1)&np.isin(roles,['runner','socket','stud','key'])
            tri[roles=='key',:,2] -= 1.35
            tri[roles=='socket',:,1] += 1.3
            tri[roles=='runner',:,1] -= .22
            return keep
        return np.ones(len(tri),bool)
    compare('ibutsu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
