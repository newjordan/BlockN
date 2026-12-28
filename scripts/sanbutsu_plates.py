"""python -m scripts.sanbutsu_plates [--reload]"""
import sys
import numpy as np
from core.architecture import sanbutsu
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ishi='706d69',lip='99938a',back='565557',raker='df9146',needle='b44723',
                  rail='de4e23',hanger='d69844',paper='ffebbd',column='b64321',masu='c48439',
                  gilt='ffca45',dais='ac4523',walk='e2a768',shoe='393032',capkey='393032')
    path = OUT/'sanbutsu.glb'
    if '--reload' not in sys.argv:
        export(path,sanbutsu.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.29,.14,-1],[0,21,0],72,None),
             ('interior',[.23,.42,-1],[0,23.5,0],16,(2,-2.8)),
             ('section',[-1,0,0],[0,21,0],46,(0,.95)),
             ('joinery',[-1,.38,-.55],[-1,14.7,-4],15,None)]

    def filters(i):
        if i==1:
            return tri[:,:,1].max(1)<29.6
        if i==3:
            keep = np.isin(roles,['lip','back','raker','needle']) & (abs(tri[:,:,0].mean(1)+1)<.4)
            tri[roles=='raker'] += [-1.2,0,-1.6]
            tri[roles=='needle',:,1] += .65
            return keep
        return np.ones(len(tri),bool)
    compare('sanbutsu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
