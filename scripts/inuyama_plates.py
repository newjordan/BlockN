"""python -m scripts.inuyama_plates [--reload]"""
import sys
import numpy as np
from core.architecture import inuyama
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='368b99',bluff0='695e52',bluff1='786959',bluff2='716559',bluff3='615651',
                  walk='df9e54',skirt='37262a',screen='fff3de',raker='c77538',rib='893e23',
                  corbel='aea496',taper='ffd146',descent='f2aa60',vault='a77956',pale='bf723e')
    path = OUT/'inuyama.glb'
    if '--reload' not in sys.argv:
        export(path,inuyama.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.62,.32,1],[0,9,3],60,None),
             ('interior',[-.56,.83,-1],[-5,3,0],14,(2,-4)),
             ('section',[-1,0,0],[0,10,1],49,(0,.87)),
             ('joinery',[-1,.29,.48],[9,6.4,13.6],3.7,None)]

    def filters(i):
        if i==1:
            return tri[:,:,1].min(1)<6.18
        if i==3:
            keep = np.isin(roles,['raker','rib','taper','corbel']) & (tri[:,:,0].mean(1)>8)
            tri[roles=='rib',:,1] += .38
            tri[roles=='taper',:,0] -= .65
            return keep
        return np.ones(len(tri),bool)
    compare('inuyama',tri,rgb,views,filters)


if __name__=='__main__':
    main()
