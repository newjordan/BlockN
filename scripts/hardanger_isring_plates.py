"""python -m scripts.hardanger_isring_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hardanger_isring import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pine='945233',mast='b97540',collar='be3720',key='ffbe28',ice='b6d2de',
                  slate='19414c',sea='196366',gold='ffc447',red='b33321',snow='94afbb',
                  scissor='dc8536',blue='315570',bench='c05424',riser='bd804f')
    name = 'hardanger_isring'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.54,.78,1],[0,12,0],115,None),
             ('interior',[.5,.45,-1],[0,13,37],42,(2,25)),
             ('section',[1,0,0],[0,19,38],42,(0,-3)),
             ('joinery',[.7,.85,1],[0,14,28],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='collar'] += [0,1.58,0]
            tri[r=='key'] += [1.65,0,.8]
            return np.isin(r,['mast','collar','key'])&(abs(x)<2)&(abs(z-28)<1)
        if i==1:
            return (abs(x)<.33*z)&(z>22)&(y<27)&~np.isin(r,["slate","sea","blue","snow","gold","red","ridge"])
        if i==2:
            return (abs(x)<.066*z)&(z>20)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
