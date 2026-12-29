"""python -m scripts.thingvellir_log_plates [--reload]"""
import sys
import numpy as np
from core.architecture.thingvellir_log import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bridge='efaf52',tail='b76430',dog='c22c17',leg='cc9258',moss='95ab54',
                  sod='6e923e',heath='849846',screen='bc8044',band='efd06c',verge='8f3121',
                  stud='d9a569',seat='ecb160',floor='9d7862',runner='bd874b')
    path = OUT/'thingvellir_log.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.64,1],[0,14,0],158,None),
             ('interior',[.48,.76,1],[0,7,0],35,None),
             ('section',[0,0,1],[0,17,0],38,None),
             ('joinery',[.48,.68,1],[4,10.5,0],6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(tri[:,:,0]).max(1)<12)&(abs(z)<12)&~np.isin(roles,["stud","rib","runner","bark","heath","sod","moss"])&(y<14)&((z<1)|~np.isin(roles,["leg","ishi"])&(y<2))
        if i==2:
            return (abs(x)<13)&((abs(z)<1)|((roles=="runner")&(abs(z)<2.1)))
        if i==3:
            keep = (abs(z)<1)&(x>0)&np.isin(roles,['bridge','tail','dog'])
            tri[keep&(roles=='bridge'),:,1] += 1
            tri[keep&(roles=='tail'),:,1] -= .9
            tri[keep&(roles=='dog'),:,2] += 1.65
            return keep
        return np.ones(len(x),bool)
    compare('thingvellir_log',tri,rgb,views,filters)


if __name__=='__main__':
    main()
