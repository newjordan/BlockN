"""python -m scripts.wakayama_plates"""
import sys
import numpy as np

from core.architecture.wakayama import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(fork='dc612f', shoe='ffb134', stem='983c26', fanstep='ffdc99', court='738774',
                  pier='a3422a', rail='eb4725', picket='b42916', giboshi='ffbb18', lacquer='c83622',
                  pillar='cb4822', jewel='ffc32d', spire='df9533', brace='be773c', plinth='989284', column='b23d24', hashira='b23d24', masu='dda644',
                  hijiki='bc3520', makito='efc978', kanawa='a44529', ari='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  boss='468b81', dais='943620', altar='ffc653', ridge='e8ba4e', carrier='be5525')
    path = OUT/'wakayama.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior',[.32,.46,-1],[0,22,-5],112,None),
             ('interior',[.25,.34,-1],[0,23,1],24,None),
             ('section',[-1,0,0],[0,19,-7],59,None),
             ('joinery',[1,.44,-.48],[15,6.65,-28],7.3,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        if i==1:
            keep = (abs(x)<16)&(tri[:,:,2].max(1)>-4)&(y>15.75)&(y<30.6)&~np.isin(roles,["kawara","taruki"])
            tri[:,:,2] = np.maximum(tri[:,:,2],-4)
            return keep
        if i==2:
            tri[:] = stock
            keep = (tri[:,:,0].max(1)>2)&(tri[:,:,0].min(1)<6.4)
            tri[:,:,0] = np.clip(tri[:,:,0],2,6.4)
            return keep
        if i==3:
            tri[:] = stock
            keep = (np.abs(tri[:,:,0]-15).max(1)<.273)&(z<-24)&np.isin(roles,['stem','fork','shoe','fanstep'])
            tri[roles=='fanstep',:,1] += .95
            tri[roles=='shoe',:,1] += .48
            mask = roles=='fork'
            tri[mask,:,0] += np.sign(x[mask,None]-15)*.36
            tri[:,:,1] = np.maximum(tri[:,:,1],5.5)
            return keep & (stock[:,:,1].max(1)>5.5)
        return np.ones(len(tri),bool)
    compare('wakayama',tri,rgb,views,filters)


if __name__=='__main__':
    main()
