"""Compact GLB for large ashlar documents: one named node per stone, shared unit meshes."""
import numpy as np
import trimesh
from core.architecture.io import _pack_glb, _atomic_write


def export_instances(document, path):
    cube = trimesh.creation.box()
    nodes, meshes, materials, views, accessors = [], [], [], [], []
    shapes, palette = {}, {}
    binary = bytearray()

    def append(arr, index):
        offset = len(binary)
        binary.extend(arr.tobytes())
        views.append(dict(buffer=0,byteOffset=offset,byteLength=arr.nbytes,target=34963 if index else 34962))
        accessors.append(dict(bufferView=len(views)-1,componentType=5125 if index else 5126,
                              count=len(arr),type='SCALAR' if index else 'VEC3',
                              min=arr.min(axis=0).reshape(-1).tolist(),max=arr.max(axis=0).reshape(-1).tolist()))
        return len(accessors)-1

    box = np.asarray(cube.vertices,'<f4'),np.asarray(cube.faces,'<u4').ravel()
    for p in document.placements:
        color = tuple(p.material)
        if color not in palette:
            palette[color] = len(materials)
            rgba = np.array(color)/255
            rgba[:3] **= 2.2
            materials.append(dict(pbrMetallicRoughness=dict(baseColorFactor=rgba.tolist(),metallicFactor=0)))
        if p.block_type=='CUBE':
            v,f = box
        elif p.block_type=='MESH':
            v = np.asarray(p.parameters['vertices'],'<f4')
            f = np.asarray(p.parameters['faces'],'<u4').ravel()
        else:
            raise ValueError(p.block_type)
        key = color,v.tobytes(),f.tobytes()
        if key not in shapes:
            shapes[key] = len(meshes)
            meshes.append(dict(primitives=[dict(attributes=dict(POSITION=append(v,False)),
                                                indices=append(f,True),material=palette[color])]))
        nodes.append(dict(name=p.id,mesh=shapes[key],translation=p.position,scale=p.dimensions))
    header = dict(asset=dict(version='2.0'),scene=0,scenes=[dict(nodes=list(range(len(nodes))))],
                  nodes=nodes,meshes=meshes,materials=materials,accessors=accessors,bufferViews=views,
                  buffers=[dict(byteLength=len(binary))])
    _atomic_write(path,_pack_glb(header,binary))
