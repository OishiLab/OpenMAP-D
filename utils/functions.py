import numpy as np
from scipy import ndimage

def ganma_corection(voxel, ganma):
    voxel = voxel / np.max(voxel)
    voxel = np.power(voxel, ganma)
    voxel = voxel * np.max(voxel)
    return voxel

def normalize(voxel):
    nonzero = voxel[voxel>0]
    voxel = np.clip(voxel, 0, np.mean(nonzero)+np.std(nonzero)*3)
    voxel = (voxel - np.mean(nonzero)) / np.std(nonzero)
    voxel = (voxel - np.min(voxel)) / (np.max(voxel) - np.min(voxel))
    voxel = (voxel * 2) - 1
    return voxel.astype("float32")

def normalize_dwib0(voxel):
    nonzero = voxel[voxel>0]
    voxel = np.clip(voxel, 0, np.mean(nonzero)+np.std(nonzero)*3)
    voxel = ganma_corection(voxel, 2)
    voxel = (voxel - np.mean(nonzero)) / np.std(nonzero)
    voxel = (voxel - np.min(voxel)) / (np.max(voxel) - np.min(voxel))
    voxel = (voxel * 2) - 1
    return voxel.astype("float32")

def move_center(data, masked, shift=None):
    if shift:
        xd, yd, zd = shift
    else:
        x, y, z = map(int, ndimage.center_of_mass(masked))
        xd = 112 - x
        yd = 105 - y
        zd = 112 - z
    voxel = (data.get_fdata() * masked).astype(np.float32)
    pad_width = [(abs(xd), abs(xd)), (abs(yd), abs(yd)), (abs(zd), abs(zd))] 
    padded = np.pad(voxel, pad_width, mode='constant') 
    rolled = np.roll(padded, (xd, yd, zd), axis=(0, 1, 2)) 
    start_x = abs(xd) 
    start_y = abs(yd) 
    start_z = abs(zd)
    center = rolled[start_x:start_x+224, start_y:start_y+224, start_z:start_z+224] 
    return center if shift else (center, (xd, yd, zd))

def decenter_voxel(data, shift): 
    xd, yd, zd = shift 
    pad_width = [(abs(xd), abs(xd)), (abs(yd), abs(yd)), (abs(zd), abs(zd))] 
    padded = np.pad(data, pad_width, mode='constant') 
    rolled = np.roll(padded, (-xd, -yd, -zd), axis=(0, 1, 2)) 
    start_x = abs(xd) 
    start_y = abs(yd) 
    start_z = abs(zd) 
    original = rolled[start_x:start_x+224, start_y:start_y+224, start_z:start_z+224] 
    return original