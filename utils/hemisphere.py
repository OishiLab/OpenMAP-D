import numpy as np
import torch
from scipy.ndimage import binary_dilation, label, find_objects
from utils.functions import normalize_dwib0
from utils.functions import move_center
from nibabel import processing

def separate(voxel, model, device):
    model.eval()
    voxel = np.pad(voxel, [(0,0), (1, 1), (0, 0), (0, 0)], "constant", constant_values=voxel.min())
    with torch.inference_mode():
        box = torch.zeros(224, 5, 224, 224)
        for i in range(224):
            i += 1
            image = voxel[:,i,:,:]
            image = torch.tensor(image.reshape(1, 2, 224, 224),dtype=torch.float32)
            image = image.to(device)
            box[i - 1] = torch.softmax(model(image),1)
        return box

def remove_small_areas(brain_map, target_label):
    mask = brain_map == target_label
    labeled_array, num_features = label(mask)
    sizes = np.bincount(labeled_array.ravel())

    sizes[0] = 0
    largest_region = sizes.argmax()

    for i in range(1, num_features + 1):
        if i != largest_region:
            brain_map[labeled_array == i] = 0

    return brain_map
    
def hemisphere(out_e, data0, data1, hnet_c, hnet_a, shift, device):
    data0 = processing.conform(data0, out_shape=(224, 224, 224), voxel_size=(1.0, 1.0, 1.0), order=0)
    voxel0 = move_center(data0, out_e, shift)
    voxel0 = normalize_dwib0(voxel0)[np.newaxis]
    data1 = processing.conform(data1, out_shape=(224, 224, 224), voxel_size=(1.0, 1.0, 1.0), order=0)
    voxel1 = move_center(data1, out_e, shift)
    voxel1 = normalize_dwib0(voxel1)[np.newaxis]
    
    voxel = np.concatenate([voxel0, voxel1], axis=0)
    
    coronal = voxel.transpose(0, 2 ,3, 1)
    axial = voxel.transpose(0, 3, 2, 1)
    out_c = separate(coronal, hnet_c, device).permute(1, 3, 0, 2)
    out_a = separate(axial, hnet_a, device).permute(1, 3, 2, 0)
    out_e = out_c + out_a
    del out_c, out_a
    out_e = torch.argmax(out_e, 0).cpu().numpy()
    out_e = remove_small_areas(out_e, target_label=1)
    out_e = remove_small_areas(out_e, target_label=2)

    seg_dilated = out_e.copy()
    structure = np.ones((3,3,3))
    for label in [4, 1, 2]:
        mask = (out_e == label)
        dilated = binary_dilation(mask, structure=structure, iterations=3)
        valid_region = (out_e == 0)
        expanded = dilated & valid_region
        seg_dilated[expanded] = label
    
    torch.cuda.empty_cache()
    return seg_dilated
