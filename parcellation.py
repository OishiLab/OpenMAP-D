import argparse
import glob
import os
import time
from functools import partial

import nibabel as nib
import numpy as np
import torch
from nibabel import processing
from tqdm import tqdm as std_tqdm

from utils.hemisphere import hemisphere
from utils.parcellation import parcellation
from utils.postprocessing import postprocessing
from utils.preprocessing import preprocessing
from utils.stripping import stripping
from utils.make_csv import make_csv, add_row_csv
from utils.load_model import load_model

tqdm = partial(std_tqdm, dynamic_ncols=True)

def create_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", help="input folder")
    parser.add_argument("-o", help="output folder")
    parser.add_argument("-m", help="model path")
    return parser.parse_args()

def main():
    # print(
    #     "\n#######################################################################\n"
    #     "Please cite the following paper when using OpenMAP-D:\n"
    #     "Kei Nishimaki, Kengo Onda, Kumpei Ikuta, Yuto Uchida, Hitoshi Iyatomi, Kenichi Oishi (2024).\n"
    #     "OpenMAP-T1: A Rapid Deep Learning Approach to Parcellate 280 Anatomical Regions to Cover the Whole Brain.\n"
    #     "paper: https://www.medrxiv.org/content/10.1101/2024.01.18.24301494v1.\n"
    #     "#######################################################################\n"
    #     )
    opt = create_parser()
    device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
    ssnet, pnet_c, pnet_s, pnet_a, hnet_c, hnet_a = load_model(opt, device)

    print("load complete !!")
    pathes = sorted(glob.glob(os.path.join(opt.i, "**/*.nii"), recursive=True))

    for i, path in tqdm(enumerate(pathes)):
        save = os.path.basename(path)
        odata = nib.squeeze_image(nib.as_closest_canonical(nib.load(path)))
        nii = nib.Nifti1Image(odata.get_fdata().astype(np.float32), affine=odata.affine)

        if "_00.nii" in save:
            dirname = save.replace("_00.nii", "")
            output_dir = f"{opt.o}/{dirname}"
            os.makedirs(output_dir, exist_ok=True)
            nib.save(nii, os.path.join(output_dir, f"{save}"))
            
            odata, data0 = preprocessing(path, save)
            os.remove(f"N4/{save}")
        
        elif "_01.nii" in save:
            nib.save(nii, os.path.join(output_dir, f"{save}"))
            
            odata, data1 = preprocessing(path, save)
            out_e = stripping(data0, data1, ssnet, device)
            out_e = nib.Nifti1Image(out_e.astype(np.uint16), affine=data1.affine)
            out_e = processing.conform(out_e, out_shape=(224, 224, 224), voxel_size=(1.0, 1.0, 1.0), order=0)
            out_e = out_e.get_fdata()
            os.remove(f"N4/{save}")
        
        elif "_02.nii" in save:
            nib.save(nii, os.path.join(output_dir, f"{save}"))
            data2 = processing.conform(odata, out_shape=(224, 224, 224), voxel_size=(1.0, 1.0, 1.0), order=0)
        
        elif "_03.nii" in save:
            nib.save(nii, os.path.join(output_dir, f"{save}"))
            data3 = processing.conform(odata, out_shape=(224, 224, 224), voxel_size=(1.0, 1.0, 1.0), order=0)
        
        elif "_04.nii" in save:
            nib.save(nii, os.path.join(output_dir, f"{save}"))
            data4 = processing.conform(odata, out_shape=(224, 224, 224), voxel_size=(1.0, 1.0, 1.0), order=0)   
            parcellated, shift = parcellation(out_e, data0, data1, data2, data3, data4, pnet_c, pnet_s, pnet_a, device)
            separated = hemisphere(out_e, data0, data1, hnet_c, hnet_a, shift, device)
            output = postprocessing(parcellated, separated, shift)

            df = make_csv(output, dirname)
            df.to_csv(os.path.join(output_dir, f"{dirname}_volume.csv"), index=False)

            map = nib.Nifti1Image(output.astype(np.uint16), affine=data4.affine)
            header = odata.header
            map = processing.conform(map, out_shape=(header["dim"][1], header["dim"][2], header["dim"][3]), voxel_size=(header["pixdim"][1], header["pixdim"][2], header["pixdim"][3]), order=0)
            nib.save(map, os.path.join(output_dir, f"{dirname}_168.nii"))
        
        else:
            nib.save(nii, os.path.join(output_dir, f"{save}")) 
            df = add_row_csv(odata, map.get_fdata().astype(np.uint16), df, save)
            df.to_csv(os.path.join(output_dir, f"{dirname}_volume.csv"), index=False)
            
    return

if __name__ == "__main__":
    main()
