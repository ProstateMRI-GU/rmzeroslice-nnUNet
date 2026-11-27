#  Copyright 2022 Diagnostic Image Analysis Group, Radboudumc, Nijmegen, The Netherlands
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import json
import uuid
import os
import subprocess
from pathlib import Path
from typing import Union
import shutil
import glob
from tqdm_loggable.auto import tqdm
import argparse
import nibabel as nb

import numpy as np
import SimpleITK as sitk


os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'

dataset_name='Dataset001_Prostate'

def add_removed_slices(mask_array: np.array,slice_mask: np.array):
    #add removed slices again
    #removed slices are considered background
    mask_array_new=np.zeros((2,slice_mask.shape[0],*mask_array.shape[2:]),
                             dtype=mask_array.dtype)
    mask_array_new[0]=1
    #add predictions for slices in inference
    mask_array_new[:,slice_mask]=mask_array

    return mask_array_new

class nnunet_run():
    """
    Wrapper to deploy trained baseline nnU-Net model from
    https://github.com/DIAGNijmegen/picai_baseline as a
    grand-challenge.org algorithm.
    """
    def __init__(self,
        basedir: str = "/input/images",
        workdir: str = "/workdir",
        task: str = "",
        folds: tuple = (0,1,2,3,4),
        removeslices: bool = False,
        trainer: str = 'nnUNetTrainer',
        planner: str = 'ExperimentPlanner',
                 ):
        # input / output paths for nnUNet
        self.basedir = Path (basedir)
        self.input_tr = Path(self.basedir / 'imagesTr')
        self.input_ts = Path(self.basedir / 'imagesTs')
        self.label = Path(self.basedir / 'labelsTr')
        self.workdir= Path(workdir)
        self.nnunet_raw= Path(self.workdir / 'nnUNet_raw')
        self.nnunet_pp= Path(self.workdir / 'nnUNet_preprocessed')
        self.nnunet_res= Path(self.workdir / 'nnUNet_results')
        self.res_inf= Path(self.workdir / 'res_inference')
        self.workdir_tr = Path (self.nnunet_raw / dataset_name / 'imagesTr')
        self.workdir_ts = Path (self.nnunet_raw / dataset_name / 'imagesTs')
        self.workdir_label = Path (self.nnunet_raw / dataset_name / 'labelsTr')
        self.mask_zero_dir = Path(self.workdir / "mask_zero")
        self.mask_zero_dir.mkdir(exist_ok=True, parents=True)
        self.workdir_tr.mkdir(exist_ok=True, parents=True)
        self.workdir_ts.mkdir(exist_ok=True, parents=True)
        self.workdir_label.mkdir(exist_ok=True, parents=True)
        self.nnunet_pp.mkdir(exist_ok=True, parents=True)
        self.nnunet_res.mkdir(exist_ok=True, parents=True)
        self.res_inf.mkdir(exist_ok=True, parents=True)

        self.folds=args.folds
        self.task=args.task.split(',')
        self.trainer=args.trainer
        self.planner=args.planner
        if len(self.planner.split('_'))>1:
            self.planner_pp,self.mem_target=self.planner.split('_')
            self.mem_target=self.mem_target[:-1]
        elif self.planner=='ExperimentPlanner':
            #the default planner is ExperimentPlanner
            self.planner_pp=self.planner
            #but the default plan is then called nnUNetPlans
            self.planner='nnUNetPlans'
            self.mem_target=None
        else:
            self.planner_pp=self.planner
            self.mem_target=None
        
        self.removeslices=removeslices

        #os.environ['RESULTS_FOLDER']
        os.environ['nnUNet_raw'] = str(self.nnunet_raw)
        os.environ['nnUNet_preprocessed'] = str(self.nnunet_pp)
        os.environ['nnUNet_results'] = str(self.nnunet_res)


    def preprocess_input(self,
                         input_img: Path = Path("/input/images"),
                         output_img: Path = Path("/workdir"),
                         pp_type: str = 'train' #or inference
                         ):
        """Preprocess input images to nnUNet Raw Data Archive format"""
        # set up Sample
        pathlist = [path.split('_')[0] for path in os.listdir(input_img) if 'nii.gz' in path]
        pathlist = list(set(pathlist))
        num_pat_remove=0 #number of patients removed need for dataset.json file
                    
        if pp_type=='train':
            #copy dataset.json to workdir
            shutil.copy(self.basedir / 'dataset.json', self.nnunet_raw / dataset_name)
        if self.removeslices:
            """
            Remove slices with many zeros
            """
            count_removed_slices=0
            print('Copy data to work dir and remove slices with many zeros')
            for path in tqdm(pathlist):
                in_1 = nb.load(os.path.join(input_img,path + '_0001.nii.gz'))
                in_2 = nb.load(os.path.join(input_img,path + '_0002.nii.gz'))
                in_3 = nb.load(os.path.join(input_img,path + '_0003.nii.gz'))

                in_1_new = in_1.get_fdata().T
                in_2_new = in_2.get_fdata().T
                in_3_new = in_3.get_fdata().T

                if in_1_new.shape[-1] != 432:
                    print("Wrong Dimension: {} ({})".format(os.path.join(input_img,
                                                                         path + '_0001.nii.gz'),
                                                            in_1_new.shape))
                    num_pat_remove+=1
                    continue
                
                #remove slices with many zeros due to registration
                #everything with more than 20% zeros are removed
                #based on hbv image
                mask_slice=(np.sum(in_3_new==0,axis=(1,2))/np.size(in_3_new[0])*100)<20
                num_slice_remove=np.sum(mask_slice==False)
                num_slice=in_1_new.shape[0]
                if num_slice_remove>num_slice//2:
                    print('Warning: Too many slices ({:d} of {:d})'
                          'are removed for {} skipping'.format(num_slice_remove,num_slice,path))
                    num_pat_remove+=1
                    continue
                elif num_slice_remove>6:
                    print('Warning: Many slices ({:d} of {:d})'
                          'are removed for {}'.format(num_slice_remove,num_slice,path))

                in_1_new=in_1_new[mask_slice]
                in_2_new=in_2_new[mask_slice]
                in_3_new=in_3_new[mask_slice]

                in_1_new = nb.Nifti1Image(in_1_new.T, in_1.affine, in_1.header)
                in_2_new = nb.Nifti1Image(in_2_new.T, in_2.affine, in_2.header)
                in_3_new = nb.Nifti1Image(in_3_new.T, in_3.affine, in_3.header)

                nb.save(in_1_new,os.path.join(output_img,path + '_0001.nii.gz'))
                nb.save(in_2_new,os.path.join(output_img,path + '_0002.nii.gz'))
                nb.save(in_3_new,os.path.join(output_img,path + '_0003.nii.gz'))

                if pp_type == 'train':
                    seg = nb.load(os.path.join(self.label,path + '.nii.gz'))
                    seg_image = np.uint8(np.float32(seg.dataobj)).T
                    seg_image=seg_image[mask_slice]
                    seg_image= nb.Nifti1Image(seg_image.T, seg.affine, seg.header)
                    nb.save(seg_image,os.path.join(self.workdir_label,path + '.nii.gz'))

                #record which slices have been removed
                np.savez_compressed(os.path.join(self.mask_zero_dir,path + '.npz'),mask_slice)
                count_removed_slices += num_slice_remove

            print(f'Total amount of slices removed: {count_removed_slices}')
            if pp_type == 'train':
                #change number of slices in dataset.json
                json_path =   self.nnunet_raw / dataset_name / 'dataset.json'
                with open(json_path, 'r') as f:
                    data = json.load(f)
                    data['numTraining']=(len(pathlist)-num_pat_remove)

                # create randomly named temporary file to avoid 
                # interference with other thread/asynchronous request
                tempfile = os.path.join(os.path.dirname(json_path), str(uuid.uuid4()))
                with open(tempfile, 'w') as f:
                    json.dump(data, f, indent=4)

                # rename temporary file replacing old file
                os.rename(tempfile, json_path)
        else:
            print("Copy data to workdir")
            for path in tqdm(pathlist):
                copy_list=[]
                t2img_path_src=os.path.join(input_img,path + '_0001.nii.gz')
                t2img_path_dest=os.path.join(output_img,path + '_0001.nii.gz')
                copy_list.append([t2img_path_src,t2img_path_dest])
                hbv_path_src=os.path.join(input_img,path + '_0002.nii.gz')
                hbv_path_dest=os.path.join(output_img,path + '_0002.nii.gz')
                copy_list.append([hbv_path_src,hbv_path_dest])
                adc_path_src=os.path.join(input_img,path + '_0003.nii.gz')
                adc_path_dest=os.path.join(output_img,path + '_0003.nii.gz')
                copy_list.append([adc_path_src,adc_path_dest])
                if pp_type == 'train':
                    seg_path_src=os.path.join(self.label,path + '.nii.gz')
                    seg_path_dest=os.path.join(self.workdir_label,path + '.nii.gz')
                    copy_list.append([seg_path_src,seg_path_dest])

                for cp_pair in copy_list:
                    shutil.copy(cp_pair[0],cp_pair[1])


    def process(self):
        """
        Load bpMRI scans and generate detection map for clinically significant prostate cancer
        """
        # perform preprocessing
        if 'preprocess' in self.task:
            self.preprocess_input(self.input_tr,self.workdir_tr,'train')
            
        if 'preprocess' in self.task:
            #Run preprocessing
            #nnUNetv2_plan_and_preprocess -d DATASET_ID --verify_dataset_integrity
            # Run prediction script
            cmd = [
                'nnUNetv2_plan_and_preprocess',
                '-d', '1',
                '-pl', self.planner_pp,
                '--verify_dataset_integrity',
            ]
            if self.mem_target:
                cmd+=[
                    '-gpu_memory_target', self.mem_target,
                    '-overwrite_plans_name', self.planner
                    ]
            subprocess.check_call(cmd)
            
        if 'train' in self.task:
            #nnUNetv2_train DATASET_NAME_OR_ID UNET_CONFIGURATION FOLD
            for fold in self.folds:
                cmd = [
                    'nnUNetv2_train',
                     '1','3d_fullres', str(fold),
                     '-tr', self.trainer,
                     '-p',self.planner,
                ]
                subprocess.check_call(cmd)
            
        if 'inference' in self.task:
            #nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d DATASET_NAME_OR_ID
            #-c CONFIGURATION --save_probabilities -f 0 1 2 3 4
            self.preprocess_input(self.input_ts,self.workdir_ts,'inference')
            cmd = [
                'nnUNetv2_predict', '-i', str(self.workdir_ts),
                '-o', str(self.res_inf), '-d' , '1', '-f', *[str(i) for i in self.folds],
                '-c', '3d_fullres', '--save_probabilities',
                 '-tr', self.trainer,
                 '-p',self.planner,
            ]
            subprocess.check_call(cmd)
            #save softmax as npy and add removed slices 
            for softmax_path in glob.iglob(os.path.join(self.res_inf,"*.npz")):
                case_id=os.path.basename(softmax_path).split('.')[0]
                softmax = np.load(softmax_path)['probabilities']
                if self.removeslices:
                    slice_mask = np.load(os.path.join(
                    self.mask_zero_dir,case_id + '.npz'))['arr_0']
                    softmax_new=add_removed_slices(softmax,slice_mask)
                npy_path=os.path.join(self.res_inf,case_id+'.npy')
                np.save(npy_path,softmax_new[1])


if __name__ == "__main__":
    # parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--basedir", type=str, default="/input/images",
                        help="Path to the nnunet base dir e.g. Datset123_prostate"
                        "(default: /input/nnunetraw)")
    parser.add_argument("--workdir", type=str, default="/workdir",
                        help="Path to the workdir (default: /workdir)")
    parser.add_argument("--task", type=str, default="preprocess",
                        help=("Task name can be list, comma seperated \n"
                              "preprocess:  \n"
                              "train:  \n"
                              "inference: ")
                        )
    parser.add_argument('--folds', type=int, nargs="+", default=(0, 1, 2, 3, 4),
                        help="Folds to train. Default: 0 1 2 3 4")
    parser.add_argument("--removeslices", required=False, default=False, action="store_true",
                        help="Remove slices with many zeros in HBV image")
    parser.add_argument("--trainer", type=str, default='nnUNetTrainer',
                        help="Use nnUNetTrainer_1epoch for testing (default: nnUNetTrainer)"
                        )
    parser.add_argument("--planner", type=str, default='ExperimentPlanner',
                        help=("Run with Resenc, e.g. nnUNetPlannerResEnc(M/L/XL);"
                              "Add '_XXG' if want to set memory target"
                              "(default: default nnunet planner)")
                        )

    try:
        args = parser.parse_args()
    except Exception as e:
        print(f"Parsing all arguments failed: {e}")
        print("Retrying with only the known arguments...")
        args, _ = parser.parse_known_args()

    nnunet_run(
        basedir=args.basedir,
        workdir=args.workdir,
        task=args.task,
        folds=args.folds,
        removeslices=args.removeslices,
        trainer=args.trainer,
        planner=args.planner,
    ).process()

