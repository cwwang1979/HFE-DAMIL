# HFE-DAMIL
## Associated Publications (Please cite the paper if you are using any part of this study.)

Chao, TK., Wu, TK., Huang, SE., Liang, CH., Perng, CL. and Wang, CW. (Under submission) Hierarchical deep learning for treatment-oriented prediction of clinically actionable EGFR molecular subtypes from whole-slide histopathology images.

## Setup

### Requirements
- Linux Ubuntu 24.04
- NVIDIA GPU (Tested on a single NVIDIA GeForce RTX 5080)
- RAM >= 64 GB
- GPU Memory >= 12 GB
- CUDA-compatible PyTorch installation
- Python, albumentations (1.3.0), h5py (3.13.0), huggingface-hub (1.7.2), matplotlib (3.10.1), numpy (1.26.4), opencv-python (4.11.0.86), openslide-bin (4.0.0.13), openslide-python (1.4.2), openpyxl (3.1.5), pandas (2.2.3), pillow (11.2.1), scikit-image (0.25.2), scikit-learn (1.6.1), scipy (1.15.3), seaborn (0.13.2), tensorboardX (2.6.2.2), tifffile (2025.5.10), timm (0.9.8), torch (2.10.0), torchsummary (1.5.1), torchvision (0.25.0), tqdm (4.67.1).

Install the Python dependencies from the project root:

```
pip install -r requirements.txt
```

Use the project root directory to execute each of the instructions listed below.

### Download
Execution file, configuration file, and models can be downloaded from the [zip](https://drive.google.com/file/d/1z24QqqyC6-8rjLcMtHFEklIGTlruAQpA/view?usp=sharing) file. (Please see the code availability section in the manuscript for the password to decompress the file.) Please refer to the following instructions.


## 1. Foreground Segmentation and Patch Selection

Store the whole slide image in ./DATA
```
./DATA/
├── slide_1.svs
├── slide_2.svs
│        ⋮
└── slide_n.svs
```
For the TCGA dataset, to rapidly localize informative foreground tissue on WSIs while excluding marker artifacts and background noise using the Adaptive Data Filtering Strategy (ADFS), run the following command in the terminal:
```
python 01_create_patches.py --source DATA --save_dir DATA_PATCHES --patch_size 224 --preset histopathology.csv --use_mean_std_filter True --intensity_threshold 171 --std_threshold 51
```

For TSGH dataset, run the following command in the terminal:
```
python 01_create_patches.py --source DATA --save_dir DATA_PATCHES --patch_size 224 --preset histopathology.csv
```

The outcome will be generated in a folder called 'DATA_PATCHES/'. This folder will contain the masks and stitches in.jpg and the patch coordinates will be saved in HDF5 files (.h5) with the following structure.
```
DATA_PATCHES/
├── masks/
│   ├── slide_1.jpg
│   ├── slide_2.jpg
│   │       ⋮
│   └── slide_n.jpg
│
├── patches/
│   ├── slide_1.h5
│   ├── slide_2.h5
│   │       ⋮
│   └── slide_n.h5
│
├── stitches/
│   ├── slide_1.jpg
│   ├── slide_2.jpg
│   │       ⋮
│   └── slide_n.jpg
│
└── process_list_autogen.csv
```

## 2. Preparing the positive sample list
Extract and consolidate positive slides (`label == '1'`) from the 3-fold training lists into a master CSV file. This master list is used for positive-only data augmentation during feature extraction.

Run the following command in the terminal:
```
python 02_generate_pos_main_list.py -o label/positive_main_list.csv
```

## 3. Feature Extraction

From the HuggingFace model page, request access to the UNI model weights: <https://huggingface.co/mahmoodlab/UNI>

Set the HuggingFace token before to executing the feature extraction:
```
export HF_TOKEN='your_huggingface_token'
```

For TCGA .svs files, run:
```
CUDA_VISIBLE_DEVICES=0 python 03_extract_features.py --onlyPOS_augmentation --num_aug_runs 7 --slide_ext .svs
```

For TSGH .ndpi files, run:
```
CUDA_VISIBLE_DEVICES=0 python 03_extract_features.py --slide_ext .ndpi
```

The outcome will be generated in a folder called 'DATA_FEATURES/' like the following structure.
```
DATA_FEATURES/
└── Features_uni/
    ├── h5_files/
    │   ├── slide_1.h5
    │   ├── slide_2.h5
    │   │       ⋮
    │   └── slide_n.h5
    │
    └── pt_files/
        ├── slide_1.pt
        ├── slide_2.pt
        │       ⋮
        └── slide_n.pt
```
## 4. Training and Testing List
Create the training and testing lists with file labels and save them in the ./LIST directory. HFE-DAMIL was evaluated on two independent datasets totaling 2,023 WSIs, consisting of 927 slides from TSGH (for mutation detection and subtype classification) and 1,096 public WSIs from TCGA (as an external multi-center validation dataset for mutation detection).

Example CSV files:
| slide_id | case_id | label |
| :---: | :---: | :---: |
| slide_1 | slide_1 | 1 |
| slide_2 | slide_2 | 0 |
| slide_3 | slide_3 | 1 |
| slide_4 | slide_4 | 0 |




## Training
### Preparing Training Splits
To create training and validation splits from the training list, run `04_create_splits.py`. This will automatically create the N-fold split CSV files and save them in the ./SPLIT directory.


The input CSV lists should be arranged as:
```
LIST/{DATASET_NAME}/
├── {LIST_PREFIX}_3f_1/
│   ├── {LIST_PREFIX}_3f_1_train.csv
│   └── {LIST_PREFIX}_3f_1_test.csv
├── {LIST_PREFIX}_3f_2/
│   ├── {LIST_PREFIX}_3f_2_train.csv
│   └── {LIST_PREFIX}_3f_2_test.csv
└── {LIST_PREFIX}_3f_3/
    ├── {LIST_PREFIX}_3f_3_train.csv
    └── {LIST_PREFIX}_3f_3_test.csv
```

There should be `slide_id,case_id,label` on each CSV line.

In the terminal run:
```
python 04_create_splits.py --task dummy_mtl_concat --seed 1 --k N
```

The output of the N folds split for the training and validation sets, is structured as follows:
```
SPLIT/{DATASET_NAME}/
└── {SPLIT_PREFIX}_3f_1/
    ├── splits_0.csv
    ├── splits_1.csv
    │       ...
    └── splits_N.csv
```

### Training
Modify the training CSV path directly in `05_main.py` before starting the training process.

The following setting is intended for training first-layer model for EGFR mutation detection on TCGA dataset.
```
if args.task == 'dummy_mtl_concat':
    args.n_classes=2
    dataset = Generic_MIL_MTL_Dataset(csv_path ='./LIST/TCGA_DATA_train_first_layer.csv',
                            data_dir= os.path.join(args.data_root_dir,'pt_files'),
                            shuffle = False, 
                            seed = args.seed, 
                            print_info = True,
                            label_dicts = [{0:0, 1:1}],
                            label_cols = ['label'],
                            patient_strat= False)
```
Run the following command to train the N folds first-layer model.
```
CUDA_VISIBLE_DEVICES=0 python 05_main.py --data_root_dir DATA_FEATURES/Features_uni --results_dir results/TCGA --exp_code HFE_DAMIL_first_layer_XXXX_fX --k N --resume_dir Base_Model/Base_model_TCGA_EGFR_mutation_detection
```

The following setting is intended for training second-layer model for EGFR mutation detection on TCGA dataset.
```
if args.task == 'dummy_mtl_concat':
    args.n_classes=2
    dataset = Generic_MIL_MTL_Dataset(csv_path ='./LIST/TCGA_DATA_train_second_layer.csv',
                            data_dir= os.path.join(args.data_root_dir,'pt_files'),
                            shuffle = False, 
                            seed = args.seed, 
                            print_info = True,
                            label_dicts = [{0:0, 1:1}],
                            label_cols = ['label'],
                            patient_strat= False)
```
Run the following command to train the N folds second-layer model.
```
CUDA_VISIBLE_DEVICES=0 python 05_main.py --data_root_dir DATA_FEATURES/Features_uni --results_dir results/TCGA --exp_code HFE_DAMIL_second_layer_XXXX_fX --k N --resume_dir Base_Model/Base_model_TCGA_EGFR_mutation_detection
```

The following setting is intended for training first-layer model for EGFR mutation detection on TSGH dataset.
```
if args.task == 'dummy_mtl_concat':
    args.n_classes=2
    dataset = Generic_MIL_MTL_Dataset(csv_path ='./LIST/TSGH_DATA_train_first_layer.csv',
                            data_dir= os.path.join(args.data_root_dir,'pt_files'),
                            shuffle = False, 
                            seed = args.seed, 
                            print_info = True,
                            label_dicts = [{0:0, 1:1}],
                            label_cols = ['label'],
                            patient_strat= False)
```
Run the following command to train the N folds first-layer model.
```
CUDA_VISIBLE_DEVICES=0 python 05_main.py --data_root_dir DATA_FEATURES/Features_uni --results_dir results/TSGH --exp_code HFE_DAMIL_first_layer_XXXX_fX --k N
```

The following setting is intended for training second-layer model for EGFR mutation detection on TSGH dataset.
```
if args.task == 'dummy_mtl_concat':
    args.n_classes=2
    dataset = Generic_MIL_MTL_Dataset(csv_path ='./LIST/TSGH_DATA_train_second_layer.csv',
                            data_dir= os.path.join(args.data_root_dir,'pt_files'),
                            shuffle = False, 
                            seed = args.seed, 
                            print_info = True,
                            label_dicts = [{0:0, 1:1}],
                            label_cols = ['label'],
                            patient_strat= False)
```
Run the following command to train the N folds second-layer model.
```
CUDA_VISIBLE_DEVICES=0 python 05_main.py --data_root_dir DATA_FEATURES/Features_uni --results_dir results/TSGH --exp_code HFE_DAMIL_second_layer_XXXX_fX --k N
```

The following setting is intended for training third-layer model for Treatment-Oriented Molecular Subtype Classification on TSGH dataset.
```
if args.task == 'dummy_mtl_concat':
    args.n_classes=2
    dataset = Generic_MIL_MTL_Dataset(csv_path ='./LIST/TSGH_DATA_train_third_layer.csv',
                            data_dir= os.path.join(args.data_root_dir,'pt_files'),
                            shuffle = False, 
                            seed = args.seed, 
                            print_info = True,
                            label_dicts = [{0:0, 1:1}],
                            label_cols = ['label'],
                            patient_strat= False)
```

Run the following command to train the N folds third-layer model.
```
CUDA_VISIBLE_DEVICES=0 python 05_main.py --data_root_dir DATA_FEATURES/Features_uni --results_dir results/TSGH --exp_code HFE_DAMIL_third_layer_XXXX_fX --k N
```


## Inference

The testing list should be a CSV file with the following columns:
| slide_id | case_id | label |
| :---: | :---: | :---: |
| slide_1 | slide_1 | 1 |
| slide_2 | slide_2 | 0 |
| slide_3 | slide_3 | 1 |
| slide_4 | slide_4 | 0 |

Before running inference, ensure the `label_cols` and `label_dicts` in `06_inference.py` are consistent with the trained model and testing CSV. The following setting is intended to run inference using the first- and second-layer models for EGFR mutation detection on TCGA dataset.
```
dataset = Generic_MIL_MTL_Dataset(csv_path = './LIST/TCGA_DATA_test_first_layer.csv',
                            data_dir= os.path.join(args.data_root_dir,'pt_files'),
                            shuffle = False, 
                            print_info = False, 
                            label_dicts = [{0:0, 1:1}], 
                            label_cols = ['label'], 
                            patient_strat= False)

```

To generate predictions for EGFR mutation detection on the TCGA dataset using the top 3 first-layer models and the top 7 second-layer model:
```
python 06_inference.py --data_root_dir DATA_FEATURES/Features_uni --models_dir ./results/TCGA/HFE_DAMIL_first_layer_XXXX_fX --second_model_dir ./results/TCGA/HFE_DAMIL_second_layer_XXXX_fX --save_dir EVAL/EVAL_HFE_DAMIL_TCGA_EGFR_mutation_detection_Xf_X --model_selection val_loss --top_m1 3 --top_m2 7
```

For the TSGH dataset, use the following settings to run inference with the first- and second-layer models for EGFR mutation detection.
```
dataset = Generic_MIL_MTL_Dataset(csv_path = './LIST/TSGH_DATA_test_first_layer.csv',
                            data_dir= os.path.join(args.data_root_dir,'pt_files'),
                            shuffle = False, 
                            print_info = False, 
                            label_dicts = [{0:0, 1:1}], 
                            label_cols = ['label'], 
                            patient_strat= False)

```

To generate predictions for EGFR mutation detection on the TSGH dataset using the top 10 first-layer models and the top 10 second-layer model:
```
python 06_inference.py --data_root_dir DATA_FEATURES/Features_uni --models_dir ./results/TSGH/HFE_DAMIL_first_layer_XXXX_fX --second_model_dir ./results/TSGH/HFE_DAMIL_second_layer_XXXX_fX --save_dir EVAL/EVAL_HFE_DAMIL_TSGH_EGFR_mutation_detection_Xf_X --model_selection val_loss --top_m1 10 --top_m2 10
```

For the TSGH dataset, use the following settings to run inference with the third-layer models for Treatment-Oriented Molecular Subtype Classification.
```
dataset = Generic_MIL_MTL_Dataset(csv_path = './LIST/TSGH_DATA_test_third_layer.csv',
                            data_dir= os.path.join(args.data_root_dir,'pt_files'),
                            shuffle = False, 
                            print_info = False, 
                            label_dicts = [{0:0, 1:1}], 
                            label_cols = ['label'], 
                            patient_strat= False)

```

To generate predictions for Treatment-Oriented Molecular Subtype Classification on the TSGH dataset using the top 3 third-layer model:
```
python 06_inference.py --data_root_dir DATA_FEATURES/Features_uni --models_dir ./results/TSGH/HFE_DAMIL_third_layer_XXXX_fX --save_dir EVAL/EVAL_HFE_DAMIL_TSGH_EGFR_subtype_classification_Xf_X --model_selection val_loss --top_m1 3
```


If no command-line arguments are provided, `06_inference.py` uses the defaults defined in the script:
```
python 06_inference.py
```

The predictions and runtime report will be saved under `EVAL/`.

## License
This Python source code is released under a creative commons license, which allows for personal and research use only. For a commercial license please contact Prof Ching-Wei Wang. You can view a license summary here:
http://creativecommons.org/licenses/by-nc/4.0/

## Contact
Prof. Ching-Wei Wang  
  
cwwang1979@gmail.com  
  
National Taiwan University of Science and Technology
