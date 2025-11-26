import os
from src.helper_functions.helper_functions import CocoDetection

def coco(data_dir, ann_dir, train_transform, val_transform):
    instances_path_val = os.path.join(ann_dir, 'annotations/instances_val2014.json')
    instances_path_train = os.path.join(ann_dir, 'annotations/instances_train2014.json')
    val_dataset = CocoDetection(data_dir,
                                instances_path_val,
                                val_transform)
    
    train_dataset = CocoDetection(data_dir,
                                  instances_path_train,
                                  train_transform)
    return train_dataset, val_dataset
