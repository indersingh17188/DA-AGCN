"""
@author: Junguang Jiang, Baixu Chen
@contact: JiangJunguang1123@outlook.com, cbx_99_hasta@outlook.com
"""
import os
import sys
import torch
from src.helper_functions.helper_functions import mAP
import datasets as datasets


def get_dataset_mlic(source, target, source_dir, target_dir, train_transform, val_transform):
    print(source, target)
    if target == "foggycityscapes" and source == "cityscapes":
        t_train_dataset = datasets.__dict__[source](data_dir=target_dir, 
                                                       split='train', transform=train_transform, foggy=True)
        t_val_dataset = datasets.__dict__[source](data_dir=target_dir, 
                                                       split='val', transform=train_transform, foggy=True)
        s_train_dataset = datasets.__dict__[source](data_dir=source_dir, 
                                                       split='train', transform=train_transform)
        s_val_dataset = datasets.__dict__[source](data_dir=source_dir, 
                                                       split='val', transform=train_transform)
        class_names = s_train_dataset.classes
        num_classes = len(class_names)
        
    elif source == "coco" and target == "hazycoco":
        t_train_dataset, t_val_dataset = datasets.__dict__[source](
                                        target_dir, source_dir, train_transform, val_transform)
        s_train_dataset, s_val_dataset = datasets.__dict__[source](
                                        source_dir, source_dir, train_transform, val_transform)

    elif source == "voc" and target == "clipart":
        t_train_dataset = datasets.__dict__[source](data_dir=target_dir, 
                                                        subset='train', transform=train_transform)
        t_val_dataset = datasets.__dict__[source](data_dir=target_dir, 
                                                        subset='test', transform=val_transform)
        s_train_dataset = datasets.__dict__[source](data_dir=source_dir, 
                                                        subset='trainval', transform=train_transform)
        s_val_dataset = datasets.__dict__[source](data_dir=source_dir, 
                                                        subset='test', transform=val_transform)
        
    elif source == "clipart" and target == "voc":
        t_train_dataset = datasets.__dict__[target](data_dir=target_dir, 
                                                        subset='trainval', transform=train_transform)
        t_val_dataset = datasets.__dict__[target](data_dir=target_dir, 
                                                        subset='test', transform=val_transform)
        s_train_dataset = datasets.__dict__[target](data_dir=source_dir, 
                                                        subset='train', transform=train_transform)
        s_val_dataset = datasets.__dict__[target](data_dir=source_dir, 
                                                        subset='test', transform=val_transform)
    elif target == "DFC":     
        s_train_dataset = datasets.__dict__[source+'_6'](data_dir=os.path.join(source_dir, 'images_tr'), 
                                                         transform=train_transform, 
                                                         csv_file=os.path.join(source_dir, 'multilabel.csv'), 
                                                         split='train')
        s_val_dataset = datasets.__dict__[source+'_6'](data_dir=os.path.join(source_dir, 'images_test'), 
                                                         transform=val_transform, 
                                                         csv_file=os.path.join(source_dir, 'multilabel.csv'), 
                                                         split='val')
        t_train_dataset = datasets.__dict__[target](data_dir=os.path.join(target_dir, 'images_tr'), 
                                                         transform=train_transform, 
                                                         csv_file=os.path.join(target_dir, 'multilabel.csv'), 
                                                         split='train')
        t_val_dataset = datasets.__dict__[target](data_dir=os.path.join(target_dir, 'images_test'), 
                                                         transform=val_transform, 
                                                         csv_file=os.path.join(target_dir, 'multilabel.csv'), 
                                                         split='val')
        
    elif target == "UCM" or target == "AID":
        s_train_dataset = datasets.__dict__[source](data_dir=os.path.join(source_dir, 'images_tr'), 
                                                         transform=train_transform, 
                                                         csv_file=os.path.join(source_dir, 'multilabel.csv'), 
                                                         split='train')
        s_val_dataset = datasets.__dict__[source](data_dir=os.path.join(source_dir, 'images_test'), 
                                                         transform=val_transform, 
                                                         csv_file=os.path.join(source_dir, 'multilabel.csv'), 
                                                         split='val')
        t_train_dataset = datasets.__dict__[target](data_dir=os.path.join(target_dir, 'images_tr'), 
                                                         transform=train_transform, 
                                                         csv_file=os.path.join(target_dir, 'multilabel.csv'), 
                                                         split='train')
        t_val_dataset = datasets.__dict__[target](data_dir=os.path.join(target_dir, 'images_test'), 
                                                         transform=val_transform, 
                                                         csv_file=os.path.join(target_dir, 'multilabel.csv'), 
                                                         split='val')
    else:
        sys.exit("Incorrect dataset combination selected")
    class_names = s_train_dataset.classes
    num_classes = len(class_names)
    return s_train_dataset, s_val_dataset, t_train_dataset, t_val_dataset, num_classes, class_names


def collect_predictions(val_loader, model, filename, source=None):
    model.eval()
    print("Performing validation and collecting predicted probabilities")
    Sig = torch.nn.Sigmoid()
    tp, fp, fn, tn, count = 0, 0, 0, 0, 0
    preds = []
    targets = []
    for i, (input, target) in enumerate(val_loader):
        target = target.cuda()
        # compute output
        with torch.no_grad():
            output, _ = model(input.cuda())
        
        # for mAP calculation
        preds.append(Sig(output.cpu()))
        targets.append(target.cpu())
        output = Sig(output)

        # measure accuracy and record loss
        pred = output.data.gt(0.8).long()

        tp += (pred + target).eq(2).sum(dim=0)
        fp += (pred - target).eq(1).sum(dim=0)
        fn += (pred - target).eq(-1).sum(dim=0)
        tn += (pred + target).eq(0).sum(dim=0)
        count += input.size(0)

        this_tp = (pred + target).eq(2).sum()
        this_fp = (pred - target).eq(1).sum()
        this_fn = (pred - target).eq(-1).sum()
        this_tn = (pred + target).eq(0).sum()

        this_prec = this_tp.float() / (
            this_tp + this_fp).float() * 100.0 if this_tp + this_fp != 0 else 0.0
        this_rec = this_tp.float() / (
            this_tp + this_fn).float() * 100.0 if this_tp + this_fn != 0 else 0.0

        p_c = [float(tp[i].float() / (tp[i] + fp[i]).float()) * 100.0 if tp[
                                                                             i] > 0 else 0.0
               for i in range(len(tp))]
        r_c = [float(tp[i].float() / (tp[i] + fn[i]).float()) * 100.0 if tp[
                                                                             i] > 0 else 0.0
               for i in range(len(tp))]
        f_c = [2 * p_c[i] * r_c[i] / (p_c[i] + r_c[i]) if tp[i] > 0 else 0.0 for
               i in range(len(tp))]

        mean_p_c = sum(p_c) / len(p_c)
        mean_r_c = sum(r_c) / len(r_c)
        mean_f_c = sum(f_c) / len(f_c)

        p_o = tp.sum().float() / (tp + fp).sum().float() * 100.0
        r_o = tp.sum().float() / (tp + fn).sum().float() * 100.0
        f_o = 2 * p_o * r_o / (p_o + r_o)

    print(
        '--------------------------------------------------------------------')
    print(' * P_C {:.2f} R_C {:.2f} F_C {:.2f} P_O {:.2f} R_O {:.2f} F_O {:.2f}'
          .format(mean_p_c, mean_r_c, mean_f_c, p_o, r_o, f_o))
    
    mAP_score = mAP(torch.cat(targets).numpy(), torch.cat(preds).numpy())
    print("mAP score:", mAP_score)
    data = {}
    data['y_true']=torch.cat(targets).numpy()
    data['y_pred']=torch.cat(preds).numpy()
    data['mAP']=mAP_score
    import pickle
    with open(filename,'wb') as f:
        pickle.dump( data, f)
    return torch.cat(targets).numpy(), torch.cat(preds).numpy()

