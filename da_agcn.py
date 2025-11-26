import os
import argparse
import time

import torch
from torch.optim import lr_scheduler, Adam
from torch.cuda.amp import GradScaler, autocast
import torchvision.transforms as transforms
from randaugment import RandAugment

import utils

from src.helper_functions.helper_functions import mAP, ModelEma, add_weight_decay, ForeverDataIterator
from src.helper_functions.logger import CompleteLogger
from src.helper_functions.meter import AverageMeter, ProgressMeter
from src.helper_functions.domain_discriminator import DomainDiscriminator
from src.helper_functions.evaluate import findMetrics

from src.models import create_model
from src.models.tresnet.tresnet import *

from src.loss_functions.losses import AsymmetricLoss, DomainAdversarialLoss

parser = argparse.ArgumentParser(description='PyTorch TResNet+DD Training')
parser.add_argument('--lr', default=1e-4, type=float)
parser.add_argument('--model-name', default='tresnet_m_2agcn')
parser.add_argument('--logs-dir', default='/home/inpal/source_code/MAIC_Journal/runs')
parser.add_argument('-s', '--source', default='UCM')
parser.add_argument('-t', '--target', default='AID')
parser.add_argument('-s-dir', '--source-dir', default='/data/inpal/UCM')
parser.add_argument('-t-dir', '--target-dir', default='/data/inpal/AID')
parser.add_argument('--phase', default='train')
parser.add_argument(
    '--model-path', default='/data/inpal/models/pretrained/tresnet_m_miil_21k.pth', type=str)
parser.add_argument('--num-classes', default=17)
parser.add_argument('-j', '--workers', default=16, type=int, metavar='N',
                    help='number of data loading workers (default: 16)')
parser.add_argument('--image-size', default=224, type=int,
                    metavar='N', help='input image size (default: 224)')
parser.add_argument('--thre', default=0.8, type=float,
                    metavar='N', help='threshold value')
parser.add_argument('--graph-path', default='./data/AID/AID_adj.pkl', type=str, help='path to adjacency matrix')
parser.add_argument('--feature-path', default='./data/UCM/aid_PCA.pkl', type=str, help='path to feature matrix')
parser.add_argument('-b', '--batch-size', default=32, type=int,
                    metavar='N', help='mini-batch size (default: 32)')
parser.add_argument('--print-freq', '-p', default=10, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('-e', '--eval', default=False, type=bool)
parser.add_argument('-i', '--iters-per-epoch', default=100, type=int,
                        help='Number of iterations per epoch')
parser.add_argument('--pretrain', default=True, type=bool)
parser.add_argument('--trade-off', default=1.0, type=float,
    metavar='N', help='Regularizer value for discrepancy')
parser.add_argument('--alpha', type=float, default=0.2, help='Alpha for the leaky_relu.')

def main():
    args = parser.parse_args()
    args.do_bottleneck_head = False
    logger = CompleteLogger(os.path.join(args.logs_dir, 'DA-AGCN', args.model_name, args.source+'2'+args.target, str(args.trade_off)), args.phase)
    print(args)

   # Data loading
    val_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        # normalize, # no need, toTensor does normalization
    ])
    train_transform = transforms.Compose([
            transforms.Resize((args.image_size, args.image_size)),
            CutoutPIL(cutout_factor=0.5),
            RandAugment(),
            transforms.ToTensor(),
            # normalize,
        ])
    
    s_train_dataset, s_val_dataset, t_train_dataset, t_val_dataset, args.num_classes, class_names = utils.get_dataset_mlic(
        source=args.source, target=args.target, 
        source_dir=args.source_dir, target_dir=args.target_dir, 
        train_transform=train_transform, val_transform=val_transform)
    
    s_train_loader = DataLoader(s_train_dataset, batch_size=args.batch_size,
                                     shuffle=True, num_workers=args.workers, drop_last=True)
    t_train_loader = DataLoader(t_train_dataset, batch_size=args.batch_size,
                                     shuffle=True, num_workers=args.workers, drop_last=True)
    s_val_loader = DataLoader(s_val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    t_val_loader = DataLoader(t_val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    
    
    print( 'len(s_train_loader), len(s_val_loader)' ,len(s_train_loader), len(s_val_loader))
    print( 'len(t_train_loader), len(t_val_loader)' ,len(t_train_loader), len(t_val_loader))

   # Setup model
    print('--> Creating model...')
    model = create_model(args).cuda()    
    print('Model creation complete\n')
    pytorch_total_params = sum(p.numel()
                                for p in model.parameters() if p.requires_grad)
    print('\nTotal params: ', pytorch_total_params, '\n')
    
    if args.phase == 'test':
        model = load_model_weights_finetune(model, args.model_path)
        
        print("Target {} Validation in progress".format(args.target))
        validate_full(t_val_loader, model, args)
        
        print("\nSource {} Validation in progress".format(args.source))
        validate_full(s_val_loader, model, args)
        return
    
    # Loading pre-trained model
    model = load_model_weights_pretrain(model, args.model_path)

     # Training
    train(model, s_train_loader, t_train_loader, args, s_val_loader, t_val_loader, logger)
    print('\n------Final Validation------------')
    model = load_model_weights_finetune(model, logger.get_checkpoint_path('best'))
    model.eval()
        
    print("Target Validation in progress")
    validate_full(t_val_loader, model, args)
    
    print("Source Validation in progress")
    validate_full(s_val_loader, model, args)
    
    # logger.close()

def visualize_samples(data_loader, class_names):
    import matplotlib.pyplot as plt
    
    examples = next(iter(data_loader))    
    for i in range(len(examples[0])):
        print(i)
        img = examples[0][i]
        label = examples[1][i]
        idx = torch.nonzero(label).tolist()
        idx = [int(x[0]) for x in idx]
        class_label = [class_names[j] for j in idx]
        plt.figure()
        plt.imshow(img.permute(1,2,0))
        plt.text(0,1, class_label, color='red', fontsize='10')
        plt.axis('off')
        plt.show()
        plt.savefig(os.path.join('datasets', 'sample', str(i)+'.png'))
   
def train(model, dataloader_source, dataloader_target, args, s_val_loader, t_val_loader, logger):
    ema = ModelEma(model, 0.9997)  # 0.9997^641=0.82
    Sig = torch.nn.Sigmoid()
    
    # set optimizer
    Epochs = 25
    weight_decay = 1e-4
    args.iters_per_epoch = max(len(dataloader_source), len(dataloader_target))
    model_parameters = add_weight_decay(model, weight_decay)
    
    # DA related
    domain_discri = DomainDiscriminator(in_feature=model.num_features, hidden_size=1024).to('cuda')
    optimizer = Adam(params=list(model_parameters + domain_discri.get_parameters()), 
                     lr=args.lr, weight_decay=weight_decay) 
    scheduler = lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, steps_per_epoch=args.iters_per_epoch, epochs=Epochs,
                                        pct_start=0.2)
    
    # # loss functions
    criterion = AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=0.05, disable_torch_grad_focal_loss=True, eps=1e-6)  
    # criterion = nn.MultiLabelSoftMarginLoss()
    domain_adv = DomainAdversarialLoss(domain_discri).to('cuda')
    
    train_source_iter = ForeverDataIterator(dataloader_source)
    train_target_iter = ForeverDataIterator(dataloader_target)

    highest_mAP_s = 0
    highest_mAP_t = 0

    scaler = GradScaler()
    batch_time = AverageMeter('Time', ':4.2f')
    data_time = AverageMeter('Data', ':3.1f')
    ASL = AverageMeter('ASL', ':3.2f')
    Disc = AverageMeter('Disc Loss', ':2.8f')
    cls_accs = AverageMeter('Cls mAP', ':3.1f')
    tgt_accs = AverageMeter('Tgt mAP', ':3.1f')
    domain_accs = AverageMeter('Domain Acc', ':3.1f')
    
    for epoch in range(Epochs):
        progress = ProgressMeter(
        args.iters_per_epoch,
        [batch_time, data_time, ASL, Disc, cls_accs, domain_accs, tgt_accs],
        prefix="Epoch: [{}]".format(epoch))

        model.train()
        domain_discri.train()
        end = time.time()
        for i in range(args.iters_per_epoch):
             
            x_s, labels_s = next(train_source_iter)[:2]
            x_t, labels_t = next(train_target_iter)[:2]

            # same sample size in source and target
            B = min(x_s.shape[0], x_t.shape[0]) 
            x_s, labels_s = x_s[:B,:], labels_s[:B,:]
            x_t, labels_t = x_t[:B,:], labels_t[:B,:]
            
            x_s, x_t, labels_s, labels_t = x_s.cuda(), x_t.cuda(), labels_s.cuda(), labels_t.cuda()
            
            # measure data loading time
            data_time.update(time.time() - end)
            x = torch.cat((x_s, x_t), dim=0)
            # domain_label = torch.cat((domain_label_s, domain_label_t), dim=0)
            
            assert x.requires_grad is False

            optimizer.zero_grad()

            # compute output
            class_output, f = model(x)
            y_s, y_t = class_output[:B,:], class_output[B:,:]
            f_s, f_t = f[:B,:], f[B:,:]                    

            task_loss = criterion(y_s, labels_s)
            domain_loss = domain_adv(f_s, f_t)

            loss = task_loss + domain_loss*args.trade_off
            
            cls_acc = mAP(labels_s.detach().cpu().numpy(),
                            Sig(y_s).detach().cpu().numpy())
            tgt_acc = mAP(labels_t.detach().cpu().numpy(),
                            Sig(y_t).detach().cpu().numpy())
            domain_acc = domain_adv.domain_discriminator_accuracy
            
            ASL.update(task_loss.item(), x_s.size(0)) 
            Disc.update( domain_loss.item(), x_s.size(0))            
            cls_accs.update(cls_acc.item(), x_s.size(0))
            tgt_accs.update(tgt_acc.item(), x_t.size(0))
            domain_accs.update(domain_acc.item(), x_s.size(0))

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

            # ema.update(model)
            i += 1
            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()
            if i % args.print_freq == 0:
                progress.display(i)

        model.eval()
        domain_discri.eval()
        
        print('\nSource Validation')
        mAP_score_s, mAP_score_s_ema = validate(s_val_loader, model, ema, args)
        mAP_score_s = max(mAP_score_s, mAP_score_s_ema)
        
        print('Target Validation')
        mAP_score_t, mAP_score_t_ema = validate(t_val_loader, model, ema, args)
        
        if mAP_score_t > highest_mAP_t:
            highest_mAP_t = mAP_score_t
            try:
                torch.save(model.state_dict(), logger.get_checkpoint_path('best'))
            except Exception as e:
                print(e, e.__class__)
                pass
        elif mAP_score_t_ema > highest_mAP_t:
            highest_mAP_t = mAP_score_t_ema
            try:
                torch.save(ema.module.state_dict(), logger.get_checkpoint_path('best'))
            except:
                pass
            
        if mAP_score_s > highest_mAP_s:
            highest_mAP_s = mAP_score_s           
        print('\n------------------------')
        print('Epoch {}/{}'.format(epoch, Epochs))
        print(args.source, ' current_mAP (s) = {:.2f}, highest_mAP (s) = {:.2f}'.format(
            mAP_score_s, highest_mAP_s))
        print(args.target, ' current_mAP (t) = {:.2f}, highest_mAP (t) = {:.2f}'.format(
            mAP_score_t, highest_mAP_t))
        print('------------------------\n')
        
def validate(val_loader, model, ema_model, args):
    Sig = torch.nn.Sigmoid()
    preds_regular = []
    targets = []
    preds_ema = []
    model.eval()
    for _, (input, target) in enumerate(val_loader):
        if args.source=='coco':
            target = target.max(dim=1)[0]
        # compute output
        with torch.no_grad():
            with autocast():  # mixed precision
                output_regular, _ = model(input.cuda())
                output_ema, _ = ema_model.module(input.cuda())

        preds_regular.append(Sig(output_regular).detach().cpu())
        targets.append(target.detach().cpu())
        preds_ema.append(Sig(output_ema).detach().cpu())
        
    mAP_score_regular = mAP(torch.cat(targets).numpy(),
                            torch.cat(preds_regular).numpy())
    mAP_score_ema = mAP(torch.cat(targets).numpy(),
                        torch.cat(preds_ema).numpy())

    print("mAP score regular {:.2f}, mAP score EMA {:.2f}".format(
        mAP_score_regular, mAP_score_ema))
    return mAP_score_regular, mAP_score_ema

def load_model_weights_pretrain(model, model_path):
    state = torch.load(model_path, map_location='cpu')
    print('Loading pre-trained model from ', model_path)
    # import pdb; pdb.set_trace()
    
    for key in model.state_dict():
        if 'num_batches_tracked' in key:
            continue
        p = model.state_dict()[key]
        if key in state['state_dict']:
            ip = state['state_dict'][key]
            if p.shape == ip.shape:
                p.data.copy_(ip.data)  # Copy the data of parameters
                # print('layer {} loaded'.format(key))
            else:
                print(
                    'could not load layer: {}, mismatch shape {} ,{}'.format(key, (p.shape), (ip.shape)))
        else:
            print('could not load layer: {}, not in checkpoint'.format(key))
    print('Loaded!\n')
    return model

def load_model_weights_finetune(model, model_path):
    print(model_path)
    state = torch.load(model_path, map_location='cpu')
    for key in model.state_dict():
        if 'num_batches_tracked' in key:
            continue
        p = model.state_dict()[key]
        # import pdb; pdb.set_trace()
        
        if key in state:
            ip = state[key]
            if p.shape == ip.shape:
                p.data.copy_(ip.data)  # Copy the data of parameters
                # print('layer {} loaded'.format(key))
            else:
                print(
                    'could not load layer: {}, mismatch shape {} ,{}'.format(key, (p.shape), (ip.shape)))
        else:
            print('could not load layer: {}, not in checkpoint'.format(key))
    return model

def validate_full(val_loader, model, args):
    Sig = torch.nn.Sigmoid()
    tp, fp, fn, tn, count = 0, 0, 0, 0, 0
    preds = []
    targets = []
    model.eval()
    for i, (input, target) in enumerate(val_loader):
        target = target.cuda()
        
        if args.source == 'coco':
            target = target.max(dim=1)[0]
        
        # compute output
        with torch.no_grad():
            output, _ = model(input.cuda())
        
        # for mAP calculation
        preds.append(Sig(output.cpu()))
        targets.append(target.cpu())
        output = Sig(output)

        # measure accuracy and record loss
        pred = output.data.gt(args.thre).long()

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
    y_true = torch.cat(targets).numpy()
    y_pred = torch.cat(preds).numpy()
    y_pred_thre = np.where(y_pred>args.thre, 1,0) 
    mAP_score = mAP(y_true, y_pred)
    
    findMetrics(y_true, y_pred_thre)
    
    print("mAP score:", mAP_score)

if __name__ == '__main__':
    main()
