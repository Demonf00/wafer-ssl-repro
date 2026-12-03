import argparse
from wafer_ssl.engine import run


def parser():
    p=argparse.ArgumentParser(description='Wafer-SSL research baselines')
    p.add_argument('--method',required=True,choices=['supervised','fixmatch','dualhead','simclr-pretrain','simclr-finetune','dinov2'])
    p.add_argument('--data-dir',default='data/processed')
    p.add_argument('--output',default='runs/experiment')
    p.add_argument('--backbone',choices=['resnet10','resnet18','dinov2_vits14'],default='resnet18')
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--unlabeled-batch-size',type=int,default=64)
    p.add_argument('--steps-per-epoch',type=int,default=200,help='0 uses all labeled train batches each epoch')
    p.add_argument('--label-fraction',type=float,default=.1)
    p.add_argument('--unlabeled-source',choices=['controlled','real'],default='controlled')
    p.add_argument('--prior-mode',choices=['matched','uniform','reversed'],default='matched')
    p.add_argument('--u-size',type=int,default=4096,help='Selected unlabeled samples; 0 means all real samples')
    p.add_argument('--seed',type=int,default=42,help='Model/training RNG seed')
    p.add_argument('--data-seed',type=int,default=42,help='Fixed labeled-subset and U-sampling seed across training runs')
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--weight-decay',type=float,default=.0001)
    p.add_argument('--lambda-u',type=float,default=1.)
    p.add_argument('--threshold',type=float,default=.95)
    p.add_argument('--temperature',type=float,default=.2)
    p.add_argument('--init-backbone',default='',help='SimCLR pretrained best.pt for finetuning')
    p.add_argument('--workers',type=int,default=0,help='Zero is safest on Windows')
    p.add_argument('--amp',action='store_true',help='Use CUDA mixed precision')
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--pseudo-diagnostics',action='store_true',help='Log controlled-U hidden-label accuracy for analysis only; never used for training')
    p.add_argument('--balanced-sampling',action='store_true',help='Optional labeled-only inverse-frequency sampling with replacement; not the default protocol')
    p.add_argument('--vit-finetune',action='store_true',help='DINOv2 only: unfreeze pretrained ViT (use batch 4-8 and a low LR); default is frozen linear probe')
    return p

if __name__=='__main__': run(parser().parse_args())
