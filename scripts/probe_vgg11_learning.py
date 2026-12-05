"""Bounded FL learning pilot on a training holdout; no proof/accuracy claim."""
import json
from pathlib import Path
import sys
import time
import argparse
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.models.vgg11_fixedpoint import CifarCompactVGG11, PROFILE
from src.data.cifar import load_cifar, dirichlet_partition, stratified_indices
from src.proofs.vgg11_protocol import training_schedule

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--head-multiplier',type=float,default=1.)
    parser.add_argument('--rounds',type=int,default=15)
    parser.add_argument('--conv-multiplier',type=float,default=1.)
    parser.add_argument('--learning-denominator',type=int,default=128)
    parser.add_argument('--train-samples',type=int,default=1200)
    parser.add_argument('--alpha',type=float,default=1.)
    args=parser.parse_args()
    import src.models.vgg11_fixedpoint as model_module
    model_module.LEARNING_RATE_DENOMINATOR=args.learning_denominator
    dataset = load_cifar('cifar10','data',download=False,train_samples=args.train_samples,test_samples=10)
    validation = stratified_indices(dataset.y_train,200,104)
    train = np.setdiff1d(np.arange(args.train_samples), validation)
    x = CifarCompactVGG11.preprocess(dataset.x_train[train]); y = dataset.y_train[train]
    vx = CifarCompactVGG11.preprocess(dataset.x_train[validation]); vy=dataset.y_train[validation]
    partitions=dirichlet_partition(y,4,args.alpha,7)
    model=CifarCompactVGG11(convolution_gain=1.,head_gain=.1)
    params=np.asarray(model.get_flat_params());params[996:1156]=np.rint(params[996:1156]*args.head_multiplier).astype(np.int64)
    for _,_,_,start,bias,conv,_ in __import__('src.models.vgg11_fixedpoint',fromlist=['SPECS']).SPECS:
        if conv:params[start:bias]=np.rint(params[start:bias]*args.conv_multiplier).astype(np.int64)
    model.set_flat_params(params)
    report={'profile':PROFILE,'scope':'training holdout pilot only, no ZK proofs','rounds':[]}
    start=time.perf_counter()
    report['head_initialization_multiplier']=args.head_multiplier
    report['convolution_initialization_multiplier']=args.conv_multiplier
    report['learning_rate_denominator']=args.learning_denominator
    report.update(train_images=len(y),validation_images=len(vy),dirichlet_alpha=args.alpha)
    for r in range(args.rounds+1):
        if r:
            finals=[]
            for client, ids in enumerate(partitions):
                local=CifarCompactVGG11(params=model.get_flat_params())
                for sample in training_schedule(len(ids),1,7+r*1000+client):
                    local.train_step(x[ids[sample]],int(y[ids[sample]]))
                finals.append(local.get_flat_params())
            weights=np.asarray([len(ids) for ids in partitions])
            model.set_flat_params(np.sum(np.asarray(finals)*weights[:,None],axis=0)//len(y))
        loss,accuracy=model.evaluate(vx,vy)
        row={'round':r,'loss':loss,'accuracy':accuracy,'predicted_classes':np.unique(model.predict(vx)).tolist(),'elapsed_seconds':time.perf_counter()-start}
        report['rounds'].append(row)
        print(row,flush=True)
        output=Path(f'outputs/vgg11_zk/learning_pilot_head_{args.head_multiplier}_conv_{args.conv_multiplier}_lr_{args.learning_denominator}_n_{args.train_samples}_alpha_{args.alpha}');output.mkdir(parents=True,exist_ok=True)
        (output/'pilot.json').write_text(json.dumps(report,indent=2))
        np.save(output/'params.npy',model.get_flat_params())

if __name__=='__main__':main()
