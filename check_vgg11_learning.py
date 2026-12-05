"""Validate measured, training-only learning pilot evidence for the 40-round config.

This checks learning, not cryptographic correctness. No official test image is
evaluated. The independently saved pilot parameters must reproduce its metrics.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from src.models.vgg11_fixedpoint import CifarCompactVGG11, PROFILE
from src.data.cifar import load_cifar, stratified_indices
from src.experiments.vgg11_zk_runner import read_config
from src.experiments.artifacts import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/vgg11_zk_40.json')
    parser.add_argument('--pilot',type=Path,default=Path('outputs/vgg11_zk/learning_pilot_head_10.0_conv_1.5_lr_128_n_4200_alpha_10.0'))
    args=parser.parse_args();cfg=read_config(args.config)
    pilot=json.loads((args.pilot/'pilot.json').read_text())
    if (pilot.get('profile')!=PROFILE or cfg['seed']!=7 or cfg['validation_backtracking'] or cfg['num_clients']!=4 or cfg['local_epochs']!=1
        or pilot.get('head_initialization_multiplier')!=10. or pilot.get('convolution_initialization_multiplier')!=1.5
        or pilot.get('learning_rate_denominator')!=128 or pilot.get('train_images')!=cfg['train_samples']-cfg['validation_samples']
        or pilot.get('validation_images')!=cfg['validation_samples'] or pilot.get('dirichlet_alpha')!=cfg['dirichlet_alpha']):
        raise ValueError('pilot does not match the selected learning configuration')
    rows=pilot['rounds']
    if len(rows)<6 or any(row['round']!=i for i,row in enumerate(rows)):raise ValueError('insufficient/invalid pilot rounds')
    data=load_cifar('cifar10',cfg['data_dir'],download=False,train_samples=cfg['train_samples'],test_samples=10,seed=cfg['seed'])
    hold=stratified_indices(data.y_train,cfg['validation_samples'],cfg['seed']+97)
    x=CifarCompactVGG11.preprocess(data.x_train[hold]);y=data.y_train[hold]
    model=CifarCompactVGG11(params=np.load(args.pilot/'params.npy',allow_pickle=False))
    loss,accuracy=model.evaluate(x,y)
    classes=np.unique(model.predict(x)).tolist()
    if abs(loss-rows[-1]['loss'])>1e-12 or accuracy!=rows[-1]['accuracy'] or classes!=rows[-1]['predicted_classes']:
        raise ValueError('saved parameters do not reproduce pilot measurements')
    cfg=dict(cfg,num_rounds=rows[-1]['round'])
    gate=dict(profile=PROFILE,config=cfg,scope='Training holdout pilot only; no proofs or official test evaluation',
              pilot=str(args.pilot.resolve()),initial_accuracy=rows[0]['accuracy'],final_accuracy=accuracy,
              final_loss=loss,initial_loss=rows[0]['loss'],predicted_classes=classes,
              rounds=[dict(row,validation_accuracy=row['accuracy'],validation_loss=row['loss']) for row in rows],
              train_images=cfg['train_samples']-len(hold),validation_images=len(hold),
              train_archive_indices=np.setdiff1d(data.train_indices,data.train_indices[hold]).tolist(),
              validation_archive_indices=data.train_indices[hold].tolist(),
              parameters_sha256=hashlib.sha256((args.pilot/'params.npy').read_bytes()).hexdigest(),
              independently_reevaluated=True,
              passed=bool(accuracy>=.15 and accuracy>=rows[0]['accuracy']+.03 and loss<rows[0]['loss'] and len(classes)>=3))
    write_json(Path('outputs/vgg11_zk/learning_gate.json'),gate)
    print(json.dumps({k:gate[k] for k in ('passed','initial_accuracy','final_accuracy','final_loss','predicted_classes')}))
    return 0 if gate['passed'] else 2

if __name__=='__main__':raise SystemExit(main())
