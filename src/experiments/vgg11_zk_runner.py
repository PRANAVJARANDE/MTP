"""Single-mode compact VGG11 federated training with sampled recursive ZK audits."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import threading
import numpy as np
from src.models.vgg11_fixedpoint import CifarCompactVGG11, PROFILE, LAYER_INDICES, PARAMETER_COUNT, SCALE
from src.data.cifar import load_cifar, dirichlet_partition, stratified_indices
from src.proofs.cifar_nova import CifarNovaBackend
from src.proofs.vgg11_protocol import register_dataset, training_schedule, commit_training, make_challenge
from src.defenses.anomaly import AnomalyTracker
from src.defenses.sampling import VerificationSampler, select_sample_ids
from src.defenses.randomness import SecureGenerator
from src.defenses.layer_selection import layer_importance_from_gradients, select_layers
from src.experiments.artifacts import write_json
from src.experiments.cifar_reporting import resource_snapshot, classification_stats, export_excel


DEFAULTS=dict(seed=7,train_samples=1200,validation_samples=200,test_samples=1000,num_clients=4,
              num_rounds=40,local_epochs=1,selected_clients_per_round=1,proof_sample_count=2,
              dirichlet_alpha=1.0,layer_threshold=.15,anomaly_decay=.7,pass_probability_decay=.6,
              cpu_threads=4,data_dir='data',output_dir='outputs/vgg11_zk/rounds_40_rerun',export_excel=True,
              validation_backtracking=True,require_learning_gate=True,
              assumed_bad_sample_fraction=.5,target_miss_probability=.25)


def read_config(path):
    raw=json.loads(Path(path).read_text(encoding='utf-8'))
    if set(raw)-set(DEFAULTS):raise ValueError('unknown VGG configuration keys: '+str(set(raw)-set(DEFAULTS)))
    c=dict(DEFAULTS,**raw)
    for name in ('seed','train_samples','validation_samples','test_samples','num_clients','num_rounds','local_epochs','selected_clients_per_round','proof_sample_count','cpu_threads'):
        if type(c[name]) is not int or c[name] < (0 if name=='seed' else 1):raise ValueError('invalid '+name)
    if c['train_samples']<c['validation_samples']+10*c['num_clients'] or c['validation_samples']<10 or c['test_samples']<10:raise ValueError('insufficient training/validation/test images')
    if c['selected_clients_per_round']>c['num_clients'] or c['proof_sample_count']>8:raise ValueError('invalid audit budget')
    for name in ('dirichlet_alpha','layer_threshold','anomaly_decay','pass_probability_decay','assumed_bad_sample_fraction','target_miss_probability'):
        value=c[name]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError('invalid '+name)
    if c['dirichlet_alpha']<=0 or not 0<=c['layer_threshold']<=1 or not 0<=c['anomaly_decay']<1 or not 0<c['pass_probability_decay']<=1:raise ValueError('invalid sampling/partition parameters')
    audit_sample_budget(c['assumed_bad_sample_fraction'],c['target_miss_probability'],c['proof_sample_count'])
    for name in ('export_excel','validation_backtracking','require_learning_gate'):
        if type(c[name]) is not bool:raise ValueError('invalid '+name)
    return c


def audit_sample_budget(bad_fraction, miss_probability, maximum):
    """k=ceil(log(delta)/log(1-f)); conditional on errors in checked layers.

    Identities are sampled without replacement, with a uniform epoch occurrence
    per identity. Equal visits per identity make (1-f)^k a conservative miss
    bound (elementary symmetric means), even if bad steps span epochs. It is
    not a guarantee that a malicious client is selected or its bad layer checked.
    """
    if not 0<bad_fraction<1 or not 0<miss_probability<1:raise ValueError('sampling fractions must lie strictly between zero and one')
    k=math.ceil(math.log(miss_probability)/math.log1p(-bad_fraction))
    if k>maximum:raise ValueError(f'audit target needs {k} samples, exceeding proof_sample_count={maximum}')
    return k


def layers(params):
    p=np.asarray(params,dtype=np.float64)
    return {name:p[list(indices)] for name,indices in LAYER_INDICES.items()}


def backtrack(initial, candidate, images, labels, enabled=True):
    """Validation alone chooses the server step. Official test data never enter."""
    base=CifarCompactVGG11(params=initial)
    old_loss,old_accuracy=base.evaluate(images,labels)
    records=[]
    for denominator in ((1,2,4,8) if enabled else (1,)):
        proposed=np.asarray(initial)+(np.asarray(candidate)-np.asarray(initial))//denominator
        model=CifarCompactVGG11(params=proposed)
        loss,accuracy=model.evaluate(images,labels)
        accepted=not enabled or (accuracy>=old_accuracy and loss<old_loss)
        records.append(dict(step_fraction=1/denominator,validation_loss=loss,validation_accuracy=accuracy,accepted=accepted))
        if accepted:return model,records
    return base,records


class VGGExperiment:
    def __init__(self,cfg,backend,dataset,*,resume=False,learning_only=False):
        self.cfg,self.backend,self.learning_only=cfg,backend,learning_only
        self.root=Path(cfg['output_dir']);self.group=self.root/f"seed-{cfg['seed']}"/'zkvfl'
        self.group.mkdir(parents=True,exist_ok=True)
        hold=stratified_indices(dataset.y_train,cfg['validation_samples'],cfg['seed']+97)
        train=np.setdiff1d(np.arange(len(dataset.y_train)),hold)
        self.x=CifarCompactVGG11.preprocess(dataset.x_train[train]);self.y=dataset.y_train[train]
        self.vx=CifarCompactVGG11.preprocess(dataset.x_train[hold]);self.vy=dataset.y_train[hold]
        self.tx=CifarCompactVGG11.preprocess(dataset.x_test);self.ty=dataset.y_test
        self.class_names=dataset.class_names
        self.parts=dirichlet_partition(self.y,cfg['num_clients'],cfg['dirichlet_alpha'],cfg['seed'])
        self.clients=[(self.x[ids],self.y[ids]) for ids in self.parts]
        self.model=CifarCompactVGG11(cfg['seed'])
        self.tracker=AnomalyTracker(cfg['num_clients'],cfg['anomaly_decay'])
        self.sampler=VerificationSampler(cfg['num_clients'],cfg['selected_clients_per_round'],pass_probability_decay=cfg['pass_probability_decay'])
        self.secure=SecureGenerator();self.metrics=[];self.completed=0;self.private={}
        self.fingerprint=hashlib.sha256(dataset.x_train.tobytes()+dataset.y_train.tobytes()+dataset.x_test.tobytes()+dataset.y_test.tobytes()).hexdigest()
        checkpoint=self.group/'checkpoint.json'
        if checkpoint.exists():
            if not resume:raise ValueError('output already has a checkpoint; use --resume or a fresh output directory')
            saved=json.loads(checkpoint.read_text())
            old_cfg=dict(DEFAULTS,**saved.get('config',{}))
            # Extending only the round budget preserves the completed experiment.
            compatible=all(old_cfg[k]==cfg[k] for k in DEFAULTS if k!='num_rounds') and cfg['num_rounds']>=old_cfg['num_rounds']
            if not compatible or saved.get('profile')!=PROFILE or saved.get('dataset_sha256')!=self.fingerprint or saved.get('learning_only')!=learning_only:raise ValueError('resume profile/configuration/dataset/scope mismatch')
            self.completed=saved['completed_rounds'];self.metrics=saved['metrics']
            if type(self.completed) is not int or not 0<=self.completed<=cfg['num_rounds'] or len(self.metrics)!=self.completed+1 or any(row.get('round')!=i for i,row in enumerate(self.metrics)):raise ValueError('invalid checkpoint rounds')
            for row in self.metrics:
                if row.get('profile')!=PROFILE or row.get('mode')!='zkvfl' or row.get('seed')!=cfg['seed']:raise ValueError('checkpoint metric identity mismatch')
                for key in ('validation_accuracy','validation_loss') + (() if learning_only else ('test_accuracy','test_loss')):
                    value=row.get(key)
                    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0 or (key.endswith('accuracy') and value>1):raise ValueError('invalid checkpoint '+key)
            for name in ('anomaly_scores','probability_multipliers'):
                values=saved.get(name)
                if not isinstance(values,dict) or set(values)!={str(i) for i in range(cfg['num_clients'])} or any(
                    isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in values.values()):raise ValueError('invalid checkpoint '+name)
            if any(not 0<v<=1 for v in saved['probability_multipliers'].values()):raise ValueError('invalid checkpoint probability multipliers')
            self.model.set_flat_params(saved['global_params'])
            self.tracker.scores={int(k):v for k,v in saved['anomaly_scores'].items()}
            self.sampler.probability_multipliers={int(k):v for k,v in saved['probability_multipliers'].items()}
        write_json(self.group/'client_data.json',[dict(client_id=i,sample_count=len(y),initially_malicious=False,
                    **{f'class_{k}':int(np.sum(y==k)) for k in range(10)}) for i,(_,y) in enumerate(self.clients)])
        write_json(self.root/'manifest.json',dict(profile=PROFILE,config=dict(cfg,num_malicious_clients=0,run_mode='zkvfl'),
                   architecture=dict(name='Reduced-width VGG11',parameters=PARAMETER_COUNT,convolutions=8,dense_layers=3,channels=[1,2,2,2,4,4,4,4],dense_widths=[16,16,10]),
                   initialization=dict(convolution_he_gain=1.5,head_xavier_gain=1.0,hidden_bias=SCALE//64),
                   native_prover=None if learning_only else dict(info=backend.info,binary_sha256=hashlib.sha256(backend.executable.read_bytes()).hexdigest()),
                   source=dataset.source_url,archive_md5=dataset.archive_md5,subset_sha256=self.fingerprint,
                   preprocessing='Native RGB 32x32, CHW signed Q65536 pixels in [-1,1]; no augmentation',
                   train_archive_indices=dataset.train_indices[train].tolist(),validation_archive_indices=dataset.train_indices[hold].tolist(),
                   test_archive_indices=dataset.test_indices.tolist(),learning_only=learning_only,
                   scope='Sampled steps/layers are proven; aggregate, metrics and unselected computation are outside the circuit'))

    def status(self,phase,**values):
        write_json(self.root/'status.json',dict(state='running',phase=phase,pid=os.getpid(),
                   native_pid=None if self.learning_only else self.backend.process.pid,completed_rounds=self.completed,
                   configured_rounds=self.cfg['num_rounds'],updated_utc=datetime.now(timezone.utc).isoformat(),**values))

    def metric(self,r,**extra):
        # Learning pilot uses training holdout only. Official test is untouched.
        loss,acc=self.model.evaluate(self.vx if self.learning_only else self.tx,self.vy if self.learning_only else self.ty)
        vl,va=self.model.evaluate(self.vx,self.vy)
        row=dict(round=r,seed=self.cfg['seed'],mode='zkvfl',profile=PROFILE,test_loss=None if self.learning_only else loss,
                 test_accuracy=None if self.learning_only else acc,validation_loss=vl,validation_accuracy=va,
                 wall_seconds=0.,training_seconds=0.,commitment_seconds=0.,replay_seconds=0.,proof_generation_seconds=0.,
                 proof_setup_seconds=0.,verification_seconds=0.,evaluation_seconds=0.,proof_count=0,proof_bytes=0,audit_count=0,
                 accepted_clients=[],selected_clients=[],rejected_clients=[],reformed_clients=[],
                 predicted_classes=np.unique(self.model.predict(self.vx)).tolist(),step_fraction=0.,
                 **self.model.activation_diagnostics(self.vx[:min(64,len(self.vx))]))
        row.update(extra)
        return row

    def save(self):
        write_json(self.group/'checkpoint.json',dict(profile=PROFILE,mode='zkvfl',seed=self.cfg['seed'],config=self.cfg,
                   completed_rounds=self.completed,global_params=self.model.get_flat_params(),metrics=self.metrics,
                   anomaly_scores=self.tracker.scores,probability_multipliers=self.sampler.probability_multipliers,
                   dataset_sha256=self.fingerprint,learning_only=self.learning_only))
        keys=list(dict.fromkeys(k for row in self.metrics for k in row))
        with (self.group/'metrics.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
            writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in self.metrics)

    def round(self,r):
        c=self.cfg;started=time.perf_counter();utc=datetime.now(timezone.utc).isoformat()
        before=resource_snapshot(None if self.learning_only else self.backend.process.pid)
        initial=self.model.get_flat_params();finals={};schedules={};submissions={};importance={}
        remnants=list(self.group.glob(f'round-{r:03d}-client-*.*.json'))
        audit_path=self.group/f'round-{r:03d}.audit.json'
        if audit_path.exists():remnants.append(audit_path)
        if remnants:
            history=self.group/'interrupted-attempts'/str(time.time_ns());history.mkdir(parents=True)
            for path in remnants:path.rename(history/path.name)
        train_time=commit_time=0.
        for client,(x,y) in enumerate(self.clients):
            self.status('client_training',round=r,client_id=client)
            schedule=training_schedule(len(y),c['local_epochs'],c['seed']+1000*r+client);schedules[client]=schedule
            local=CifarCompactVGG11(params=initial);grad_sum=np.zeros(PARAMETER_COUNT,dtype=np.int64)
            timing=[0.]
            def stream():
                for step,sample in enumerate(schedule):
                    t=time.perf_counter();trace=local.train_step(x[sample],int(y[sample]),sample_id=sample,step_index=step)
                    grad_sum[:]+=local.last_gradients;timing[0]+=time.perf_counter()-t
                    yield trace
            t=time.perf_counter()
            if self.learning_only:
                for _ in stream():pass
            else:
                submissions[client]=commit_training(self.backend,self.private[client],r,stream(),expected_steps=len(schedule))
                # Replay only requested steps; no full history of private models is retained.
                def replay(indices, x=x,y=y,schedule=schedule,initial=initial):
                    model=CifarCompactVGG11(params=initial);wanted=set(indices);found={}
                    for step,sample in enumerate(schedule):
                        trace=model.train_step(x[sample],int(y[sample]),sample_id=sample,step_index=step)
                        if step in wanted:found[step]=trace
                        if step==max(wanted):break
                    return [found[index] for index in indices]
                self.private[client].trace_provider=replay
            train_time+=timing[0];commit_time+=max(0.,time.perf_counter()-t-timing[0])
            finals[client]=local.get_flat_params()
            importance[client]=layer_importance_from_gradients(layers(grad_sum))
        counts={i:len(y) for i,(_,y) in enumerate(self.clients)}
        scores=self.tracker.update(layers(initial),{i:layers(p) for i,p in finals.items()},counts)
        selected,weights=([],{}) if self.learning_only else self.sampler.select(scores,round_index=r,rng=self.secure)
        records=[];gen=ver=setup=replay_time=0.;proof_bytes=0
        for client in selected:
            checked=select_layers(importance[client],c['layer_threshold'])
            sample_budget=audit_sample_budget(c['assumed_bad_sample_fraction'],c['target_miss_probability'],c['proof_sample_count'])
            if counts[client]<sample_budget:raise RuntimeError('client has too few distinct samples for the configured miss bound')
            samples=select_sample_ids(counts[client],sample_budget,self.secure)
            expected,steps=make_challenge(self.backend,self.private[client].registration,submissions[client],global_params=initial,
                                        round_index=r,expected_schedule=schedules[client],selected_layers=checked,selected_samples=samples,rng=self.secure)
            stem=self.group/f'round-{r:03d}-client-{client:03d}'
            write_json(stem.with_suffix('.request.json'),expected)
            t=time.perf_counter();witnesses=self.private[client].proof_witnesses(steps);replay_time+=time.perf_counter()-t
            print(f'[VGG11 ZK] round {r}: client {client}, {len(steps)} folded steps, layers {checked}',flush=True)
            self.status('proving',round=r,client_id=client,selected_layers=checked,audited_steps=len(steps))
            t=time.perf_counter();proof=self.backend.prove(expected,witnesses);generation=time.perf_counter()-t;gen+=generation
            del witnesses
            write_json(stem.with_suffix('.proof.json'),proof)
            self.status('verifying',round=r,client_id=client)
            t=time.perf_counter();accepted=self.backend.verify(expected,proof);verification=time.perf_counter()-t;ver+=verification
            if not accepted:raise RuntimeError(f'Honest VGG11 proof failed for client {client}; round not aggregated')
            self.sampler.update_after_verification({client:True});setup+=proof['setup_seconds'];proof_bytes+=proof['proof_bytes']
            records.append(dict(client_id=client,sample_ids=samples,step_indices=list(steps),selected_layers=checked,layer_importance=importance[client],
                                sampling_probability=weights[client],sampling_interpretation='initial normalized draw weight, not inclusion probability',
                                anomaly_score=scores[client],accepted=True,actually_attacking=False,initially_malicious=False,error=None,
                                assumed_bad_sample_fraction=c['assumed_bad_sample_fraction'],conditional_miss_bound=(1-c['assumed_bad_sample_fraction'])**sample_budget,
                                client_sample_count=counts[client],local_training_steps=len(schedules[client]),
                                proof_generation_seconds=generation,proof_setup_seconds=proof['setup_seconds'],verification_seconds=verification,
                                proof_bytes=proof['proof_bytes'],constraints=proof['constraints']))
        if not self.learning_only:write_json(self.group/f'round-{r:03d}.audit.json',records)
        total=sum(counts.values())
        self.status('aggregation_and_evaluation',round=r)
        candidate=np.sum(np.asarray([finals[i] for i in range(c['num_clients'])],dtype=np.int64)*np.asarray(list(counts.values()))[:,None],axis=0)//total
        self.model,attempts=backtrack(initial,candidate,self.vx,self.vy,c['validation_backtracking'])
        evaluation_start=time.perf_counter()
        row=self.metric(r,training_seconds=train_time,commitment_seconds=commit_time,replay_seconds=replay_time,
                        proof_generation_seconds=gen,proof_setup_seconds=setup,verification_seconds=ver,proof_count=len(records),
                        proof_bytes=proof_bytes,audit_count=len(records),accepted_clients=list(finals),selected_clients=selected,
                        step_fraction=next((a['step_fraction'] for a in attempts if a['accepted']),0.),backtracking=attempts,
                        sampling_weights=weights,anomaly_scores=scores,layer_importance=importance,
                        started_utc=utc)
        row['evaluation_seconds']=time.perf_counter()-evaluation_start
        row['finished_utc']=datetime.now(timezone.utc).isoformat()
        after=resource_snapshot(None if self.learning_only else self.backend.process.pid)
        row['wall_seconds']=time.perf_counter()-started
        for name,value in after.items():row[name]=max(0,value-before.get(name,0)) if name.endswith('_cpu_seconds') else value
        print(f"[VGG11 {'learning pilot' if self.learning_only else 'ZK'}] round {r}: validation={row['validation_accuracy']:.1%}, test={row['test_accuracy']}, step={row['step_fraction']}",flush=True)
        return row

    def run(self):
        if not self.metrics:self.metrics=[self.metric(0)];self.save()
        if not self.learning_only and self.completed<self.cfg['num_rounds']:
            self.status('dataset_commitments')
            t=time.perf_counter()
            self.private={i:register_dataset(self.backend,i,x,y) for i,(x,y) in enumerate(self.clients)}
            write_json(self.group/f'registrations-{time.time_ns()}.json',dict(profile=PROFILE,commitments={i:p.registration.commitments for i,p in self.private.items()},registration_seconds=time.perf_counter()-t))
        for r in range(self.completed+1,self.cfg['num_rounds']+1):
            row=self.round(r);self.metrics.append(row);self.completed=r;self.save()
            self.status('round_completed',round=r,test_accuracy=row['test_accuracy'],validation_accuracy=row['validation_accuracy'])
        if not self.learning_only:
            self.status('final_classification')
            write_json(self.group/'classification.json',dict(train=classification_stats(self.model,self.x,self.y,self.class_names),
                       validation=classification_stats(self.model,self.vx,self.vy,self.class_names),
                       test=classification_stats(self.model,self.tx,self.ty,self.class_names)))
        return self.metrics


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/vgg11_zk_40.json')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--learning-only',action='store_true',help='Training holdout pilot, with no proofs; never a final ZK result')
    args=parser.parse_args(argv);cfg=read_config(args.config)
    root=Path(cfg['output_dir']);root.mkdir(parents=True,exist_ok=True)
    lock=root/'run.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('run.lock exists; inspect the worker before removing a stale lock')
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    start=time.perf_counter()
    try:
        if args.learning_only and cfg['export_excel']:raise ValueError('learning-only pilot must set export_excel=false')
        if not args.learning_only:
            evidence=Path('outputs/vgg11_zk/validation/verification.json')
            proof_gate=json.loads(evidence.read_text()) if evidence.is_file() else {}
            if proof_gate.get('profile')!=PROFILE or not proof_gate.get('real_proof') or not proof_gate.get('tampered_proof_and_statement_rejected'):raise RuntimeError('Run python check_vgg11_zk.py --prove before starting this ZK experiment')
            if cfg['require_learning_gate']:
                gate_path=Path('outputs/vgg11_zk/learning_gate.json')
                gate=json.loads(gate_path.read_text()) if gate_path.is_file() else {}
                if gate.get('profile')!=PROFILE or not gate.get('passed'):raise RuntimeError('Learning gate has not passed; a long proof run is disabled')
                for key in ('seed','train_samples','validation_samples','num_clients','local_epochs','dirichlet_alpha','validation_backtracking'):
                    if gate.get('config',{}).get(key)!=cfg[key]:raise RuntimeError('Learning gate configuration mismatch: '+key)
                write_json(root/'learning_preflight.json',gate)
        os.environ['RAYON_NUM_THREADS']=str(cfg['cpu_threads'])
        data=load_cifar('cifar10',cfg['data_dir'],download=False,train_samples=cfg['train_samples'],test_samples=cfg['test_samples'],seed=cfg['seed'])
        if args.learning_only:
            experiment=VGGExperiment(cfg,None,data,resume=args.resume,learning_only=True);metrics=experiment.run()
            final=metrics[-1];initial=metrics[0]
            gate=dict(profile=PROFILE,config=cfg,scope='Training holdout pilot only, no proofs or official test evaluation',
                      initial_accuracy=initial['validation_accuracy'],final_accuracy=final['validation_accuracy'],rounds=metrics,
                      passed=bool(final['validation_accuracy']>=.15 and final['validation_accuracy']>=initial['validation_accuracy']+.03 and
                                  final['validation_loss']<initial['validation_loss'] and len(final['predicted_classes'])>=3))
            write_json(root/'learning_gate.json',gate)
        else:
            with CifarNovaBackend(profile=PROFILE) as backend:
                stopped=threading.Event()
                def monitor():
                    while not stopped.wait(30):
                        write_json(root/'resources_latest.json',dict(updated_utc=datetime.now(timezone.utc).isoformat(),
                                   elapsed_seconds=time.perf_counter()-start,**resource_snapshot(backend.process.pid)))
                watcher=threading.Thread(target=monitor,daemon=True);watcher.start()
                try:
                    experiment=VGGExperiment(cfg,backend,data,resume=args.resume)
                    if experiment.completed<cfg['num_rounds']:
                        (root/'completed.json').unlink(missing_ok=True);(root/'report_completed.json').unlink(missing_ok=True)
                    metrics=experiment.run()
                finally:stopped.set();watcher.join()
            write_json(root/'completed.json',dict(profile=PROFILE,completed_rounds=experiment.completed,modes=['zkvfl'],wall_seconds=time.perf_counter()-start))
            if cfg['export_excel']:
                write_json(root/'status.json',dict(state='running',phase='excel_export',completed_rounds=experiment.completed))
                workbook=export_excel(root)
                write_json(root/'report_completed.json',dict(workbook=str(workbook),profile=PROFILE))
        write_json(root/'status.json',dict(state='completed',profile=PROFILE,learning_only=args.learning_only,
                   completed_rounds=experiment.completed,elapsed_seconds=time.perf_counter()-start))
        return 0
    except Exception as exc:
        write_json(root/'failed.json',dict(error=str(exc),checkpoint=str(root/f"seed-{cfg['seed']}"/'zkvfl'/'checkpoint.json'),elapsed_seconds=time.perf_counter()-start))
        write_json(root/'status.json',dict(state='failed',error=str(exc),elapsed_seconds=time.perf_counter()-start))
        raise
    finally:lock.unlink(missing_ok=True)
