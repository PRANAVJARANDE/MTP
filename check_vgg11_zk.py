"""Independent integer/circuit checks and optional real two-step recursive ZK proof."""
import argparse
import copy
import json
import time
import threading
import hashlib
from pathlib import Path
from src.models.vgg11_fixedpoint import CifarCompactVGG11, PROFILE, SPECS
from src.data.cifar import load_cifar
from src.proofs.cifar_nova import CifarNovaBackend
from src.experiments.artifacts import write_json
from src.experiments.cifar_reporting import resource_snapshot


def fixture(backend, steps=2):
    data=load_cifar('cifar10','data',download=False,train_samples=10,test_samples=10)
    x=CifarCompactVGG11.preprocess(data.x_train)
    model=CifarCompactVGG11()
    witnesses=[];queue=[]
    for i in range(steps):
        trace=model.train_step(x[i],int(data.y_train[i]),sample_id=i,step_index=i)
        w=dict(trace=trace.to_dict(),data_salt='123',before_salt='456',after_salt='789')
        dc,bc,ac=backend.commit_batch([
            dict(domain='data',salt=w['data_salt'],values=[i]+list(trace.input)+[trace.label]),
            dict(domain='checkpoint',salt=w['before_salt'],values=[i]+list(trace.before_params)),
            dict(domain='checkpoint',salt=w['after_salt'],values=[i+1]+list(trace.after_params))])
        queue.append(dict(sample_id=i,step_index=i,data_commit=dc,before_commit=bc,after_commit=ac))
        witnesses.append(w)
    return dict(context='123456',masks=[True]*11,queue=queue,circuit_profile=PROFILE),witnesses


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prove',action='store_true')
    parser.add_argument('--output',type=Path,default=Path('outputs/vgg11_zk/validation'))
    args=parser.parse_args()
    start=time.perf_counter()
    checks=[]
    with CifarNovaBackend(profile=PROFILE) as backend:
        expected,witnesses=fixture(backend)
        for layers in ([True]*11, [True]+[False]*10, [False]*10+[True]):
            request=copy.deepcopy(expected);request['masks']=layers
            result=backend.check(request,witnesses)
            checks.append(dict(name='honest mask '+str(layers),**result))
            assert result['valid'], checks[-1]
            print(checks[-1],flush=True)
        # Recommit forged updates: detects broken training even with matching hashes.
        for name, _, _, start_index, _, _, _ in SPECS:
            changed=copy.deepcopy(witnesses[:1])
            changed[0]['trace']['after_params'][start_index]+=1
            request=copy.deepcopy(expected);request['queue']=request['queue'][:1]
            request['queue'][0]['after_commit']=backend.commit_batch([dict(domain='checkpoint',salt='789',values=[1]+changed[0]['trace']['after_params'])])[0]
            result=backend.check(request,changed)
            assert not result['valid'], f'forgery accepted in {name}'
            checks.append(dict(name='forged update '+name,rejected=True))
        tampered=copy.deepcopy(witnesses);tampered[0]['trace']['input'][50]+=1
        assert not backend.check(expected,tampered)['valid']
        checks.append(dict(name='changed registered image',rejected=True))
        report=dict(profile=PROFILE,checks=checks,real_proof=False)
        if args.prove:
            print('Generating real two-step Nova/Spartan proof',flush=True)
            stopped=threading.Event()
            def monitor():
                while not stopped.wait(30):
                    measured=resource_snapshot(backend.process.pid)
                    write_json(args.output/'benchmark_status.json',dict(state='proving',elapsed_seconds=time.perf_counter()-start,resources=measured))
                    print('Proof benchmark resources: '+json.dumps(measured),flush=True)
            watcher=threading.Thread(target=monitor,daemon=True);watcher.start()
            try:proof=backend.prove(expected,witnesses)
            finally:stopped.set();watcher.join()
            assert backend.verify(expected,proof)
            verify_seconds=backend.last_verify_seconds
            for kind in ('context','commitment','queue','proof'):
                changed=copy.deepcopy(expected);artifact=copy.deepcopy(proof)
                if kind=='context':changed['context']='123457'
                elif kind=='commitment':changed['queue'][0]['after_commit']='7'
                elif kind=='queue':changed['queue'].reverse()
                else:artifact['proof']='AAAA'+artifact['proof'][4:]
                assert not backend.verify(changed,artifact),kind
            report.update(real_proof=True,steps=proof['steps'],proof_bytes=proof['proof_bytes'],constraints=proof['constraints'],
                          setup_seconds=proof['setup_seconds'],prove_seconds=proof['prove_seconds'],verify_seconds=verify_seconds,
                          tampered_proof_and_statement_rejected=True,resources=resource_snapshot(backend.process.pid))
            write_json(args.output/'recursive.request.json',expected)
            write_json(args.output/'recursive.proof.json',proof)
        report['wall_seconds']=time.perf_counter()-start
        report['native_binary_sha256']=hashlib.sha256(backend.executable.read_bytes()).hexdigest()
        write_json(args.output/'verification.json',report)
        print(json.dumps(report),flush=True)

if __name__=='__main__':main()
