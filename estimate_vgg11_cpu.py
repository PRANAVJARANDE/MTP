"""Forecast the single-mode CPU run from its real end-to-end proof measurement."""
import argparse
import json
from pathlib import Path
from src.experiments.vgg11_zk_runner import read_config
from src.models.vgg11_fixedpoint import PROFILE
from src.experiments.artifacts import write_json


def forecast(measured,cfg,clients):
    group=measured/f"seed-{cfg['seed']}"/'zkvfl'
    saved=json.loads((group/'checkpoint.json').read_text())
    if saved.get('profile')!=PROFILE or saved.get('learning_only') or saved.get('completed_rounds',0)<1:raise ValueError('need a real completed ZK round')
    rows=[row for row in saved['metrics'] if row['round']>0]
    audits=[a for path in group.glob('round-*.audit.json') for a in json.loads(path.read_text())]
    if not audits or not all(a['accepted'] for a in audits):raise ValueError('calibration includes failed or missing proofs')
    for name in ('train_samples','validation_samples','num_clients','local_epochs','dirichlet_alpha','proof_sample_count','layer_threshold'):
        if saved['config'][name]!=cfg[name]:raise ValueError('calibration workload mismatch: '+name)
    gen=sum(a['proof_generation_seconds'] for a in audits)/len(audits)
    setup=sum(a['proof_setup_seconds'] for a in audits)/len(audits)
    verify=sum(a['verification_seconds'] for a in audits)/len(audits)
    nonproof=sum(r['wall_seconds']-r['proof_generation_seconds']-r['verification_seconds'] for r in rows)/len(rows)
    replay_per_audit=sum(r['replay_seconds'] for r in rows)/len(audits)
    observed_clients=len(audits)/len(rows)
    nonproof+=max(0,clients-observed_clients)*replay_per_audit
    total=cfg['num_rounds']*clients
    warm=max(0,gen-setup)+verify
    minimum=cfg['num_rounds']*nonproof+total*warm+setup
    maximum=cfg['num_rounds']*nonproof+total*(gen+verify)
    return dict(selected_clients_per_round=clients,rounds=cfg['num_rounds'],estimated_proofs=total,
                mean_generation_seconds=gen,mean_setup_seconds=setup,mean_verification_seconds=verify,
                nonproof_seconds_per_round=nonproof,estimated_hours_with_key_reuse=minimum/3600,
                estimated_hours_if_every_proof_needs_setup=maximum/3600,
                sensitivity_hours=[minimum*.75/3600,maximum*1.25/3600],
                limitation='Approximate: sampled layers change the circuit size; cache evictions, CPU load and the larger final test evaluation/export affect runtime. The range is not a confidence interval.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/vgg11_zk_40.json')
    p.add_argument('--measurement',type=Path,default=Path('outputs/vgg11_zk/one_round_validation'))
    args=p.parse_args();cfg=read_config(args.config)
    candidates=[forecast(args.measurement,cfg,k) for k in range(1,cfg['num_clients']+1)]
    report=dict(profile=PROFILE,measurement=str(args.measurement.resolve()),current_configuration=candidates[cfg['selected_clients_per_round']-1],candidates=candidates)
    write_json(Path('outputs/vgg11_zk/runtime_estimate.json'),report)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
