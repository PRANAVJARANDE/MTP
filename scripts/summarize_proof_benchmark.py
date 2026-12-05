"""Reconcile completed proof benchmarks without combining unmatched timings."""

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.experiments.artifacts import write_json


def main():
    base=ROOT / "outputs/joint_proof_benchmark"
    roots=[base/"three_rounds",base/"compact_paired"]
    values=[]
    for root in roots:
        status=json.loads((root/"status.json").read_text())
        if status.get("state")!="completed":raise RuntimeError("benchmark is incomplete: "+str(root))
        value=json.loads((root/"measurements.json").read_text())
        if len(value["rounds"])!=3 or len(value["proofs"])!=9:raise RuntimeError("wrong benchmark record count")
        values.append(value)
        # Retain standalone trusted records for CLI verification of older runs.
        for trial in range(1,4):
            statements=json.loads((root/f"trial{trial}.joint.request.json").read_text())
            for stage,key in (("image","image"),("calibration","calibration")):
                target=root/f"trial{trial}.{stage}.request.json"
                if not target.exists():write_json(target,statements[key])
    joint,paired=values
    if joint["metadata"]["initial_sha256"]!=paired["metadata"]["initial_sha256"]:raise RuntimeError("warm starts differ")
    for left,right in zip(joint["rounds"],paired["rounds"]):
        if left["global_sha256"]!=right["global_sha256"] or left["validation_accuracy"]!=right["validation_accuracy"]:raise RuntimeError("training trajectories differ")
    checks=[]
    for label,value in zip(("joint","paired heads"),values):
        checks.extend(dict(c,method=c.get("method",label)) for c in value["security_checks"])
    proofs=joint["proofs"]+paired["proofs"]
    if any(not p["passed"] for p in proofs) or any(not c["rejected"] for c in checks):raise RuntimeError("a proof or tampering check failed")
    training=[dict(r,test=label) for label,value in zip(("Joint comparison","Paired heads"),values) for r in value["rounds"]]
    merged=dict(metadata=joint["metadata"],rounds=joint["rounds"],training_rounds=training,proofs=proofs,security_checks=checks)
    out=base/"results_3rounds"
    write_json(out/"report_data.json",merged)
    total=lambda name:sum(p["proving_seconds"] for p in proofs if p["method"]==name)
    original,joint_cost,shared,old_head,new_head=(total(n) for n in ("separate","joint","shared_image","compact_control","compact_separate"))
    result=dict(trials=3,proofs_verified=len(proofs),tampering_checks_rejected=len(checks),models_identical=True,
        joint_test=dict(original_proving_seconds=original,joint_proving_seconds=joint_cost,savings=1-joint_cost/original),
        paired_test=dict(shared_image_seconds=shared,original_head_seconds=old_head,compact_head_seconds=new_head,
            head_savings=1-new_head/old_head,original_pipeline_seconds=shared+old_head,compact_pipeline_seconds=shared+new_head,
            pipeline_savings=1-(shared+new_head)/(shared+old_head)),
        calibration_every_round=True,scope="Proof-cost benchmark only. Does not establish total runtime savings versus uncalibrated FL.")
    write_json(out/"summary.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
