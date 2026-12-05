// One Nova fold checks one sampled image update AND one sampled head update.
// Independent server-frozen queues remain public and are both fully consumed.
const JOINT_PROFILE: &str = "cifar10-vgg11-joint-q65536-v1";

#[derive(Clone, Deserialize)]
struct JointExpected { image: Expected, calibration: Expected }

impl JointExpected {
    fn state(&self) -> Result<Vec<F>, String> {
        if self.image.queue.len() != self.calibration.queue.len() {
            return Err("joint stages need equal sampled-step counts".into());
        }
        if self.calibration.masks[..10].iter().any(|m| *m) || !self.calibration.masks[10] {
            return Err("joint calibration must check fc3".into());
        }
        let mut z = self.image.state()?;
        z.extend(self.calibration.state()?);
        Ok(z)
    }
}

#[derive(Clone)]
struct JointCircuit { image: TrainingCircuit, calibration: TrainingCircuit }

impl StepCircuit<F> for JointCircuit {
    fn arity(&self) -> usize { self.image.arity() + self.calibration.arity() }
    fn synthesize<CS: ConstraintSystem<F>>(&self, cs: &mut CS, z: &[AllocatedNum<F>]) -> Result<Vec<AllocatedNum<F>>, SynthesisError> {
        let split = self.image.arity();
        let mut image_cs = cs.namespace(|| "joint image");
        let mut out = self.image.synthesize_stage(&mut image_cs, &z[..split], false, false)?;
        drop(image_cs);
        let mut head_cs = cs.namespace(|| "joint calibration");
        out.extend(self.calibration.synthesize_stage(&mut head_cs, &z[split..], true, true)?);
        Ok(out)
    }
}

type JointPP = PublicParams<E1, E2, JointCircuit>;
type JointProof = CompressedSNARK<E1, E2, JointCircuit, S1, S2>;
struct JointKeys {
    pp: JointPP,
    pk: nova_snark::nova::ProverKey<E1, E2, JointCircuit, S1, S2>,
    vk: nova_snark::nova::VerifierKey<E1, E2, JointCircuit, S1, S2>,
}
thread_local! {
    static JOINT_CACHE: std::cell::RefCell<HashMap<(usize, [bool;11]), JointKeys>> = std::cell::RefCell::new(HashMap::new());
}

fn joint_circuit(slots: usize, masks: [bool;11], image: Witness, head: Witness) -> JointCircuit {
    let mut head_masks = [false;11]; head_masks[10] = true;
    JointCircuit {
        image: TrainingCircuit { slots, masks, witness: image },
        calibration: TrainingCircuit { slots, masks: head_masks, witness: head },
    }
}

fn joint_finished(z: &[F], initial: &[F], slots: usize) -> bool {
    let width = 13 + slots * 5;
    [0, width].iter().all(|offset| {
        let o = *offset;
        z[o..o+12] == initial[o..o+12] && z[o+12] == F::from(slots as u64)
            && z[o+13..o+width].iter().all(|v| *v == F::ZERO)
    })
}

fn execute_joint(req: Request) -> Result<serde_json::Value, String> {
    let expected = req.joint.ok_or("missing joint server statement")?;
    let initial = expected.state()?;
    let slots = expected.image.queue.len();
    let masks = expected.image.masks;
    if req.op != "verify_joint" {
        if req.witnesses.len() != slots || req.head_witnesses.len() != slots {
            return Err("joint witness count mismatch".into());
        }
        for w in req.witnesses.iter().chain(&req.head_witnesses) { w.validate()?; }
    }
    let circuits: Vec<_> = req.witnesses.into_iter().zip(req.head_witnesses)
        .map(|(image, head)| joint_circuit(slots, masks, image, head)).collect();
    if req.op == "check_joint" {
        use nova_snark::frontend::test_cs::TestConstraintSystem;
        let mut state = initial.clone();
        let mut constraints = 0;
        for c in circuits {
            let mut cs = TestConstraintSystem::<F>::new();
            let z = state.iter().enumerate().map(|(i,v)| AllocatedNum::alloc(cs.namespace(||format!("public{i}")), ||Ok(*v)))
                .collect::<Result<Vec<_>,_>>().map_err(|_|"joint public allocation failed")?;
            let out = c.synthesize(&mut cs, &z).map_err(|_|"joint synthesis failed")?;
            constraints = cs.num_constraints();
            if cs.which_is_unsatisfied().is_some() { return Ok(serde_json::json!({"valid":false,"constraints":constraints})); }
            state = out.iter().map(|v|v.get_value().ok_or("missing joint assignment")).collect::<Result<Vec<_>,_>>()?;
        }
        return Ok(serde_json::json!({"valid":joint_finished(&state,&initial,slots),"constraints":constraints,"profile":PROFILE}));
    }
    JOINT_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        let key = (slots, masks);
        let started = Instant::now();
        if !cache.contains_key(&key) {
            cache.clear();
            let circuit = joint_circuit(slots, masks, Witness::blank(), Witness::blank());
            eprintln!("Joint Nova setup: {slots} image+calibration pairs");
            let pp = JointPP::setup(&circuit, &*S1::ck_floor(), &*S2::ck_floor()).map_err(|_|"joint Nova setup failed")?;
            eprintln!("Joint primary constraints: {}", pp.num_constraints().0);
            let (pk,vk) = JointProof::setup(&pp).map_err(|_|"joint Spartan setup failed")?;
            cache.insert(key,JointKeys {pp,pk,vk});
        }
        let setup_seconds = started.elapsed().as_secs_f64();
        let keys = cache.get(&key).unwrap();
        let started = Instant::now();
        if req.op == "prove_joint" {
            let mut recursive = RecursiveSNARK::<E1,E2,JointCircuit>::new(&keys.pp,&circuits[0],&initial).map_err(|_|"invalid joint witness")?;
            for (i,c) in circuits.iter().enumerate() {
                eprintln!("Joint fold {}/{} (both stages)",i+1,slots);
                recursive.prove_step(&keys.pp,c).map_err(|_|"joint constraints unsatisfied")?;
            }
            recursive.verify(&keys.pp,slots,&initial).map_err(|_|"joint constraints unsatisfied")?;
            eprintln!("Compressing single joint Nova proof");
            let proof = JointProof::prove(&keys.pp,&keys.pk,&recursive).map_err(|_|"joint compression failed")?;
            let bytes = bincode::serde::encode_to_vec(&proof,bincode::config::legacy()).map_err(|_|"joint serialization failed")?;
            Ok(serde_json::json!({"profile":PROFILE,"proof":STANDARD.encode(&bytes),"proof_bytes":bytes.len(),"steps":slots,"audited_steps":slots*2,"constraints":keys.pp.num_constraints().0,"setup_seconds":setup_seconds,"prove_seconds":started.elapsed().as_secs_f64()}))
        } else if req.op == "verify_joint" {
            let bytes = STANDARD.decode(req.proof.ok_or("missing joint proof")?).map_err(|_|"invalid joint encoding")?;
            if bytes.len()>16*1024*1024 {return Err("joint proof too large".into());}
            let (proof,used):(JointProof,usize) = bincode::serde::decode_from_slice(&bytes,bincode::config::legacy().with_limit::<16777216>()).map_err(|_|"invalid joint proof")?;
            if used != bytes.len() { return Err("trailing joint proof bytes".into()); }
            let valid = proof.verify(&keys.vk,slots,&initial).map(|z|joint_finished(&z,&initial,slots)).unwrap_or(false);
            Ok(serde_json::json!({"profile":PROFILE,"valid":valid,"verify_seconds":started.elapsed().as_secs_f64(),"setup_seconds":setup_seconds}))
        } else { Err("unknown joint operation".into()) }
    })
}

#[cfg(test)]
mod joint_tests {
    use super::*;

    fn expected() -> JointExpected {
        let mut masks=[false;11]; masks[10]=true;
        let queue=(0..2).map(|i|QueueEntry {sample_id:i,step_index:i,data_commit:"0".into(),before_commit:"0".into(),after_commit:"0".into()}).collect();
        let stage=Expected {context:"1".into(),masks,queue};
        JointExpected {image:stage.clone(),calibration:stage}
    }

    #[test]
    fn joint_queue_requires_both_stages_and_classifier_mask() {
        let mut value=expected(); value.calibration.queue.pop();
        assert!(value.state().is_err());
        let mut value=expected(); value.calibration.masks[10]=false; value.calibration.masks[0]=true;
        assert!(value.state().is_err());
    }

    #[test]
    fn both_counters_and_both_contexts_must_match() {
        let initial=expected().state().unwrap();
        let width=23;
        let mut final_state=initial.clone();
        for offset in [0,width] {
            final_state[offset+12]=F::from(2);
            for v in &mut final_state[offset+13..offset+width] {*v=F::ZERO;}
        }
        assert!(joint_finished(&final_state,&initial,2));
        for offset in [0,width] {
            let mut changed=final_state.clone(); changed[offset]+=F::ONE;
            assert!(!joint_finished(&changed,&initial,2));
            let mut changed=final_state.clone(); changed[offset+12]=F::ONE;
            assert!(!joint_finished(&changed,&initial,2));
        }
    }

    #[test]
    fn joint_profile_rejects_single_stage_prove_operation() {
        if PROFILE != JOINT_PROFILE {return;}
        let req:Request=serde_json::from_str("{\"op\":\"prove\"}").unwrap();
        assert!(execute(req,&mut HashMap::new(),&mut HashMap::new()).unwrap_err().contains("explicit joint"));
    }
}
