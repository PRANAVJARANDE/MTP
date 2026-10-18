//! A deliberately small, fully constrained CNN audit circuit. The only exported
//! proof is Nova's randomized, compressed Spartan/IPA zero-knowledge SNARK.
//! Private data, openings and training witnesses never appear in responses.
use base64::{engine::general_purpose::STANDARD, Engine as _};
use ff::{Field, PrimeField};
use nova_snark::{
    frontend::{num::AllocatedNum, AllocatedBit, ConstraintSystem, SynthesisError},
    nova::{CompressedSNARK, PublicParams, RecursiveSNARK},
    provider::{
        poseidon::{PoseidonConstantsCircuit, PoseidonRO, PoseidonROCircuit},
        PallasEngine, VestaEngine,
    },
    traits::{circuit::StepCircuit, snark::RelaxedR1CSSNARKTrait, Engine, ROCircuitTrait, ROTrait},
};
use num_bigint::BigUint;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    io::{self, BufRead, Write},
    sync::OnceLock,
    time::Instant,
};

type E1 = PallasEngine;
type E2 = VestaEngine;
type F = <E1 as Engine>::Scalar;
type S1 = nova_snark::spartan::snark::RelaxedR1CSSNARK<
    E1,
    nova_snark::provider::ipa_pc::EvaluationEngine<E1>,
>;
type S2 = nova_snark::spartan::snark::RelaxedR1CSSNARK<
    E2,
    nova_snark::provider::ipa_pc::EvaluationEngine<E2>,
>;
type PP = PublicParams<E1, E2, TrainingCircuit>;
type Proof = CompressedSNARK<E1, E2, TrainingCircuit, S1, S2>;
type PK = nova_snark::nova::ProverKey<E1, E2, TrainingCircuit, S1, S2>;
type VK = nova_snark::nova::VerifierKey<E1, E2, TrainingCircuit, S1, S2>;
const PROFILE: &str = "tiny-cnn-q256-v2";
const BOUND: i128 = 1 << 20;
const Q: i128 = 256;

fn signed(x: i128) -> F {
    if x < 0 {
        -F::from((-x) as u64)
    } else {
        F::from(x as u64)
    }
}
fn parse_field(s: &str) -> Result<F, String> {
    // ff::from_str_vartime reduces arbitrary integers modulo p. Reject that
    // ambiguity at the public-statement boundary instead of silently reducing.
    if s.is_empty() || s.len() > 78 || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err("noncanonical field element".into());
    }
    let value = F::from_str_vartime(s).ok_or("noncanonical field element")?;
    if decimal(value) != s {
        return Err("noncanonical field element".into());
    }
    Ok(value)
}
fn decimal(f: F) -> String {
    BigUint::from_bytes_le(f.to_repr().as_ref()).to_str_radix(10)
}
fn poseidon_constants() -> PoseidonConstantsCircuit<F> {
    // Parameter generation is deterministic and expensive. Share immutable
    // constants across commitments; each oracle still owns a fresh state.
    static CONSTANTS: OnceLock<PoseidonConstantsCircuit<F>> = OnceLock::new();
    CONSTANTS
        .get_or_init(PoseidonConstantsCircuit::default)
        .clone()
}
fn commit(domain: u64, salt: F, values: &[i64]) -> F {
    let mut ro = PoseidonRO::<F>::new(poseidon_constants());
    ro.absorb(F::from(domain));
    ro.absorb(salt);
    ro.absorb(F::from(values.len() as u64));
    for x in values {
        ro.absorb(signed(*x as i128));
    }
    ro.squeeze(F::NUM_BITS as usize, false)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct QueueEntry {
    sample_id: u64,
    step_index: u64,
    data_commit: String,
    before_commit: String,
    after_commit: String,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
struct Expected {
    context: String,
    masks: [bool; 2],
    queue: Vec<QueueEntry>,
}
impl Expected {
    fn state(&self) -> Result<Vec<F>, String> {
        if self.queue.is_empty() || self.queue.len() > 64 {
            return Err("request count must be 1..64".into());
        }
        if !self.masks[0] && !self.masks[1] {
            return Err("select at least one layer".into());
        }
        let mut seen = std::collections::HashSet::new();
        if self.queue.iter().any(|r| !seen.insert(r.step_index)) {
            return Err("duplicate requested training step".into());
        }
        let mut z = vec![
            parse_field(&self.context)?,
            F::from(self.masks[0] as u64),
            F::from(self.masks[1] as u64),
            F::ZERO,
        ];
        for r in &self.queue {
            z.extend([
                F::from(r.sample_id),
                F::from(r.step_index),
                parse_field(&r.data_commit)?,
                parse_field(&r.before_commit)?,
                parse_field(&r.after_commit)?,
            ]);
        }
        Ok(z)
    }
}
#[derive(Clone, Debug, Deserialize)]
struct Trace {
    step_index: u64,
    sample_id: u64,
    before_params: Vec<i64>,
    input: Vec<i64>,
    label: i64,
    after_params: Vec<i64>,
}
#[derive(Clone, Debug, Deserialize)]
struct Witness {
    trace: Trace,
    data_salt: String,
    before_salt: String,
    after_salt: String,
}
impl Witness {
    fn blank() -> Self {
        Self {
            trace: Trace {
                step_index: 0,
                sample_id: 0,
                before_params: vec![0; 20],
                input: vec![0; 16],
                label: 0,
                after_params: vec![0; 20],
            },
            data_salt: "0".into(),
            before_salt: "0".into(),
            after_salt: "0".into(),
        }
    }
    fn validate(&self) -> Result<(), String> {
        if self.trace.before_params.len() != 20
            || self.trace.after_params.len() != 20
            || self.trace.input.len() != 16
            || !(0..=1).contains(&self.trace.label)
        {
            return Err("invalid witness dimensions".into());
        }
        if self
            .trace
            .before_params
            .iter()
            .chain(&self.trace.after_params)
            .chain(&self.trace.input)
            .any(|x| *x < -(BOUND as i64) || *x >= BOUND as i64)
        {
            return Err("witness exceeds signed 21-bit range".into());
        }
        parse_field(&self.data_salt)?;
        parse_field(&self.before_salt)?;
        parse_field(&self.after_salt)?;
        Ok(())
    }
}
#[derive(Clone, Debug)]
struct TrainingCircuit {
    slots: usize,
    masks: [bool; 2],
    witness: Witness,
}

#[derive(Clone)]
struct Num {
    a: AllocatedNum<F>,
    v: i128,
}
fn alloc<CS: ConstraintSystem<F>>(mut cs: CS, v: i128) -> Result<Num, SynthesisError> {
    Ok(Num {
        a: AllocatedNum::alloc(cs.namespace(|| "value"), || Ok(signed(v)))?,
        v,
    })
}
fn constant<CS: ConstraintSystem<F>>(mut cs: CS, v: i128) -> Result<Num, SynthesisError> {
    let x = alloc(cs.namespace(|| "constant"), v)?;
    cs.enforce(
        || "constant constraint",
        |lc| lc + x.a.get_variable(),
        |lc| lc + CS::one(),
        |lc| lc + (signed(v), CS::one()),
    );
    Ok(x)
}
fn equal<CS: ConstraintSystem<F>>(mut cs: CS, a: &AllocatedNum<F>, b: &AllocatedNum<F>) {
    cs.enforce(
        || "equal",
        |lc| lc + a.get_variable() - b.get_variable(),
        |lc| lc + CS::one(),
        |lc| lc,
    );
}
fn linear<CS: ConstraintSystem<F>>(
    mut cs: CS,
    terms: &[(&Num, i128)],
    bias: i128,
) -> Result<Num, SynthesisError> {
    let out = alloc(
        cs.namespace(|| "sum"),
        bias + terms.iter().map(|(n, c)| n.v * c).sum::<i128>(),
    )?;
    cs.enforce(
        || "linear relation",
        |lc| {
            let mut r = lc + (signed(bias), CS::one());
            for (n, c) in terms {
                r = r + (signed(*c), n.a.get_variable());
            }
            r - out.a.get_variable()
        },
        |lc| lc + CS::one(),
        |lc| lc,
    );
    Ok(out)
}
fn mul<CS: ConstraintSystem<F>>(mut cs: CS, a: &Num, b: &Num) -> Result<Num, SynthesisError> {
    let o = alloc(cs.namespace(|| "product"), a.v * b.v)?;
    cs.enforce(
        || "multiply",
        |lc| lc + a.a.get_variable(),
        |lc| lc + b.a.get_variable(),
        |lc| lc + o.a.get_variable(),
    );
    Ok(o)
}
// Offset binary range encoding prevents modular wraparound and supplies a sign bit.
fn signed_range<CS: ConstraintSystem<F>>(
    mut cs: CS,
    n: &Num,
) -> Result<AllocatedBit, SynthesisError> {
    let shifted = n.v + BOUND;
    let mut bits = Vec::new();
    for i in 0..21 {
        bits.push(AllocatedBit::alloc(
            cs.namespace(|| format!("bit{i}")),
            Some(shifted >= 0 && ((shifted >> i) & 1) == 1),
        )?);
    }
    cs.enforce(
        || "signed integer range",
        |lc| {
            let mut r = lc + (signed(BOUND), CS::one()) + n.a.get_variable();
            let mut coeff = F::ONE;
            for bit in &bits {
                r = r - (coeff, bit.get_variable());
                coeff = coeff.double();
            }
            r
        },
        |lc| lc + CS::one(),
        |lc| lc,
    );
    Ok(bits[20].clone())
}
fn unsigned_range<CS: ConstraintSystem<F>>(
    mut cs: CS,
    n: &Num,
    bits: usize,
) -> Result<(), SynthesisError> {
    let mut bs = Vec::new();
    for i in 0..bits {
        bs.push(AllocatedBit::alloc(
            cs.namespace(|| format!("bit{i}")),
            Some(n.v >= 0 && ((n.v >> i) & 1) == 1),
        )?);
    }
    cs.enforce(
        || "unsigned integer range",
        |lc| {
            let mut r = lc - n.a.get_variable();
            let mut coeff = F::ONE;
            for b in bs {
                r = r + (coeff, b.get_variable());
                coeff = coeff.double();
            }
            r
        },
        |lc| lc + CS::one(),
        |lc| lc,
    );
    Ok(())
}
fn rescale<CS: ConstraintSystem<F>>(
    mut cs: CS,
    n: &Num,
    divisor: i128,
) -> Result<Num, SynthesisError> {
    let quotient = n.v.div_euclid(divisor);
    let remainder = n.v.rem_euclid(divisor);
    let q = alloc(cs.namespace(|| "quotient"), quotient)?;
    signed_range(cs.namespace(|| "quotient range"), &q)?;
    let r = alloc(cs.namespace(|| "remainder"), remainder)?;
    unsigned_range(
        cs.namespace(|| "remainder range"),
        &r,
        divisor.trailing_zeros() as usize,
    )?;
    cs.enforce(
        || "floor division",
        |lc| lc + n.a.get_variable() - (signed(divisor), q.a.get_variable()) - r.a.get_variable(),
        |lc| lc + CS::one(),
        |lc| lc,
    );
    Ok(q)
}
fn dot<CS: ConstraintSystem<F>>(mut cs: CS, a: &[Num], b: &[Num]) -> Result<Num, SynthesisError> {
    let mut p = Vec::new();
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        p.push(mul(cs.namespace(|| format!("mul{i}")), a, b)?);
    }
    linear(
        cs.namespace(|| "dot sum"),
        &p.iter().map(|n| (n, 1)).collect::<Vec<_>>(),
        0,
    )
}
fn hash_circuit<CS: ConstraintSystem<F>>(
    mut cs: CS,
    domain: u64,
    salt: &str,
    values: &[AllocatedNum<F>],
) -> Result<AllocatedNum<F>, SynthesisError> {
    let d = constant(cs.namespace(|| "domain"), domain as i128)?;
    let len = constant(cs.namespace(|| "length"), values.len() as i128)?;
    let salt = AllocatedNum::alloc(cs.namespace(|| "private salt"), || {
        parse_field(salt)
            .map_err(|_| SynthesisError::Unsatisfiable("invalid commitment salt".into()))
    })?;
    let mut ro = PoseidonROCircuit::<F>::new(poseidon_constants());
    ro.absorb(&d.a);
    ro.absorb(&salt);
    ro.absorb(&len.a);
    for v in values {
        ro.absorb(v);
    }
    ro.squeeze_scalar(cs.namespace(|| "Poseidon commitment"))
}

impl StepCircuit<F> for TrainingCircuit {
    fn arity(&self) -> usize {
        4 + self.slots * 5
    }
    fn synthesize<CS: ConstraintSystem<F>>(
        &self,
        cs: &mut CS,
        z: &[AllocatedNum<F>],
    ) -> Result<Vec<AllocatedNum<F>>, SynthesisError> {
        let t = &self.witness.trace;
        for i in 0..2 {
            let mask = constant(
                cs.namespace(|| format!("selected layer mask{i}")),
                self.masks[i] as i128,
            )?;
            equal(
                cs.namespace(|| format!("public layer mask{i}")),
                &mask.a,
                &z[1 + i],
            );
        }
        let sample = alloc(cs.namespace(|| "sample id"), t.sample_id as i128)?;
        let step = alloc(cs.namespace(|| "step index"), t.step_index as i128)?;
        equal(cs.namespace(|| "requested sample"), &sample.a, &z[4]);
        equal(cs.namespace(|| "requested step"), &step.a, &z[5]);
        let mut p = Vec::new();
        let mut next = Vec::new();
        let mut x = Vec::new();
        for i in 0..20 {
            let n = alloc(
                cs.namespace(|| format!("before{i}")),
                t.before_params[i] as i128,
            )?;
            signed_range(cs.namespace(|| format!("before range{i}")), &n)?;
            p.push(n);
            let n = alloc(
                cs.namespace(|| format!("after{i}")),
                t.after_params[i] as i128,
            )?;
            signed_range(cs.namespace(|| format!("after range{i}")), &n)?;
            next.push(n);
        }
        for i in 0..16 {
            let n = alloc(cs.namespace(|| format!("input{i}")), t.input[i] as i128)?;
            signed_range(cs.namespace(|| format!("input range{i}")), &n)?;
            x.push(n);
        }
        let label = alloc(cs.namespace(|| "label"), t.label as i128)?;
        unsigned_range(cs.namespace(|| "binary label"), &label, 1)?;
        let data_values = std::iter::once(sample.a.clone())
            .chain(x.iter().map(|n| n.a.clone()))
            .chain(std::iter::once(label.a.clone()))
            .collect::<Vec<_>>();
        let before_values = std::iter::once(step.a.clone())
            .chain(p.iter().map(|n| n.a.clone()))
            .collect::<Vec<_>>();
        let step_next = linear(cs.namespace(|| "next checkpoint index"), &[(&step, 1)], 1)?;
        let after_values = std::iter::once(step_next.a.clone())
            .chain(next.iter().map(|n| n.a.clone()))
            .collect::<Vec<_>>();
        let dc = hash_circuit(
            cs.namespace(|| "data opening"),
            1,
            &self.witness.data_salt,
            &data_values,
        )?;
        let bc = hash_circuit(
            cs.namespace(|| "before opening"),
            2,
            &self.witness.before_salt,
            &before_values,
        )?;
        let ac = hash_circuit(
            cs.namespace(|| "after opening"),
            2,
            &self.witness.after_salt,
            &after_values,
        )?;
        equal(cs.namespace(|| "registered data commitment"), &dc, &z[6]);
        equal(cs.namespace(|| "registered before commitment"), &bc, &z[7]);
        equal(cs.namespace(|| "registered after commitment"), &ac, &z[8]);
        let mut activations = Vec::new();
        let mut positive = Vec::new();
        let mut patches = Vec::new();
        for k in 0..4 {
            let mut patch = Vec::new();
            for r in 0..3 {
                for c in 0..3 {
                    patch.push(x[(k / 2 + r) * 4 + (k % 2 + c)].clone());
                }
            }
            let sum = dot(
                cs.namespace(|| format!("convolution dot{k}")),
                &patch,
                &p[..9],
            )?;
            let scaled = rescale(cs.namespace(|| format!("convolution scale{k}")), &sum, Q)?;
            let conv = linear(
                cs.namespace(|| format!("convolution bias{k}")),
                &[(&scaled, 1), (&p[9], 1)],
                0,
            )?;
            let nonnegative =
                signed_range(cs.namespace(|| format!("convolution range{k}")), &conv)?;
            let flag = Num {
                a: AllocatedNum::alloc(cs.namespace(|| format!("activation flag{k}")), || {
                    Ok(F::from((conv.v >= 0) as u64))
                })?,
                v: (conv.v >= 0) as i128,
            };
            cs.enforce(
                || format!("sign bit{k}"),
                |lc| lc + flag.a.get_variable() - nonnegative.get_variable(),
                |lc| lc + CS::one(),
                |lc| lc,
            );
            let act = mul(cs.namespace(|| format!("ReLU{k}")), &conv, &flag)?;
            if self.masks[0] {
                let zero =
                    AllocatedBit::alloc(cs.namespace(|| format!("is zero{k}")), Some(conv.v == 0))?;
                let inv = AllocatedNum::alloc(cs.namespace(|| format!("zero inverse{k}")), || {
                    Ok(signed(conv.v).invert().unwrap_or(F::ZERO))
                })?;
                cs.enforce(
                    || format!("zero test{k}"),
                    |lc| lc + conv.a.get_variable(),
                    |lc| lc + inv.get_variable(),
                    |lc| lc + CS::one() - zero.get_variable(),
                );
                cs.enforce(
                    || format!("zero iff{k}"),
                    |lc| lc + conv.a.get_variable(),
                    |lc| lc + zero.get_variable(),
                    |lc| lc,
                );
                let pos = alloc(
                    cs.namespace(|| format!("positive{k}")),
                    (conv.v > 0) as i128,
                )?;
                cs.enforce(
                    || format!("positive iff{k}"),
                    |lc| lc + flag.a.get_variable(),
                    |lc| lc + CS::one() - zero.get_variable(),
                    |lc| lc + pos.a.get_variable(),
                );
                positive.push(pos);
            }
            activations.push(act);
            patches.push(patch);
        }
        let mut errors = Vec::new();
        for j in 0..2 {
            let sum = dot(
                cs.namespace(|| format!("FC dot{j}")),
                &activations,
                &p[10 + j * 4..14 + j * 4],
            )?;
            let scaled = rescale(cs.namespace(|| format!("FC scale{j}")), &sum, Q)?;
            let output = linear(
                cs.namespace(|| format!("FC bias{j}")),
                &[(&scaled, 1), (&p[18 + j], 1)],
                0,
            )?;
            signed_range(cs.namespace(|| format!("output range{j}")), &output)?;
            let error = linear(
                cs.namespace(|| format!("MSE error{j}")),
                &[(&output, 1), (&label, if j == 0 { Q } else { -Q })],
                if j == 0 { -Q } else { 0 },
            )?;
            signed_range(cs.namespace(|| format!("error range{j}")), &error)?;
            errors.push(error);
        }
        // Branching on the server-selected circuit profile actually removes the
        // unselected layer's backward/update constraints from the proving work.
        if self.masks[1] {
            for j in 0..2 {
                for k in 0..4 {
                    let prod = mul(
                        cs.namespace(|| format!("FC gradient product{j}_{k}")),
                        &errors[j],
                        &activations[k],
                    )?;
                    let grad = rescale(
                        cs.namespace(|| format!("FC gradient scale{j}_{k}")),
                        &prod,
                        Q,
                    )?;
                    check_update(
                        cs.namespace(|| format!("FC update{j}_{k}")),
                        &p[10 + j * 4 + k],
                        &next[10 + j * 4 + k],
                        &grad,
                    )?;
                }
                check_update(
                    cs.namespace(|| format!("FC bias update{j}")),
                    &p[18 + j],
                    &next[18 + j],
                    &errors[j],
                )?;
            }
        }
        if self.masks[0] {
            let mut dz = Vec::new();
            for k in 0..4 {
                let weights = vec![p[10 + k].clone(), p[14 + k].clone()];
                let prod = dot(
                    cs.namespace(|| format!("conv backprop dot{k}")),
                    &errors,
                    &weights,
                )?;
                let da = rescale(cs.namespace(|| format!("conv backprop scale{k}")), &prod, Q)?;
                dz.push(mul(
                    cs.namespace(|| format!("ReLU derivative{k}")),
                    &da,
                    &positive[k],
                )?);
            }
            for i in 0..9 {
                let inputs = patches.iter().map(|p| p[i].clone()).collect::<Vec<_>>();
                let prod = dot(
                    cs.namespace(|| format!("conv gradient dot{i}")),
                    &dz,
                    &inputs,
                )?;
                let grad = rescale(cs.namespace(|| format!("conv gradient scale{i}")), &prod, Q)?;
                check_update(
                    cs.namespace(|| format!("conv update{i}")),
                    &p[i],
                    &next[i],
                    &grad,
                )?;
            }
            let bias_grad = linear(
                cs.namespace(|| "conv bias gradient"),
                &dz.iter().map(|n| (n, 1)).collect::<Vec<_>>(),
                0,
            )?;
            signed_range(cs.namespace(|| "conv bias gradient range"), &bias_grad)?;
            check_update(
                cs.namespace(|| "conv bias update"),
                &p[9],
                &next[9],
                &bias_grad,
            )?;
        }
        // Public FIFO cannot be replaced or reordered by a prover. After exactly
        // queue.len folds all requests have been consumed and counter equals N.
        let counter = AllocatedNum::alloc(cs.namespace(|| "counter increment"), || {
            Ok(z[3].get_value().ok_or(SynthesisError::AssignmentMissing)? + F::ONE)
        })?;
        cs.enforce(
            || "counter relation",
            |lc| lc + z[3].get_variable() + CS::one() - counter.get_variable(),
            |lc| lc + CS::one(),
            |lc| lc,
        );
        let mut out = z[..3].to_vec();
        out.push(counter);
        out.extend_from_slice(&z[9..]);
        for i in 0..5 {
            out.push(constant(cs.namespace(|| format!("queue padding{i}")), 0)?.a);
        }
        Ok(out)
    }
}
fn check_update<CS: ConstraintSystem<F>>(
    mut cs: CS,
    before: &Num,
    after: &Num,
    gradient: &Num,
) -> Result<(), SynthesisError> {
    let delta = sgd_delta(
        cs.namespace(|| "SGD rounded gradient divided by 16"),
        gradient,
    )?;
    cs.enforce(
        || "SGD parameter transition",
        |lc| lc + before.a.get_variable() - delta.a.get_variable() - after.a.get_variable(),
        |lc| lc + CS::one(),
        |lc| lc,
    );
    Ok(())
}

fn sgd_delta<CS: ConstraintSystem<F>>(mut cs: CS, gradient: &Num) -> Result<Num, SynthesisError> {
    // For signed bounded g, nearest rounding with ties away from zero is
    // floor((g + 7 + [g >= 0]) / 16). The sign bit comes from the constrained
    // offset-binary decomposition, so a prover cannot choose the rounding side.
    let nonnegative = signed_range(cs.namespace(|| "gradient range and sign"), gradient)?;
    let adjusted = alloc(
        cs.namespace(|| "rounding numerator"),
        gradient.v + 7 + (gradient.v >= 0) as i128,
    )?;
    cs.enforce(
        || "signed nearest rounding offset",
        |lc| {
            lc + gradient.a.get_variable() + (F::from(7), CS::one()) + nonnegative.get_variable()
                - adjusted.a.get_variable()
        },
        |lc| lc + CS::one(),
        |lc| lc,
    );
    rescale(cs.namespace(|| "rounded quotient"), &adjusted, 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_snark::frontend::test_cs::TestConstraintSystem;

    #[test]
    fn cached_poseidon_constants_preserve_commitment_vectors() {
        // Captured with uncached parameter generation, before this optimization.
        let data: Vec<i64> = (0..18).collect();
        let checkpoint: Vec<i64> = std::iter::once(3).chain(-10..10).collect();
        for _ in 0..2 {
            assert_eq!(
                decimal(commit(1, parse_field("12345").unwrap(), &data)),
                "2587031280432869871152352325944385193664417050542384250290498284873086469229"
            );
            assert_eq!(
                decimal(commit(2, F::ZERO, &checkpoint)),
                "23631830560469751851506724659296978851528518889660578207591472336598646633793"
            );
        }
    }

    // Independently hand-calculated convolution/SGD fixture shared with Python.
    fn fixture() -> Witness {
        let mut p = vec![0i64; 20];
        p[4] = 256;
        p[10] = 256;
        p[15] = 256;
        let gradients = [
            6i64, 1, -4, -14, -19, -24, -34, -39, -44, -80, -55, -66, -99, -110, 30, 36, 54, 60,
            -176, 96,
        ];
        let next = p
            .iter()
            .zip(gradients)
            .map(|(p, g)| p - g.signum() * ((g.abs() + 8) / 16))
            .collect();
        Witness {
            trace: Trace {
                sample_id: 3,
                step_index: 5,
                before_params: p,
                input: (0..16).map(|x| x * 16).collect(),
                label: 0,
                after_params: next,
            },
            data_salt: "137".into(),
            before_salt: "181".into(),
            after_salt: "193".into(),
        }
    }
    fn statement(w: &Witness, masks: [bool; 2]) -> Expected {
        let t = &w.trace;
        let data = std::iter::once(t.sample_id as i64)
            .chain(t.input.clone())
            .chain(std::iter::once(t.label))
            .collect::<Vec<_>>();
        let before = std::iter::once(t.step_index as i64)
            .chain(t.before_params.clone())
            .collect::<Vec<_>>();
        let after = std::iter::once((t.step_index + 1) as i64)
            .chain(t.after_params.clone())
            .collect::<Vec<_>>();
        Expected {
            context: "12345".into(),
            masks,
            queue: vec![QueueEntry {
                sample_id: t.sample_id,
                step_index: t.step_index,
                data_commit: decimal(commit(1, parse_field(&w.data_salt).unwrap(), &data)),
                before_commit: decimal(commit(2, parse_field(&w.before_salt).unwrap(), &before)),
                after_commit: decimal(commit(2, parse_field(&w.after_salt).unwrap(), &after)),
            }],
        }
    }
    fn check(w: Witness, expected: &Expected) -> (bool, usize) {
        let mut cs = TestConstraintSystem::<F>::new();
        let z = expected
            .state()
            .unwrap()
            .into_iter()
            .enumerate()
            .map(|(i, f)| {
                AllocatedNum::alloc(cs.namespace(|| format!("public{i}")), || Ok(f)).unwrap()
            })
            .collect::<Vec<_>>();
        let c = TrainingCircuit {
            slots: expected.queue.len(),
            masks: expected.masks,
            witness: w,
        };
        c.synthesize(&mut cs, &z).unwrap();
        (cs.is_satisfied(), cs.num_constraints())
    }
    #[test]
    fn honest_training_and_pruning_profiles() {
        let w = fixture();
        let mut counts = Vec::new();
        for masks in [[true, false], [false, true], [true, true]] {
            let e = statement(&w, masks);
            let (ok, n) = check(w.clone(), &e);
            assert!(ok, "honest profile {:?}", masks);
            counts.push(n);
        }
        assert!(counts[2] > counts[0]);
        assert!(counts[2] > counts[1]);
    }
    #[test]
    fn forged_selected_updates_fail_even_with_matching_forged_commitments() {
        for (masks, index) in [([true, false], 4), ([false, true], 18), ([true, true], 0)] {
            let mut w = fixture();
            w.trace.after_params[index] += 1;
            let e = statement(&w, masks);
            assert!(!check(w, &e).0);
        }
    }
    #[test]
    fn registered_data_and_checkpoint_openings_are_enforced() {
        let w = fixture();
        let e = statement(&w, [true, true]);
        let mut changed = w.clone();
        changed.trace.input[0] += 1;
        assert!(!check(changed, &e).0);
        let mut changed = w.clone();
        changed.data_salt = "138".into();
        assert!(!check(changed, &e).0);
        let mut changed = w.clone();
        changed.trace.before_params[0] += 1;
        assert!(!check(changed, &e).0);
        let mut changed = w;
        changed.trace.label = 1;
        assert!(!check(changed, &e).0);
    }
    #[test]
    fn omitted_update_is_outside_relation() {
        let mut w = fixture();
        w.trace.after_params[4] += 1;
        let e = statement(&w, [false, true]);
        assert!(check(w, &e).0);
    }
    #[test]
    fn relu_zero_and_negative_have_zero_convolution_derivative() {
        for bias in [0, -1] {
            let mut w = fixture();
            w.trace.before_params = vec![0; 20];
            w.trace.before_params[9] = bias;
            w.trace.before_params[10..18].fill(32);
            w.trace.input = vec![256; 16];
            w.trace.after_params = w.trace.before_params.clone();
            w.trace.after_params[18] = 16;
            let e = statement(&w, [true, true]);
            assert!(check(w, &e).0);
        }
    }
    #[test]
    fn signed_floor_division_is_exact() {
        for v in [-257, -256, -255, -17, -16, -15, -1, 0, 1, 255, 256, 257] {
            let mut cs = TestConstraintSystem::<F>::new();
            let n = alloc(cs.namespace(|| "numerator"), v).unwrap();
            let q = rescale(cs.namespace(|| "division"), &n, 256).unwrap();
            assert_eq!(q.v, v.div_euclid(256));
            assert!(cs.is_satisfied());
        }
    }
    #[test]
    fn sgd_rounding_is_symmetric_with_ties_away_from_zero() {
        for v in [
            -BOUND,
            -BOUND + 1,
            -257,
            -256,
            -255,
            -25,
            -24,
            -23,
            -17,
            -16,
            -15,
            -9,
            -8,
            -7,
            -1,
            0,
            1,
            7,
            8,
            9,
            15,
            16,
            17,
            23,
            24,
            25,
            255,
            256,
            257,
            BOUND - 1,
        ] {
            let mut cs = TestConstraintSystem::<F>::new();
            let gradient = alloc(cs.namespace(|| "gradient"), v).unwrap();
            let delta = sgd_delta(cs.namespace(|| "SGD rounding"), &gradient).unwrap();
            assert_eq!(delta.v, v.signum() * ((v.abs() + 8) / 16), "g={v}");
            assert!(cs.is_satisfied(), "g={v}");
        }
    }
    #[test]
    fn old_floor_updates_fail_with_matching_forged_commitments() {
        // With zero activations, the dense biases are exactly their errors.
        // A small negative error used to increase the bias on every step.
        for g in [-9i64, -1, 1, 8, 9] {
            let mut w = fixture();
            w.trace.before_params = vec![0; 20];
            w.trace.input = vec![0; 16];
            w.trace.before_params[18] = 256 + g;
            w.trace.after_params = w.trace.before_params.clone();
            w.trace.after_params[18] -= g.signum() * ((g.abs() + 8) / 16);
            let honest = statement(&w, [true, true]);
            assert!(check(w.clone(), &honest).0, "nearest trace g={g}");

            let old_delta = g.div_euclid(16);
            let nearest_delta = g.signum() * ((g.abs() + 8) / 16);
            if old_delta != nearest_delta {
                w.trace.after_params[18] = w.trace.before_params[18] - old_delta;
                let forged = statement(&w, [false, true]);
                assert!(!check(w, &forged).0, "old floor trace g={g}");
            }
        }
    }
    #[test]
    fn sgd_rounding_rejects_gradient_range_overflow() {
        for v in [-BOUND - 1, BOUND] {
            let mut cs = TestConstraintSystem::<F>::new();
            let gradient = alloc(cs.namespace(|| "gradient"), v).unwrap();
            sgd_delta(cs.namespace(|| "SGD rounding"), &gradient).unwrap();
            assert!(!cs.is_satisfied());
        }
    }
    #[test]
    fn signed_range_rejects_wraparound() {
        for v in [-BOUND - 1, BOUND] {
            let mut cs = TestConstraintSystem::<F>::new();
            let n = alloc(cs.namespace(|| "integer"), v).unwrap();
            signed_range(cs.namespace(|| "range"), &n).unwrap();
            assert!(!cs.is_satisfied());
        }
    }
    #[test]
    #[ignore = "real cryptographic proving smoke test; run explicitly in release mode"]
    fn compressed_proof_binds_external_statement() {
        let w = fixture();
        let mut expected = statement(&w, [true, true]);
        // Sampled audits need not be adjacent in the committed training log.
        // Two distinct requests exercise actual recursive folding, FIFO
        // consumption and final-state checking rather than a one-step proof.
        let mut second = w.clone();
        second.trace.step_index = 9;
        second.trace.sample_id = 4;
        expected
            .queue
            .extend(statement(&second, [true, true]).queue);
        let mut cache = HashMap::new();
        let response = execute(
            Request {
                op: "prove".into(),
                items: vec![],
                expected: Some(expected.clone()),
                witnesses: vec![w, second],
                proof: None,
            },
            &mut cache,
        )
        .unwrap();
        let proof = response["proof"].as_str().unwrap().to_string();
        let verify = |e, cache: &mut HashMap<_, _>| {
            execute(
                Request {
                    op: "verify".into(),
                    items: vec![],
                    expected: Some(e),
                    witnesses: vec![],
                    proof: Some(proof.clone()),
                },
                cache,
            )
            .unwrap()["valid"]
                .as_bool()
                .unwrap()
        };
        assert!(verify(expected.clone(), &mut cache));
        let mut changed = expected.clone();
        changed.context = "12346".into();
        assert!(!verify(changed, &mut cache));
        let mut changed = expected.clone();
        changed.queue[0].sample_id += 1;
        assert!(!verify(changed, &mut cache));
        let mut changed = expected.clone();
        changed.queue.swap(0, 1);
        assert!(!verify(changed, &mut cache));
        let mut changed = expected.clone();
        changed.masks = [false, true];
        assert!(!verify(changed, &mut cache));
        let mut changed = expected;
        changed.queue[0].after_commit = "7".into();
        assert!(!verify(changed, &mut cache));
    }
}

struct Keys {
    pp: PP,
    pk: PK,
    vk: VK,
}
#[derive(Deserialize)]
struct CommitItem {
    domain: String,
    salt: String,
    values: Vec<i64>,
}
#[derive(Deserialize)]
struct Request {
    op: String,
    #[serde(default)]
    items: Vec<CommitItem>,
    expected: Option<Expected>,
    #[serde(default)]
    witnesses: Vec<Witness>,
    proof: Option<String>,
}
fn execute(
    req: Request,
    cache: &mut HashMap<(usize, [bool; 2]), Keys>,
) -> Result<serde_json::Value, String> {
    if req.op == "info" {
        return Ok(
            serde_json::json!({"profile":PROFILE,"nova_version":"0.76.0","curve":"pallas-vesta","commitment":"Poseidon","polynomial_commitment":"IPA","proof_system":"Nova+Spartan compressed zero knowledge"}),
        );
    }
    if req.op == "commit_batch" {
        let mut commitments = Vec::new();
        for item in req.items {
            let domain = match item.domain.as_str() {
                "data" => 1,
                "checkpoint" => 2,
                _ => return Err("unknown commitment domain".into()),
            };
            commitments.push(decimal(commit(
                domain,
                parse_field(&item.salt)?,
                &item.values,
            )));
        }
        return Ok(serde_json::json!({"commitments":commitments,"profile":PROFILE}));
    }
    let expected = req.expected.ok_or("missing expected server statement")?;
    let z0 = expected.state()?;
    let key = (expected.queue.len(), expected.masks);
    let start = Instant::now();
    if !cache.contains_key(&key) {
        eprintln!("Nova setup: {} requests, masks {:?}", key.0, key.1);
        let c = TrainingCircuit {
            slots: key.0,
            masks: key.1,
            witness: Witness::blank(),
        };
        let pp =
            PP::setup(&c, &*S1::ck_floor(), &*S2::ck_floor()).map_err(|_| "Nova setup failed")?;
        let (pk, vk) = Proof::setup(&pp).map_err(|_| "Spartan setup failed")?;
        cache.insert(key, Keys { pp, pk, vk });
    }
    let setup_seconds = start.elapsed().as_secs_f64();
    let keys = cache.get(&key).unwrap();
    match req.op.as_str() {
        "prove" => {
            if req.witnesses.len() != key.0 {
                return Err("witness count differs from server requests".into());
            }
            for w in &req.witnesses {
                w.validate()?;
            }
            let circuits = req
                .witnesses
                .into_iter()
                .map(|w| TrainingCircuit {
                    slots: key.0,
                    masks: key.1,
                    witness: w,
                })
                .collect::<Vec<_>>();
            let start = Instant::now();
            let mut recursive =
                RecursiveSNARK::<E1, E2, TrainingCircuit>::new(&keys.pp, &circuits[0], &z0)
                    .map_err(|_| "invalid training witness")?;
            for c in &circuits {
                recursive
                    .prove_step(&keys.pp, c)
                    .map_err(|_| "training constraints are unsatisfied")?;
            }
            recursive
                .verify(&keys.pp, key.0, &z0)
                .map_err(|_| "training constraints are unsatisfied")?;
            let compressed = Proof::prove(&keys.pp, &keys.pk, &recursive)
                .map_err(|_| "compressed proof generation failed")?;
            let bytes = bincode::serde::encode_to_vec(&compressed, bincode::config::legacy())
                .map_err(|_| "proof serialization failed")?;
            Ok(
                serde_json::json!({"proof":STANDARD.encode(&bytes),"proof_bytes":bytes.len(),"steps":key.0,"constraints":keys.pp.num_constraints().0,"setup_seconds":setup_seconds,"prove_seconds":start.elapsed().as_secs_f64(),"profile":PROFILE}),
            )
        }
        "verify" => {
            let bytes = STANDARD
                .decode(req.proof.ok_or("missing proof")?)
                .map_err(|_| "invalid proof encoding")?;
            if bytes.len() > 16 * 1024 * 1024 {
                return Err("proof exceeds size limit".into());
            }
            let (proof, used): (Proof, usize) = bincode::serde::decode_from_slice(
                &bytes,
                bincode::config::legacy().with_limit::<16777216>(),
            )
            .map_err(|_| "invalid proof encoding")?;
            if used != bytes.len() {
                return Err("trailing proof bytes".into());
            }
            let start = Instant::now();
            let result = proof.verify(&keys.vk, key.0, &z0);
            let valid = result
                .map(|zn| {
                    zn[3] == F::from(key.0 as u64)
                        && zn[4..].iter().all(|x| *x == F::ZERO)
                        && zn[..3] == z0[..3]
                })
                .unwrap_or(false);
            Ok(
                serde_json::json!({"valid":valid,"steps":key.0,"verify_seconds":start.elapsed().as_secs_f64(),"setup_seconds":setup_seconds,"profile":PROFILE}),
            )
        }
        _ => Err("unknown operation".into()),
    }
}
fn main() {
    let mut cache = HashMap::new();
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout());
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }
        // Catch library panics at the process boundary. Fail closed and never
        // echo the request, so no training data is copied into error messages.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            serde_json::from_str::<Request>(&line)
                .map_err(|_| "invalid request JSON".into())
                .and_then(|r| execute(r, &mut cache))
        }));
        let response = match result {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => serde_json::json!({"valid":false,"error":e}),
            Err(_) => {
                serde_json::json!({"valid":false,"error":"proof backend rejected the request"})
            }
        };
        if serde_json::to_writer(&mut stdout, &response).is_err() {
            break;
        }
        if writeln!(&mut stdout).is_err() || stdout.flush().is_err() {
            break;
        }
    }
}
