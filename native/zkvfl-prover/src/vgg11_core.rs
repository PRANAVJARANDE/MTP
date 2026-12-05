// Native Nova worker for the compact VGG11 training circuit.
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

const BOUND: i128 = 1 << 24;
const Q: i128 = 65536;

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
    ro.absorb(F::from(250_025u64));
    ro.absorb(signed(values[0] as i128));
    let end = if domain == 1 { values.len()-1 } else { values.len() };
    for chunk in values[1..end].chunks(10) {
        let mut packed = F::ZERO;
        let mut coefficient = F::ONE;
        for x in chunk {
            packed += coefficient * signed(*x as i128 + BOUND);
            for _ in 0..25 { coefficient = coefficient.double(); }
        }
        ro.absorb(packed);
    }
    if domain == 1 { ro.absorb(signed(values[end] as i128)); }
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
    masks: [bool; 11],
    queue: Vec<QueueEntry>,
}
impl Expected {
    fn state(&self) -> Result<Vec<F>, String> {
        if self.queue.is_empty() || self.queue.len() > 8 {
            return Err("request count must be 1..8".into());
        }
        if !self.masks.iter().any(|m| *m) {
            return Err("select at least one layer".into());
        }
        if self
            .queue
            .iter()
            .any(|r| r.sample_id > i64::MAX as u64 || r.step_index >= i64::MAX as u64)
        {
            return Err("sample or step index exceeds supported range".into());
        }
        let mut seen = std::collections::HashSet::new();
        if self.queue.iter().any(|r| !seen.insert(r.step_index)) {
            return Err("duplicate requested training step".into());
        }
        let mut z = vec![parse_field(&self.context)?];
        z.extend(self.masks.iter().map(|m| F::from(*m as u64)));
        z.push(F::ZERO);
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
#[derive(Clone, Debug, Deserialize, Serialize)]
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
                before_params: vec![0; 1166],
                input: vec![0; 3072],
                label: 0,
                after_params: vec![0; 1166],
            },
            data_salt: "0".into(),
            before_salt: "0".into(),
            after_salt: "0".into(),
        }
    }
    fn validate(&self) -> Result<(), String> {
        if self.trace.before_params.len() != 1166
            || self.trace.after_params.len() != 1166
            || self.trace.input.len() != 3072
            || !(0..=9).contains(&self.trace.label)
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
            return Err("witness exceeds signed 25-bit range".into());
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
    masks: [bool; 11],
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
    for i in 0..25 {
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
    Ok(bits[24].clone())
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

// zkCNN (ePrint 2021/673), Algorithm 1: degree-two sumcheck with
// bookkeeping-table folding. Here it is applied to each convolution patch
// inner product, rather than the paper's FFT reduction. Every message and
// fold is constrained to the committed operands INSIDE the ZK circuit.
// Consequently this is an exact relation, not a standalone unmasked GKR
// transcript and not a claimed implementation of zkCNN's FFT/Hyrax backend.
fn field_linear<CS: ConstraintSystem<F>>(
    mut cs: CS, terms: &[(&AllocatedNum<F>, F)], bias: F,
) -> Result<AllocatedNum<F>, SynthesisError> {
    let value = AllocatedNum::alloc(cs.namespace(|| "field linear value"), || {
        let mut v = bias;
        for (n, c) in terms { v += n.get_value().ok_or(SynthesisError::AssignmentMissing)? * c; }
        Ok(v)
    })?;
    cs.enforce(|| "field linear relation", |lc| {
        let mut r = lc + (bias, CS::one());
        for (n, c) in terms { r = r + (*c, n.get_variable()); }
        r - value.get_variable()
    }, |lc| lc + CS::one(), |lc| lc);
    Ok(value)
}
fn field_mul<CS: ConstraintSystem<F>>(
    mut cs: CS, a: &AllocatedNum<F>, b: &AllocatedNum<F>,
) -> Result<AllocatedNum<F>, SynthesisError> {
    let value = AllocatedNum::alloc(cs.namespace(|| "field product value"), || {
        Ok(a.get_value().ok_or(SynthesisError::AssignmentMissing)? * b.get_value().ok_or(SynthesisError::AssignmentMissing)?)
    })?;
    cs.enforce(|| "field product relation", |lc| lc + a.get_variable(),
               |lc| lc + b.get_variable(), |lc| lc + value.get_variable());
    Ok(value)
}
fn sumcheck_relation<CS: ConstraintSystem<F>>(
    mut cs: CS, a: &[Num], b: &[Num], claim: &AllocatedNum<F>, context: &AllocatedNum<F>,
) -> Result<(), SynthesisError> {
    assert!(!a.is_empty() && a.len() == b.len());
    let size = a.len().next_power_of_two();
    let zero = constant(cs.namespace(|| "padding zero"), 0)?.a;
    let mut left = a.iter().map(|n| n.a.clone()).collect::<Vec<_>>();
    let mut right = b.iter().map(|n| n.a.clone()).collect::<Vec<_>>();
    left.resize(size, zero.clone()); right.resize(size, zero);
    let mut running = claim.clone();
    let mut round = 0u64;
    while left.len() > 1 {
        let half = left.len() / 2;
        let mut ns = cs.namespace(|| format!("sumcheck round{round}"));
        let mut evaluations = Vec::new();
        for t in 0..3u64 {
            let mut products = Vec::new();
            for k in 0..half {
                let mut item = ns.namespace(|| format!("evaluation{t} item{k}"));
                let at = field_linear(item.namespace(|| "left interpolation"),
                    &[(&left[k], F::ONE - F::from(t)), (&left[k + half], F::from(t))], F::ZERO)?;
                let bt = field_linear(item.namespace(|| "right interpolation"),
                    &[(&right[k], F::ONE - F::from(t)), (&right[k + half], F::from(t))], F::ZERO)?;
                products.push(field_mul(item.namespace(|| "message product"), &at, &bt)?);
            }
            evaluations.push(field_linear(ns.namespace(|| format!("message{t}")),
                &products.iter().map(|n| (n, F::ONE)).collect::<Vec<_>>(), F::ZERO)?);
        }
        let endpoint_sum = field_linear(ns.namespace(|| "message endpoints"),
            &[(&evaluations[0], F::ONE), (&evaluations[1], F::ONE)], F::ZERO)?;
        equal(ns.namespace(|| "claim equals g0 plus g1"), &running, &endpoint_sum);
        // Public context-derived points are safe here because ALL polynomial
        // coefficients are constrained to the bound operands. We do not rely
        // on probabilistic soundness of an exposed sumcheck transcript.
        let r = field_linear(ns.namespace(|| "context challenge"), &[(context, F::ONE)], F::from(round + 1))?;
        let rm1 = field_linear(ns.namespace(|| "challenge minus one"), &[(&r, F::ONE)], -F::ONE)?;
        let rrm1 = field_mul(ns.namespace(|| "quadratic challenge"), &r, &rm1)?;
        let slope = field_linear(ns.namespace(|| "slope"),
            &[(&evaluations[1], F::ONE), (&evaluations[0], -F::ONE)], F::ZERO)?;
        let curvature = field_linear(ns.namespace(|| "curvature"),
            &[(&evaluations[2], F::ONE), (&evaluations[1], -F::from(2)), (&evaluations[0], F::ONE)], F::ZERO)?;
        let linear_part = field_mul(ns.namespace(|| "linear evaluation"), &slope, &r)?;
        let quadratic_part = field_mul(ns.namespace(|| "quadratic evaluation"), &curvature, &rrm1)?;
        running = field_linear(ns.namespace(|| "message evaluated at challenge"),
            &[(&evaluations[0], F::ONE), (&linear_part, F::ONE), (&quadratic_part, F::from(2).invert().unwrap())], F::ZERO)?;
        let mut next_a = Vec::new(); let mut next_b = Vec::new();
        for k in 0..half {
            let da = field_linear(ns.namespace(|| format!("left difference{k}")),
                &[(&left[k + half], F::ONE), (&left[k], -F::ONE)], F::ZERO)?;
            let db = field_linear(ns.namespace(|| format!("right difference{k}")),
                &[(&right[k + half], F::ONE), (&right[k], -F::ONE)], F::ZERO)?;
            let pa = field_mul(ns.namespace(|| format!("left challenge product{k}")), &da, &r)?;
            let pb = field_mul(ns.namespace(|| format!("right challenge product{k}")), &db, &r)?;
            next_a.push(field_linear(ns.namespace(|| format!("fold left{k}")), &[(&left[k], F::ONE), (&pa, F::ONE)], F::ZERO)?);
            next_b.push(field_linear(ns.namespace(|| format!("fold right{k}")), &[(&right[k], F::ONE), (&pb, F::ONE)], F::ZERO)?);
        }
        left = next_a; right = next_b; round += 1;
    }
    let terminal = field_mul(cs.namespace(|| "terminal product"), &left[0], &right[0])?;
    equal(cs.namespace(|| "terminal sumcheck equality"), &running, &terminal);
    Ok(())
}
fn convolution_dot<CS: ConstraintSystem<F>>(
    mut cs: CS, a: &[Num], b: &[Num], context: &AllocatedNum<F>,
) -> Result<Num, SynthesisError> {
    if !USE_ZKCNN_SUMCHECK { return dot(cs, a, b); }
    let claimed = alloc(cs.namespace(|| "integer convolution numerator"),
                        a.iter().zip(b).map(|(x,y)| x.v * y.v).sum())?;
    sumcheck_relation(cs.namespace(|| "zkCNN Algorithm 1"), a, b, &claimed.a, context)?;
    Ok(claimed)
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
    let packing = constant(cs.namespace(|| "packing profile"), 250_025)?;
    ro.absorb(&packing.a);
    ro.absorb(&values[0]);
    let end = if domain == 1 { values.len()-1 } else { values.len() };
    for (i, chunk) in values[1..end].chunks(10).enumerate() {
        let mut coefficient = F::ONE;
        let mut bias = F::ZERO;
        let mut terms = Vec::new();
        for x in chunk {
            terms.push((x, coefficient));
            bias += coefficient * signed(BOUND);
            for _ in 0..25 { coefficient = coefficient.double(); }
        }
        let packed = field_linear(cs.namespace(|| format!("packed digits{i}")), &terms, bias)?;
        ro.absorb(&packed);
    }
    if domain == 1 { ro.absorb(&values[end]); }
    ro.squeeze_scalar(cs.namespace(|| "Poseidon commitment"))
}

fn relu<CS: ConstraintSystem<F>>(
    mut cs: CS,
    pre: &Num,
    needs_derivative: bool,
) -> Result<(Num, Option<Num>), SynthesisError> {
    let sign = signed_range(cs.namespace(|| "preactivation range"), pre)?;
    let flag = alloc(cs.namespace(|| "nonnegative flag"), (pre.v >= 0) as i128)?;
    cs.enforce(
        || "flag is constrained sign",
        |lc| lc + flag.a.get_variable() - sign.get_variable(),
        |lc| lc + CS::one(),
        |lc| lc,
    );
    let act = if REPAIRED {
        let multiplier = linear(cs.namespace(|| "leaky forward multiplier"), &[(&flag, 7)], 1)?;
        let product = mul(cs.namespace(|| "leaky activation numerator"), pre, &multiplier)?;
        rescale(cs.namespace(|| "leaky negative slope floor"), &product, 8)?
    } else {
        mul(cs.namespace(|| "ReLU"), pre, &flag)?
    };
    if !needs_derivative {
        return Ok((act, None));
    }
    // A sign test alone would assign derivative one at zero. Constrain the
    // zero test in both directions and enforce PyTorch's derivative zero there.
    let zero = AllocatedBit::alloc(cs.namespace(|| "is zero"), Some(pre.v == 0))?;
    let inv = AllocatedNum::alloc(cs.namespace(|| "zero inverse"), || {
        Ok(signed(pre.v).invert().unwrap_or(F::ZERO))
    })?;
    cs.enforce(
        || "zero test",
        |lc| lc + pre.a.get_variable(),
        |lc| lc + inv.get_variable(),
        |lc| lc + CS::one() - zero.get_variable(),
    );
    cs.enforce(
        || "zero iff",
        |lc| lc + pre.a.get_variable(),
        |lc| lc + zero.get_variable(),
        |lc| lc,
    );
    let positive = alloc(cs.namespace(|| "positive"), (pre.v > 0) as i128)?;
    cs.enforce(
        || "positive iff",
        |lc| lc + flag.a.get_variable(),
        |lc| lc + CS::one() - zero.get_variable(),
        |lc| lc + positive.a.get_variable(),
    );
    let derivative = if REPAIRED {
        // 8 if pre>0, 1 if pre<0, 0 if pre==0; backward divides by 8.
        linear(cs.namespace(|| "leaky derivative multiplier"), &[(&positive, 8), (&flag, -1)], 1)?
    } else { positive };
    Ok((act, Some(derivative)))
}

fn activation_backward<CS: ConstraintSystem<F>>(
    mut cs: CS, gradient: &Num, multiplier: &Num,
) -> Result<Num, SynthesisError> {
    let product = mul(cs.namespace(|| "derivative product"), gradient, multiplier)?;
    if REPAIRED { rescale(cs.namespace(|| "leaky derivative floor"), &product, 8) }
    else { Ok(product) }
}

impl TrainingCircuit {
    fn synthesize_stage<CS: ConstraintSystem<F>>(
        &self,
        cs: &mut CS,
        z: &[AllocatedNum<F>],
        calibration: bool,
        compact: bool,
    ) -> Result<Vec<AllocatedNum<F>>, SynthesisError> {
        let t = &self.witness.trace;
        for i in 0..11 {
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
        equal(cs.namespace(|| "requested sample"), &sample.a, &z[13]);
        equal(cs.namespace(|| "requested step"), &step.a, &z[14]);
        let mut p = Vec::with_capacity(1166);
        let mut next = Vec::with_capacity(1166);
        let mut x = Vec::with_capacity(3072);
        for i in 0..1166 {
            let n = alloc(
                cs.namespace(|| format!("before{i}")),
                t.before_params[i] as i128,
            )?;
            signed_range(cs.namespace(|| format!("before range{i}")), &n)?;
            p.push(n);
            if calibration && compact && i < 996 {
                next.push(p[i].clone());
                continue;
            }
            let n = alloc(
                cs.namespace(|| format!("after{i}")),
                t.after_params[i] as i128,
            )?;
            signed_range(cs.namespace(|| format!("after range{i}")), &n)?;
            next.push(n);
        }
        for i in 0..3072 {
            if calibration && compact && i >= 16 {
                // Padding is a circuit constant, not an unconstrained witness.
                // The existing data commitment still binds all 3072 entries.
                x.push(constant(cs.namespace(|| format!("zero padding{i}")), 0)?);
                continue;
            }
            let n = alloc(cs.namespace(|| format!("input{i}")), t.input[i] as i128)?;
            signed_range(cs.namespace(|| format!("input range{i}")), &n)?;
            x.push(n);
        }
        let label = alloc(cs.namespace(|| "label"), t.label as i128)?;
        let mut targets = Vec::with_capacity(10);
        for j in 0..10 {
            let b = AllocatedBit::alloc(
                cs.namespace(|| format!("class indicator{j}")),
                Some(t.label == j as i64),
            )?;
            let n = alloc(
                cs.namespace(|| format!("class indicator number{j}")),
                (t.label == j as i64) as i128,
            )?;
            cs.enforce(
                || format!("boolean class indicator{j}"),
                |lc| lc + n.a.get_variable() - b.get_variable(),
                |lc| lc + CS::one(),
                |lc| lc,
            );
            targets.push(n);
        }
        let ones = linear(
            cs.namespace(|| "one hot indicator sum"),
            &targets.iter().map(|n| (n, 1)).collect::<Vec<_>>(),
            -1,
        )?;
        let zero = constant(cs.namespace(|| "zero constant"), 0)?;
        equal(cs.namespace(|| "exactly one class"), &ones.a, &zero.a);
        let encoded_label = linear(
            cs.namespace(|| "label from class indicators"),
            &targets
                .iter()
                .enumerate()
                .map(|(i, n)| (n, i as i128))
                .collect::<Vec<_>>(),
            0,
        )?;
        equal(
            cs.namespace(|| "class binds label"),
            &encoded_label.a,
            &label.a,
        );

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
        equal(cs.namespace(|| "registered data commitment"), &dc, &z[15]);
        equal(cs.namespace(|| "registered before commitment"), &bc, &z[16]);
        equal(cs.namespace(|| "registered after commitment"), &ac, &z[17]);

        if calibration {
            calibration_graph(cs.namespace(|| "classifier calibration"), &p, &next, &x, &targets, &z[0], &self.masks)?;
        } else {
            vgg_graph(cs.namespace(|| "VGG11 training"), &p, &next, &x, &targets, &z[0], &self.masks)?;
        }
        let counter = AllocatedNum::alloc(cs.namespace(|| "counter increment"), || {
            Ok(z[12].get_value().ok_or(SynthesisError::AssignmentMissing)? + F::ONE)
        })?;
        cs.enforce(
            || "counter relation",
            |lc| lc + z[12].get_variable() + CS::one() - counter.get_variable(),
            |lc| lc + CS::one(),
            |lc| lc,
        );
        let mut out = z[..12].to_vec();
        out.push(counter);
        out.extend_from_slice(&z[18..]);
        for i in 0..5 {
            out.push(constant(cs.namespace(|| format!("queue padding{i}")), 0)?.a);
        }
        Ok(out)
    }
}

impl StepCircuit<F> for TrainingCircuit {
    fn arity(&self) -> usize { 13 + self.slots * 5 }
    fn synthesize<CS: ConstraintSystem<F>>(
        &self, cs: &mut CS, z: &[AllocatedNum<F>],
    ) -> Result<Vec<AllocatedNum<F>>, SynthesisError> {
        let compact = PROFILE == "cifar10-vgg11-calibration-compact-q65536-v1";
        self.synthesize_stage(cs, z, PROFILE == "cifar10-vgg11-calibration-q65536-v1" || compact, compact)
    }
}

fn check_request(expected: &Expected, witnesses: &[Witness]) -> Result<serde_json::Value, String> {
    use nova_snark::frontend::test_cs::TestConstraintSystem;
    if witnesses.len() != expected.queue.len() {
        return Err("witness count differs from server requests".into());
    }
    let start = Instant::now();
    let mut state = expected.state()?;
    let mut constraints = 0;
    for witness in witnesses {
        witness.validate()?;
        let mut cs = TestConstraintSystem::<F>::new();
        let z = state
            .into_iter()
            .enumerate()
            .map(|(i, f)| AllocatedNum::alloc(cs.namespace(|| format!("public{i}")), || Ok(f)))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| "public allocation failed")?;
        let circuit = TrainingCircuit {
            slots: expected.queue.len(),
            masks: expected.masks,
            witness: witness.clone(),
        };
        let out = circuit
            .synthesize(&mut cs, &z)
            .map_err(|_| "constraint synthesis failed")?;
        constraints = cs.num_constraints();
        // TestConstraintSystem::is_satisfied prints failing paths to stdout.
        // Keep the worker's stdout strictly JSON, including rejected requests.
        if cs.which_is_unsatisfied().is_some() {
            return Ok(
                serde_json::json!({"valid":false,"constraints":constraints,"profile":PROFILE,"check_seconds":start.elapsed().as_secs_f64(),"mode":"constraint-check-only"}),
            );
        }
        state = out
            .iter()
            .map(|n| n.get_value().ok_or("missing output assignment"))
            .collect::<Result<Vec<_>, _>>()?;
    }
    let valid =
        state[12] == F::from(witnesses.len() as u64) && state[13..].iter().all(|f| *f == F::ZERO);
    Ok(
        serde_json::json!({"valid":valid,"constraints":constraints,"profile":PROFILE,"steps":witnesses.len(),"check_seconds":start.elapsed().as_secs_f64(),"mode":"constraint-check-only"}),
    )
}
fn check_update<CS: ConstraintSystem<F>>(
    mut cs: CS,
    before: &Num,
    after: &Num,
    gradient: &Num,
) -> Result<(), SynthesisError> {
    let delta = sgd_delta(
        cs.namespace(|| "SGD rounded gradient"),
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
    // floor((g + divisor/2 - 1 + [g >= 0]) / divisor). The sign bit comes from the constrained
    // offset-binary decomposition, so a prover cannot choose the rounding side.
    let nonnegative = signed_range(cs.namespace(|| "gradient range and sign"), gradient)?;
    let adjusted = alloc(
        cs.namespace(|| "rounding numerator"),
        gradient.v + LEARNING_DENOMINATOR / 2 - 1 + (gradient.v >= 0) as i128,
    )?;
    cs.enforce(
        || "signed nearest rounding offset",
        |lc| {
            lc + gradient.a.get_variable() + (signed(LEARNING_DENOMINATOR / 2 - 1), CS::one()) + nonnegative.get_variable()
                - adjusted.a.get_variable()
        },
        |lc| lc + CS::one(),
        |lc| lc,
    );
    rescale(cs.namespace(|| "rounded quotient"), &adjusted, LEARNING_DENOMINATOR)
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
    training: Option<TrainingRequest>,
    joint: Option<JointExpected>,
    #[serde(default)]
    head_witnesses: Vec<Witness>,
}
fn execute(
    req: Request,
    cache: &mut HashMap<(usize, [bool; 11]), Keys>,
    training_store: &mut HashMap<u64, TrainingData>,
) -> Result<serde_json::Value, String> {
    if LEARNING_ONLY && req.op != "info" && req.op != "commit_batch" && req.training.is_none() {
        return Err("proof operations are disabled in the learning-only worker".into());
    }
    if req.op.ends_with("_joint") {
        if PROFILE != JOINT_PROFILE { return Err("joint requests require the joint circuit profile".into()); }
        return execute_joint(req);
    }
    if PROFILE == JOINT_PROFILE && req.op != "info" && req.op != "commit_batch" {
        return Err("joint profile requires an explicit joint proof operation".into());
    }
    if let Some(training) = req.training {
        return execute_training(&req.op, training, training_store);
    }
    if req.op == "info" {
        return Ok(
            serde_json::json!({"input_shape":[3,32,32],"classes":10,"parameters":1166,"layers":["conv1","conv2","conv3","conv4","conv5","conv6","conv7","conv8","fc1","fc2","fc3"],"max_requests":8,"profile":PROFILE,"learning_denominator":LEARNING_DENOMINATOR,"bounded_learning":BOUNDED_LEARNING,"activation_cap_real":if BOUNDED_LEARNING {64} else {0},"parameter_cap_real":if BOUNDED_LEARNING {8} else {0},"proofs_disabled":LEARNING_ONLY,"nova_version":"0.76.0","curve":"pallas-vesta","commitment":"Poseidon","polynomial_commitment":"IPA","proof_system":if LEARNING_ONLY {"disabled (learning-only)"} else {"Nova+Spartan compressed zero knowledge"}}),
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
            let end = if domain == 1 { 3073 } else { 1167 };
            let length = if domain == 1 { 3074 } else { 1167 };
            if item.values.len() != length || item.values[0] < 0 ||
                item.values[1..end].iter().any(|x| *x < -(BOUND as i64) || *x >= BOUND as i64) ||
                (domain == 1 && !(0..10).contains(&item.values[end])) {
                return Err("invalid bounded packed commitment message".into());
            }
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
    if req.op == "check" {
        return check_request(&expected, &req.witnesses);
    }
    if req.op != "prove" && req.op != "verify" {
        return Err("unknown operation".into());
    }
    if req.op == "prove" {
        if req.witnesses.len() != expected.queue.len() {
            return Err("witness count differs from server requests".into());
        }
        for witness in &req.witnesses {
            witness.validate()?;
        }
    }
    let key = (expected.queue.len(), expected.masks);
    let start = Instant::now();
    if !cache.contains_key(&key) {
        // Bound memory when optional layer selection visits many masks. The
        // default one/two-sample all-layer shapes remain cached together.
        if !cache.is_empty() {
            cache.clear();
        }
        eprintln!("Nova setup: {} requests, masks {:?}", key.0, key.1);
        let c = TrainingCircuit {
            slots: key.0,
            masks: key.1,
            witness: Witness::blank(),
        };
        let pp =
            PP::setup(&c, &*S1::ck_floor(), &*S2::ck_floor()).map_err(|_| "Nova setup failed")?;
        eprintln!("VGG11 public parameters ready: {} primary constraints", pp.num_constraints().0);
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
            for (index,c) in circuits.iter().enumerate() {
                eprintln!("VGG11 recursive fold {}/{}",index+1,circuits.len());
                recursive
                    .prove_step(&keys.pp, c)
                    .map_err(|_| "training constraints are unsatisfied")?;
            }
            recursive
                .verify(&keys.pp, key.0, &z0)
                .map_err(|_| "training constraints are unsatisfied")?;
            eprintln!("VGG11 compressing Nova proof with Spartan/IPA");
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
                    zn[12] == F::from(key.0 as u64)
                        && zn[13..].iter().all(|x| *x == F::ZERO)
                        && zn[..12] == z0[..12]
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
    let mut training_store = HashMap::new();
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
                .and_then(|r| execute(r, &mut cache, &mut training_store))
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

include!("vgg11_graph.rs");
include!("vgg11_calibration_graph.rs");
include!("vgg11_fast_training.rs");
include!("vgg11_joint.rs");
