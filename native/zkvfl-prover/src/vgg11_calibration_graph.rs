// Synthetic 16-dimensional features use the existing padded input commitment.
fn calibration_graph<CS: ConstraintSystem<F>>(
    mut cs: CS, p: &[Num], next: &[Num], x: &[Num], targets: &[Num],
    context: &AllocatedNum<F>, masks: &[bool; 11],
) -> Result<(), SynthesisError> {
    if masks[..10].iter().any(|m| *m) || !masks[10] {
        return Err(SynthesisError::Unsatisfiable("calibration checks fc3 only".into()));
    }
    let zero = constant(cs.namespace(|| "padding constant"), 0)?;
    for i in 16..3072 {
        equal(cs.namespace(|| format!("feature padding{i}")), &x[i].a, &zero.a);
    }
    for i in 0..996 {
        equal(cs.namespace(|| format!("frozen encoder{i}")), &p[i].a, &next[i].a);
    }
    for class in 0..10 {
        let start = 996 + class * 16;
        let sum = convolution_dot(cs.namespace(|| format!("classifier dot{class}")), &x[..16], &p[start..start + 16], context)?;
        let scaled = rescale(cs.namespace(|| format!("classifier rescale{class}")), &sum, Q)?;
        let output = linear(cs.namespace(|| format!("classifier output{class}")), &[(&scaled, 1), (&p[1156 + class], 1)], 0)?;
        signed_range(cs.namespace(|| format!("classifier output range{class}")), &output)?;
        let error = linear(cs.namespace(|| format!("calibration error{class}")), &[(&output, 1), (&targets[class], -Q)], 0)?;
        signed_range(cs.namespace(|| format!("calibration error range{class}")), &error)?;
        for feature in 0..16 {
            let product = mul(cs.namespace(|| format!("calibration gradient{class}_{feature}")), &error, &x[feature])?;
            let gradient = rescale(cs.namespace(|| format!("calibration gradient rescale{class}_{feature}")), &product, Q)?;
            let gradient = clipped(cs.namespace(|| format!("calibration gradient clip{class}_{feature}")), &gradient)?;
            let index = start + feature;
            check_update(cs.namespace(|| format!("calibration weight{index}")), &p[index], &next[index], &gradient)?;
        }
        let gradient = clipped(cs.namespace(|| format!("calibration bias clip{class}")), &error)?;
        check_update(cs.namespace(|| format!("calibration bias{class}")), &p[1156 + class], &next[1156 + class], &gradient)?;
    }
    Ok(())
}
