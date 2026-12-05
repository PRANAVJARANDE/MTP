// Exact integer execution for large experiments. Audits independently constrain
// these updates using the existing training circuits and committed checkpoints.
use rayon::prelude::*;
#[derive(Clone, Default, Serialize)]
struct FastTelemetry { layer_peak_fixed: [i64;11], activation_clips: u64, parameter_projections: u64 }
thread_local! { static FAST_TELEMETRY: std::cell::RefCell<FastTelemetry> = std::cell::RefCell::new(FastTelemetry::default()); }
#[derive(Default, Deserialize)]
struct TrainingRequest {
    client_id: u64,
    #[serde(default)] images: Vec<Vec<i64>>,
    #[serde(default)] labels: Vec<i64>,
    #[serde(default)] data_salts: Vec<String>,
    #[serde(default)] params: Vec<i64>,
    #[serde(default)] schedule: Vec<usize>,
    #[serde(default)] checkpoint_salts: Vec<String>,
    #[serde(default)] step_indices: Vec<usize>,
    #[serde(default)] prototypes: bool,
}

#[derive(Default)]
struct TrainingData {
    images: Vec<Vec<i32>>, labels: Vec<i64>, schedule: Vec<usize>,
    snapshots: Vec<Vec<i64>>,
}

struct FastLayer {
    input: Vec<i64>, pre: Vec<i64>, routes: Vec<usize>,
    nin: usize, nout: usize, h: usize, start: usize, conv: bool,
}

fn floor_q(value: i128, divisor: i128) -> Result<i64, String> {
    i64::try_from(value.div_euclid(divisor)).map_err(|_| "fixed-point quotient exceeds i64 storage".into())
}

fn fast_limit() -> i64 { if BOUNDED_LEARNING { 1i64 << 32 } else { BOUND as i64 } }
fn fast_parameter_limit() -> i64 { if BOUNDED_LEARNING { 8 * Q as i64 } else { BOUND as i64 - 1 } }

fn fast_forward(params: &[i64], image: &[i32]) -> Result<(Vec<i64>, Vec<FastLayer>), String> {
    let mut input: Vec<i64> = image.iter().map(|v| *v as i64).collect();
    let mut caches = Vec::new();
    let (mut nin, mut h, mut start) = (3, 32, 0);
    for (layer, nout) in [1,2,2,2,4,4,4,4,16,16,10].into_iter().enumerate() {
        let conv = layer < 8;
        let fan = nin * if conv { 9 } else { 1 };
        let spatial = if conv { h * h } else { 1 };
        let bias = start + nout * fan;
        let mut pre = vec![0; nout * spatial];
        for oc in 0..nout {
            for pos in 0..spatial {
                let mut sum = 0i128;
                if conv {
                    for ic in 0..nin { for kr in 0..3 { for kc in 0..3 {
                        let r = (pos / h) as isize + kr as isize - 1;
                        let c = (pos % h) as isize + kc as isize - 1;
                        if r >= 0 && c >= 0 && r < h as isize && c < h as isize {
                            sum += params[start + oc*fan + ic*9 + kr*3 + kc] as i128
                                * input[ic*spatial + r as usize*h + c as usize] as i128;
                        }
                    }}}
                } else {
                    for ic in 0..nin { sum += params[start + oc*fan + ic] as i128 * input[ic] as i128; }
                }
                pre[oc*spatial + pos] = floor_q(sum, Q)?.checked_add(params[bias + oc]).ok_or("activation addition exceeds i64")?;
                if pre[oc*spatial + pos] < -fast_limit() || pre[oc*spatial + pos] >= fast_limit() {
                    return Err(format!("forward activation exceeds range: layer={} channel={} position={} value={} limit={}", layer+1,oc,pos,pre[oc*spatial+pos],fast_limit()));
                }
            }
        }
        let mut output: Vec<i64> = pre.iter().map(|v| if layer == 10 || *v > 0 { *v } else { v.div_euclid(8) }).collect();
        if BOUNDED_LEARNING {
            let peak=pre.iter().map(|v|v.abs()).max().unwrap_or(0);
            let mut clips=0;
            if layer != 10 { for value in &mut output { let old=*value; *value=(*value).clamp(-64*Q as i64,64*Q as i64); if old!=*value {clips+=1;} } }
            FAST_TELEMETRY.with(|t| {let mut t=t.borrow_mut();t.layer_peak_fixed[layer]=t.layer_peak_fixed[layer].max(peak);t.activation_clips+=clips;});
        }
        let mut routes = Vec::new();
        let old_h = h;
        if [0,1,3,5,7].contains(&layer) {
            let mut pooled = Vec::new();
            for oc in 0..nout { for r in 0..h/2 { for c in 0..h/2 {
                let base = oc*spatial + 2*r*h + 2*c;
                let positions = [base, base+1, base+h, base+h+1];
                let mut winner = positions[0];
                for index in positions.into_iter().skip(1) { if output[index] > output[winner] { winner = index; } }
                pooled.push(output[winner]); routes.push(winner);
            }}}
            output = pooled; h /= 2;
        }
        caches.push(FastLayer { input, pre, routes, nin, nout, h: old_h, start, conv });
        input = output; nin = nout; start = bias + nout;
    }
    Ok((input, caches))
}

fn fast_gradient(params: &[i64], image: &[i32], label: usize) -> Result<Vec<i64>, String> {
    let mut gradient = vec![0; 1166];
    if PROFILE == "cifar10-vgg11-calibration-q65536-v1" || PROFILE == "cifar10-vgg11-calibration-compact-q65536-v1" {
        for class in 0..10 {
            let sum: i128 = (0..16).map(|i| params[996 + class*16 + i] as i128 * image[i] as i128).sum();
            let output = floor_q(sum, Q)? + params[1156 + class];
            if output < -fast_limit() || output >= fast_limit() {
                return Err("classifier output exceeds circuit range".into());
            }
            let error = output - if class == label { Q as i64 } else { 0 };
            for i in 0..16 { gradient[996 + class*16 + i] = floor_q(error as i128 * image[i] as i128, Q)?; }
            gradient[1156 + class] = error;
        }
    } else {
        let (mut upstream, caches) = fast_forward(params, image)?;
        upstream[label] -= Q as i64;
        for layer in (0..11).rev() {
            if BOUNDED_LEARNING { for value in &mut upstream { *value=(*value).clamp(-64*Q as i64,64*Q as i64); } }
            let l = &caches[layer];
            let spatial = if l.conv { l.h * l.h } else { 1 };
            let fan = l.nin * if l.conv { 9 } else { 1 };
            let bias = l.start + l.nout * fan;
            if !l.routes.is_empty() {
                let mut routed = vec![0; l.pre.len()];
                for (i, route) in l.routes.iter().enumerate() { routed[*route] = upstream[i]; }
                upstream = routed;
            }
            let dz: Vec<i64> = upstream.iter().zip(&l.pre).map(|(g, pre)| {
                let activated = if *pre > 0 { *pre } else { pre.div_euclid(8) };
                if BOUNDED_LEARNING && layer != 10 && (activated <= -64*Q as i64 || activated >= 64*Q as i64) { return 0; }
                if layer == 10 || *pre > 0 { *g } else if *pre < 0 { g.div_euclid(8) } else { 0 }
            }).collect();
            if dz.iter().any(|value| *value < -fast_limit() || *value >= fast_limit()) {
                return Err("activation gradient exceeds circuit range".into());
            }
            let mut input_gradient = vec![0i128; l.input.len()];
            for oc in 0..l.nout {
                gradient[bias+oc] = dz[oc*spatial..(oc+1)*spatial].iter().sum();
                for ic in 0..l.nin {
                    for kr in 0..if l.conv { 3 } else { 1 } {
                        for kc in 0..if l.conv { 3 } else { 1 } {
                            let k = if l.conv { ic*9 + kr*3 + kc } else { ic };
                            let weight_index = l.start + oc*fan + k;
                            let mut sum = 0i128;
                            for pos in 0..spatial {
                                let input_index = if l.conv {
                                    let r = (pos/l.h) as isize + kr as isize - 1;
                                    let c = (pos%l.h) as isize + kc as isize - 1;
                                    if r < 0 || c < 0 || r >= l.h as isize || c >= l.h as isize { continue; }
                                    ic*spatial + r as usize*l.h + c as usize
                                } else { ic };
                                let g = dz[oc*spatial + pos] as i128;
                                sum += g * l.input[input_index] as i128;
                                if layer > 0 { input_gradient[input_index] += g * params[weight_index] as i128; }
                            }
                            gradient[weight_index] = floor_q(sum, Q)?;
                        }
                    }
                }
            }
            upstream = input_gradient.iter().map(|v| floor_q(*v, Q)).collect::<Result<Vec<_>,String>>()?;
        }
    }
    if !BOUNDED_LEARNING && gradient.iter().any(|value| *value < -(BOUND as i64) || *value >= BOUND as i64) {
        return Err("raw parameter gradient exceeds circuit range".into());
    }
    for value in &mut gradient { *value = (*value).clamp(-(Q as i64), Q as i64); }
    Ok(gradient)
}

fn fast_step(params: &mut [i64], image: &[i32], label: usize) -> Result<Vec<i64>, String> {
    let gradient = fast_gradient(params, image, label)?;
    for (value, g) in params.iter_mut().zip(&gradient) {
        let magnitude = (g.abs() + LEARNING_DENOMINATOR as i64 / 2) / LEARNING_DENOMINATOR as i64;
        *value -= g.signum() * magnitude;
        if BOUNDED_LEARNING { let old=*value; *value=(*value).clamp(-fast_parameter_limit(),fast_parameter_limit()); if old!=*value { FAST_TELEMETRY.with(|t|t.borrow_mut().parameter_projections+=1); } }
        if *value < -(BOUND as i64) || *value >= BOUND as i64 { return Err("training parameter exceeds circuit range".into()); }
    }
    Ok(gradient)
}

fn execute_training(op: &str, req: TrainingRequest, store: &mut HashMap<u64, TrainingData>) -> Result<serde_json::Value, String> {
    if op=="train_committed" || op=="evaluate_images" { FAST_TELEMETRY.with(|t|*t.borrow_mut()=FastTelemetry::default()); }
    if op == "register_training" || op == "register_evaluation" {
        if req.images.len() != req.labels.len() || req.images.is_empty() || (op == "register_training" && req.data_salts.len() != req.labels.len()) {
            return Err("invalid registered training data".into());
        }
        if req.images.iter().any(|x| x.len() != 3072 || x.iter().any(|v| *v < -(BOUND as i64) || *v >= BOUND as i64)) || req.labels.iter().any(|v| !(0..10).contains(v)) {
            return Err("invalid image or class range".into());
        }
        if (PROFILE == "cifar10-vgg11-calibration-q65536-v1" || PROFILE == "cifar10-vgg11-calibration-compact-q65536-v1") && req.images.iter().any(|x| x[16..].iter().any(|v| *v != 0)) {
            return Err("calibration feature padding must be zero".into());
        }
        let data = store.entry(req.client_id).or_default();
        let offset = data.images.len();
        let commitments = if op == "register_training" {
            req.images.par_iter().zip(&req.labels).enumerate().map(|(i, (image, label))| {
                let mut values = vec![(offset+i) as i64];
                values.extend(image); values.push(*label);
                Ok(decimal(commit(1, parse_field(&req.data_salts[i])?, &values)))
            }).collect::<Result<Vec<_>, String>>()?
        } else { Vec::new() };
        data.images.extend(req.images.into_iter().map(|x| x.into_iter().map(|v| v as i32).collect::<Vec<_>>()));
        data.labels.extend(req.labels);
        return Ok(serde_json::json!({"profile":PROFILE,"commitments":commitments}));
    }
    if op == "drop_training" { store.remove(&req.client_id); return Ok(serde_json::json!({"profile":PROFILE})); }
    let data = store.get_mut(&req.client_id).ok_or("unregistered training dataset")?;
    if op == "train_committed" || op == "evaluate_images" {
        if req.params.len() != 1166 || req.params.iter().any(|p| *p < -(BOUND as i64) || *p >= BOUND as i64 || (BOUNDED_LEARNING && p.abs()>fast_parameter_limit())) {
            return Err("invalid initial model parameters".into());
        }
    }
    if op == "evaluate_images" {
        let mut confusion = vec![vec![0u64;10];10];
        let mut loss = 0f64;
        for (image, label) in data.images.iter().zip(&data.labels) {
            let (mut output, _) = fast_forward(&req.params, image)?;
            let predicted = (0..10).max_by_key(|i| (output[*i], std::cmp::Reverse(*i))).unwrap();
            confusion[*label as usize][predicted] += 1;
            output[*label as usize] -= Q as i64;
            loss += output.iter().map(|v| (*v as f64 / Q as f64).powi(2) / 2.0).sum::<f64>();
        }
        return Ok(serde_json::json!({"profile":PROFILE,"loss":loss/data.labels.len() as f64,"confusion":confusion}));
    }
    if op == "replay_training" {
        let mut traces = Vec::new();
        for step in req.step_indices {
            if step >= data.schedule.len() { return Err("invalid replay step".into()); }
            let start = step / 128 * 128;
            let mut params = data.snapshots[step / 128].clone();
            for index in start..=step {
                let sample = data.schedule[index];
                let before = params.clone();
                fast_step(&mut params, &data.images[sample], data.labels[sample] as usize)?;
                if index == step {
                    traces.push(Trace { step_index: step as u64, sample_id: sample as u64,
                        before_params: before, input: data.images[sample].iter().map(|v| *v as i64).collect(), label: data.labels[sample], after_params: params.clone() });
                }
            }
        }
        return Ok(serde_json::json!({"profile":PROFILE,"traces":traces}));
    }
    if op != "train_committed" || req.schedule.is_empty() || req.checkpoint_salts.len() != req.schedule.len()+1 || req.schedule.iter().any(|i| *i >= data.images.len()) {
        return Err("invalid committed training request".into());
    }
    let started = Instant::now();
    let mut params = req.params;
    let mut messages = Vec::with_capacity(128);
    let mut commitments = Vec::with_capacity(req.schedule.len()+1);
    let mut gradient_sum = vec![0i64;1166];
    let mut training_seconds = 0.0;
    let schedule = req.schedule;
    let mut snapshots = Vec::new();
    for index in 0..=schedule.len() {
        let mut values = vec![index as i64]; values.extend(&params);
        messages.push(values);
        if messages.len() == 128 || index == schedule.len() {
            let offset = commitments.len();
            let batch = messages.par_iter().enumerate().map(|(i, values)| {
                Ok(decimal(commit(2, parse_field(&req.checkpoint_salts[offset+i])?, values)))
            }).collect::<Result<Vec<_>, String>>()?;
            commitments.extend(batch);
            messages.clear();
        }
        if index == schedule.len() { break; }
        if index % 128 == 0 { snapshots.push(params.clone()); }
        let sample = schedule[index];
        let t = Instant::now();
        let gradient = fast_step(&mut params, &data.images[sample], data.labels[sample] as usize)?;
        training_seconds += t.elapsed().as_secs_f64();
        for (sum, value) in gradient_sum.iter_mut().zip(gradient) { *sum += value; }
    }
    let committed_seconds = started.elapsed().as_secs_f64() - training_seconds;
    let feature_start = Instant::now();
    let mut prototypes = HashMap::new();
    if req.prototypes {
        let mut counts = [0u64;10];
        let mut sums = [[0f64;16];10];
        for (image, label) in data.images.iter().zip(&data.labels) {
            let (_, caches) = fast_forward(&params, image)?;
            counts[*label as usize] += 1;
            for i in 0..16 { sums[*label as usize][i] += caches[10].input[i] as f64 / Q as f64; }
        }
        for label in 0..10 {
            if counts[label] > 0 { prototypes.insert(label, sums[label].iter().map(|v| v / counts[label] as f64).collect::<Vec<_>>()); }
        }
    }
    data.schedule = schedule;
    data.snapshots = snapshots;
    Ok(serde_json::json!({"profile":PROFILE,"final_params":params,"checkpoints":commitments,"gradient_sum":gradient_sum,
        "training_seconds":training_seconds,"commitment_seconds":committed_seconds,"feature_seconds":feature_start.elapsed().as_secs_f64(),"prototypes":prototypes,
        "range_stats":FAST_TELEMETRY.with(|t|t.borrow().clone())}))
}
