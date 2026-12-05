// Exact compact VGG11 graph. All forward layers are checked. Backpropagation
// traverses every dependency of the selected layer updates. Unselected updates
// are deliberately outside this sampled audit, not implicitly certified.
#[derive(Clone)]
struct LayerCache {
    input: Vec<Num>, derivatives: Vec<Num>, routing: Vec<Vec<Num>>,
    nin: usize, nout: usize, h: usize, start: usize, bias: usize, conv: bool,
}

fn wide_sign<CS: ConstraintSystem<F>>(mut cs: CS, n: &Num) -> Result<Num, SynthesisError> {
    // Differences of two signed 25-bit values require 26 signed bits.
    let bound = 1i128 << 25;
    let shifted = n.v + bound;
    let mut bits = Vec::new();
    for i in 0..26 {
        bits.push(AllocatedBit::alloc(cs.namespace(|| format!("bit{i}")), Some(shifted >= 0 && ((shifted >> i)&1)==1))?);
    }
    cs.enforce(|| "wide signed range", |lc| {
        let mut r = lc + (signed(bound), CS::one()) + n.a.get_variable();
        let mut coefficient = F::ONE;
        for bit in &bits { r = r - (coefficient, bit.get_variable()); coefficient = coefficient.double(); }
        r
    }, |lc| lc + CS::one(), |lc| lc);
    let flag = alloc(cs.namespace(|| "sign number"), (n.v >= 0) as i128)?;
    cs.enforce(|| "sign flag", |lc| lc + flag.a.get_variable() - bits[25].get_variable(), |lc| lc + CS::one(), |lc| lc);
    Ok(flag)
}

fn clipped<CS: ConstraintSystem<F>>(mut cs: CS, g: &Num) -> Result<Num, SynthesisError> {
    signed_range(cs.namespace(|| "raw gradient range"), g)?;
    let upper = linear(cs.namespace(|| "upper difference"), &[(g,1)], -Q)?;
    let lower = linear(cs.namespace(|| "lower difference"), &[(g,1)], Q)?;
    let above = wide_sign(cs.namespace(|| "above upper"), &upper)?;
    let above_lower = wide_sign(cs.namespace(|| "above lower"), &lower)?;
    let low_part = mul(cs.namespace(|| "lower clipped part"), &lower, &above_lower)?;
    let high_part = mul(cs.namespace(|| "upper clipped part"), &upper, &above)?;
    let out = linear(cs.namespace(|| "clip relation"), &[(&low_part,1),(&high_part,-1)], -Q)?;
    signed_range(cs.namespace(|| "clipped range"), &out)?;
    Ok(out)
}

fn pool_cell<CS: ConstraintSystem<F>>(mut cs: CS, cells: &[Num], derivative: bool) -> Result<(Num, Vec<Num>), SynthesisError> {
    let mut best = cells[0].clone();
    let mut routes = if derivative { vec![constant(cs.namespace(|| "first winner"),1)?] } else { vec![] };
    for i in 1..4 {
        let difference = linear(cs.namespace(|| format!("difference{i}")), &[(&best,1),(&cells[i],-1)],0)?;
        let keep = wide_sign(cs.namespace(|| format!("first argmax sign{i}")), &difference)?;
        let kept = mul(cs.namespace(|| format!("retained maximum{i}")), &difference,&keep)?;
        best = linear(cs.namespace(|| format!("maximum{i}")), &[(&cells[i],1),(&kept,1)],0)?;
        if derivative {
            for (j,r) in routes.iter_mut().enumerate() { *r = mul(cs.namespace(|| format!("winner{i}_{j}")), r,&keep)?; }
            routes.push(linear(cs.namespace(|| format!("new winner{i}")), &[(&keep,-1)],1)?);
        }
    }
    Ok((best,routes))
}

fn patch_at(input: &[Num], nin: usize, h: usize, r: usize, c: usize, zero: &Num) -> Vec<Num> {
    let mut patch = Vec::with_capacity(nin*9);
    for ic in 0..nin { for kr in 0..3 { for kc in 0..3 {
        let rr = r as isize + kr as isize - 1;
        let cc = c as isize + kc as isize - 1;
        patch.push(if rr < 0 || cc < 0 || rr >= h as isize || cc >= h as isize { zero.clone() }
                   else { input[ic*h*h + rr as usize*h + cc as usize].clone() });
    }}}
    patch
}

fn vgg_graph<CS: ConstraintSystem<F>>(mut cs: CS, p: &[Num], next: &[Num], x: &[Num], targets: &[Num], context: &AllocatedNum<F>, masks: &[bool;11]) -> Result<(), SynthesisError> {
    let widths = [1,2,2,2,4,4,4,4,16,16,10];
    let first = masks.iter().position(|m| *m).ok_or(SynthesisError::Unsatisfiable("empty layer selection".into()))?;
    let zero = constant(cs.namespace(|| "padding zero"),0)?;
    let mut a = x.to_vec();
    let mut h = 32usize;
    let mut nin = 3usize;
    let mut start = 0usize;
    let mut caches = Vec::new();
    for layer in 0..11 {
        let nout = widths[layer];
        let conv = layer < 8;
        let fan = nin * if conv {9} else {1};
        let bias = start + nout*fan;
        let spatial = if conv {h*h} else {1};
        let mut output = Vec::new();
        let mut derivatives = Vec::new();
        for oc in 0..nout { for pos in 0..spatial {
            let name = format!("forward{layer}_{oc}_{pos}");
            let mut sub = cs.namespace(|| name);
            let patch = if conv { patch_at(&a,nin,h,pos/h,pos%h,&zero) } else { a.clone() };
            // Direct constraints for convolution patches; Algorithm 1-style
            // constrained sumcheck for dense dots. No FFT/GKR claim is made.
            let sum = if conv { dot(sub.namespace(|| "dot"), &patch,&p[start+oc*fan..start+(oc+1)*fan])? }
                      else { convolution_dot(sub.namespace(|| "sumcheck dot"), &patch,&p[start+oc*fan..start+(oc+1)*fan],context)? };
            let scaled = rescale(sub.namespace(|| "fixed point floor"),&sum,Q)?;
            let pre = linear(sub.namespace(|| "bias"), &[(&scaled,1),(&p[bias+oc],1)],0)?;
            if layer < 10 {
                let (act,derivative) = relu(sub.namespace(|| "leaky activation"),&pre,layer>=first)?;
                output.push(act);
                if let Some(d)=derivative { derivatives.push(d); }
            } else { signed_range(sub.namespace(|| "output range"),&pre)?; output.push(pre); }
        }}
        let pool = [0,1,3,5,7].contains(&layer);
        let mut routing = Vec::new();
        let old_h = h;
        if pool {
            let mut pooled = Vec::new();
            for oc in 0..nout { for r in 0..h/2 { for c in 0..h/2 {
                let base = oc*h*h + 2*r*h + 2*c;
                let cells = [output[base].clone(),output[base+1].clone(),output[base+h].clone(),output[base+h+1].clone()];
                let (maximum,route) = pool_cell(cs.namespace(|| format!("pool{layer}_{oc}_{r}_{c}")),&cells,layer>=first)?;
                pooled.push(maximum); routing.push(route);
            }}}
            output=pooled; h/=2;
        }
        caches.push(LayerCache{input:a,derivatives,routing,nin,nout,h:old_h,start,bias,conv});
        a=output; nin=nout; start=bias+nout;
    }
    assert_eq!(start,1166);
    let mut upstream = Vec::new();
    for oc in 0..10 {
        let error = linear(cs.namespace(|| format!("squared loss derivative{oc}")), &[(&a[oc],1),(&targets[oc],-Q)],0)?;
        signed_range(cs.namespace(|| format!("error range{oc}")),&error)?;
        upstream.push(error);
    }
    for layer in (first..11).rev() {
        let l=&caches[layer];
        let fan = l.nin * if l.conv {9} else {1};
        let spatial = if l.conv {l.h*l.h} else {1};
        if !l.routing.is_empty() {
            let mut routed=vec![zero.clone();l.nout*spatial];
            let hh=l.h/2;
            for oc in 0..l.nout { for r in 0..hh { for c in 0..hh {
                let idx=oc*hh*hh+r*hh+c;
                let base=oc*spatial+2*r*l.h+2*c;
                for (j,offset) in [0,1,l.h,l.h+1].iter().enumerate() {
                    routed[base+offset]=mul(cs.namespace(|| format!("pool backward{layer}_{idx}_{j}")),&upstream[idx],&l.routing[idx][j])?;
                }
            }}}
            upstream=routed;
        }
        let dz = if layer==10 {upstream.clone()} else {
            upstream.iter().zip(&l.derivatives).enumerate().map(|(i,(g,d))|
                activation_backward(cs.namespace(|| format!("activation backward{layer}_{i}")),g,d)
            ).collect::<Result<Vec<_>,_>>()?
        };
        if masks[layer] {
            for oc in 0..l.nout {
                for k in 0..fan {
                    let mut inputs=Vec::new();
                    if l.conv {
                        let ic=k/9; let kr=(k%9)/3; let kc=k%3;
                        for pos in 0..spatial {
                            let rr=(pos/l.h) as isize+kr as isize-1;
                            let cc=(pos%l.h) as isize+kc as isize-1;
                            inputs.push(if rr<0 || cc<0 || rr>=l.h as isize || cc>=l.h as isize {zero.clone()}
                                        else {l.input[ic*spatial+rr as usize*l.h+cc as usize].clone()});
                        }
                    } else {inputs.push(l.input[k].clone());}
                    let sum=dot(cs.namespace(|| format!("weight grad dot{layer}_{oc}_{k}")),&dz[oc*spatial..(oc+1)*spatial],&inputs)?;
                    let g=rescale(cs.namespace(|| format!("weight grad floor{layer}_{oc}_{k}")),&sum,Q)?;
                    let g=clipped(cs.namespace(|| format!("weight grad clip{layer}_{oc}_{k}")),&g)?;
                    let idx=l.start+oc*fan+k;
                    check_update(cs.namespace(|| format!("weight update{layer}_{idx}")),&p[idx],&next[idx],&g)?;
                }
                let g=linear(cs.namespace(|| format!("bias gradient{layer}_{oc}")),&dz[oc*spatial..(oc+1)*spatial].iter().map(|n|(n,1)).collect::<Vec<_>>(),0)?;
                let g=clipped(cs.namespace(|| format!("bias grad clip{layer}_{oc}")),&g)?;
                check_update(cs.namespace(|| format!("bias update{layer}_{oc}")),&p[l.bias+oc],&next[l.bias+oc],&g)?;
            }
        }
        if layer>first {
            let mut dx=Vec::new();
            if l.conv {
                for ic in 0..l.nin { for pos in 0..spatial {
                    let r=pos/l.h; let c=pos%l.h;
                    let mut weights=Vec::new(); let mut grads=Vec::new();
                    for oc in 0..l.nout { for kr in 0..3 { for kc in 0..3 {
                        let rr=r as isize-kr as isize+1;
                        let cc=c as isize-kc as isize+1;
                        if rr>=0 && cc>=0 && rr<l.h as isize && cc<l.h as isize {
                            weights.push(p[l.start+oc*fan+ic*9+kr*3+kc].clone());
                            grads.push(dz[oc*spatial+rr as usize*l.h+cc as usize].clone());
                        }
                    }}}
                    let sum=dot(cs.namespace(|| format!("input gradient dot{layer}_{ic}_{pos}")),&weights,&grads)?;
                    dx.push(rescale(cs.namespace(|| format!("input gradient floor{layer}_{ic}_{pos}")),&sum,Q)?);
                }}
            } else {
                for ic in 0..l.nin {
                    let weights=(0..l.nout).map(|oc|p[l.start+oc*fan+ic].clone()).collect::<Vec<_>>();
                    let sum=dot(cs.namespace(|| format!("dense input gradient{layer}_{ic}")),&weights,&dz)?;
                    dx.push(rescale(cs.namespace(|| format!("dense input gradient floor{layer}_{ic}")),&sum,Q)?);
                }
            }
            upstream=dx;
        }
    }
    Ok(())
}
