#[cfg(test)]
mod vgg_tests {
    use super::*;
    use nova_snark::frontend::test_cs::TestConstraintSystem;

    #[test]
    fn clipping_is_constrained_in_both_directions_and_at_boundaries() {
        for value in [-BOUND, -Q-1, -Q, -1, 0, 1, Q, Q+1, BOUND-1] {
            let mut cs=TestConstraintSystem::<F>::new();
            let g=alloc(cs.namespace(|| "raw"),value).unwrap();
            let result=clipped(cs.namespace(|| "clip"),&g).unwrap();
            assert_eq!(result.v,value.clamp(-Q,Q));
            assert!(cs.which_is_unsatisfied().is_none());
        }
    }

    #[test]
    fn max_pool_routes_to_first_maximum_with_ties_and_negative_values() {
        for values in [[-4,-2,-2,-3],[8,8,8,8],[-BOUND,BOUND-1,0,1]] {
            let mut cs=TestConstraintSystem::<F>::new();
            let input=values.iter().enumerate().map(|(i,v)|alloc(cs.namespace(||format!("cell{i}")),*v).unwrap()).collect::<Vec<_>>();
            let (maximum,route)=pool_cell(cs.namespace(|| "pool"),&input,true).unwrap();
            let winner=values.iter().position(|v| *v==*values.iter().max().unwrap()).unwrap();
            assert_eq!(maximum.v,values[winner]);
            for (i,r) in route.iter().enumerate(){assert_eq!(r.v,(i==winner) as i128);}
            assert!(cs.which_is_unsatisfied().is_none());
        }
    }

    #[test]
    fn packed_commitments_reject_digit_carry_ambiguity() {
        let message=vec![0i64;1167];
        let mut changed=message.clone();changed[1]=BOUND as i64;
        let request=Request{op:"commit_batch".into(),items:vec![CommitItem{domain:"checkpoint".into(),salt:"0".into(),values:changed}],expected:None,witnesses:vec![],proof:None,training:None,joint:None,head_witnesses:vec![]};
        assert!(execute(request,&mut HashMap::new(),&mut HashMap::new()).is_err());
        let mut changed=message.clone();changed[1]+=1;
        assert_ne!(commit(2,F::ZERO,&message),commit(2,F::ZERO,&changed));
    }
}
