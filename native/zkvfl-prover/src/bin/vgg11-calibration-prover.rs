const PROFILE: &str = "cifar10-vgg11-calibration-q65536-v1";
const LEARNING_DENOMINATOR: i128 = 128;
const LEARNING_ONLY: bool = false;
const BOUNDED_LEARNING: bool = false;
const USE_ZKCNN_SUMCHECK: bool = true;
const REPAIRED: bool = true;
include!("../vgg11_core.rs");

#[cfg(test)]
mod calibration_tests {
    use super::*;

    #[test]
    fn out_of_range_output_is_rejected_before_target_subtraction() {
        let mut params = vec![0; 1166];
        params[996] = Q as i64;
        params[1156] = BOUND as i64 - 1;
        let mut features = vec![0; 3072];
        features[0] = Q as i32;
        assert!(fast_gradient(&params, &features, 0).is_err());
    }

    #[test]
    fn native_calibration_keeps_encoder_fixed() {
        let mut params = vec![17; 1166];
        let before = params.clone();
        fast_step(&mut params, &vec![0; 3072], 0).unwrap();
        assert_eq!(&params[..996], &before[..996]);
        assert_ne!(&params[996..], &before[996..]);
    }
}
