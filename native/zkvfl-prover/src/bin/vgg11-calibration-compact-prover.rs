const PROFILE: &str = "cifar10-vgg11-calibration-compact-q65536-v1";
const USE_ZKCNN_SUMCHECK: bool = true;
const REPAIRED: bool = true;
include!("../vgg11_core.rs");
include!("../vgg11_tests.rs");
