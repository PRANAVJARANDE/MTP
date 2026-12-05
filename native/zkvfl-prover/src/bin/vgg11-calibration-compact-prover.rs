const PROFILE: &str = "cifar10-vgg11-calibration-compact-q65536-v1";
const LEARNING_DENOMINATOR: i128 = 128;
const LEARNING_ONLY: bool = false;
const BOUNDED_LEARNING: bool = false;
const USE_ZKCNN_SUMCHECK: bool = true;
const REPAIRED: bool = true;
include!("../vgg11_core.rs");
include!("../vgg11_tests.rs");
