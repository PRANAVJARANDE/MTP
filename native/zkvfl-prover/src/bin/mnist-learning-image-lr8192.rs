// Learning-only continuation worker; proof operations remain disabled.
const PROFILE: &str = "cifar10-vgg11-compact-q65536-v1";
const LEARNING_DENOMINATOR: i128 = 8192;
const LEARNING_ONLY: bool = true;
const BOUNDED_LEARNING: bool = false;
const USE_ZKCNN_SUMCHECK: bool = true;
const REPAIRED: bool = true;
include!("../vgg11_core.rs");
