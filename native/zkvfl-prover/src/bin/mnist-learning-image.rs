// Training-only MNIST worker. Proof operations are rejected by execute().
const PROFILE: &str = "cifar10-vgg11-compact-q65536-v1";
const LEARNING_DENOMINATOR: i128 = 1024;
const LEARNING_ONLY: bool = true;
const BOUNDED_LEARNING: bool = false;
const USE_ZKCNN_SUMCHECK: bool = true;
const REPAIRED: bool = true;
include!("../vgg11_core.rs");
