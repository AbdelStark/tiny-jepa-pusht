//! Bit-exact integer JEPA world model and CEM planner for Push-T.

#![allow(clippy::too_many_arguments)]

pub mod ffi;
pub mod fixedpoint;
pub mod format;
pub mod model;
pub mod planner;
pub mod prng;
pub mod sha256;
pub mod sim;

pub use format::CemConfig;
pub use model::Model;
pub use planner::{plan, Plan};
