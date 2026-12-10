// Token/tensor dimensions are model-bounded; benchmark ratios intentionally use f64.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss
)]

mod prompt;
mod runtime;
#[cfg(test)]
mod tests;

pub(super) use runtime::LocalTranslationEngine;
