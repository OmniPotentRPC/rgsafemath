// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Every error type works with `?` in a function that returns a boxed error.

use std::error::Error;

use rgsafemath_core::eig_cert::ExactGevError;
use rgsafemath_core::exact::DenseResidualError;
use rgsafemath_core::goal_cert::GoalCertError;
use rgsafemath_core::ordered::OrderedError;
use rgsafemath_core::ozaki::OzakiError;
use rgsafemath_core::{CenteredCrtError, SimpsonError, SpdFactorError, simpson_sum_certified};

fn boxed(error: impl Error + Send + Sync + 'static) -> Box<dyn Error + Send + Sync> {
    error.into()
}

#[test]
fn every_error_type_converts_into_a_boxed_error_with_a_text() {
    for error in [
        boxed(CenteredCrtError::Shape),
        boxed(CenteredCrtError::RadiusExceedsBasis),
        boxed(CenteredCrtError::IncompatibleSplitK),
        boxed(DenseResidualError::Shape),
        boxed(ExactGevError::Shape),
        boxed(GoalCertError::Shape),
        boxed(OrderedError::Buffer),
        boxed(OzakiError::Shape),
        boxed(SimpsonError::Intervals),
        boxed(SimpsonError::NonFinite),
        boxed(SpdFactorError::Shape),
    ] {
        assert!(!error.to_string().is_empty(), "{error:?}");
    }
}

#[test]
fn a_refused_simpson_sum_reaches_the_caller_through_the_question_mark() {
    fn integral(samples: &[f64]) -> Result<f64, Box<dyn Error>> {
        Ok(simpson_sum_certified(samples, 0.5)?)
    }
    assert_eq!(integral(&[1.0, 1.0, 1.0]).unwrap(), 1.0);
    let error = integral(&[1.0, 1.0]).unwrap_err();
    assert_eq!(error.downcast_ref(), Some(&SimpsonError::Intervals));
    assert!(error.to_string().contains("two intervals"));
}
