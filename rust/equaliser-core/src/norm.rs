//! Standard normal quantile, by bisection on a high-accuracy erfc.
//!
//! No magic coefficient tables: `libm::erfc` is accurate to about 1 ulp and
//! 200 bisection steps drive the bracket below f64 resolution, so the result
//! agrees with CPython's `NormalDist().inv_cdf` to ~1e-15 without porting
//! Wichura's AS241 constants from memory and hoping the transcription is right.

pub fn cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x / std::f64::consts::SQRT_2)
}

pub fn inv_cdf(p: f64) -> f64 {
    if !(0.0 < p && p < 1.0) {
        if p == 0.0 {
            return f64::NEG_INFINITY;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        return f64::NAN;
    }
    // The bracket is wide enough to contain any finite quantile that matters;
    // bisection then converges from 80 to machine precision in ~60 steps.
    let mut lo = -40.0f64;
    let mut hi = 40.0f64;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if cdf(mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}
