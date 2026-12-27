use serde::Serialize;

/// Repeated measurements. The median is the headline number; the spread shows whether it can be
/// trusted.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Summary {
    pub median: f64,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    /// Sample standard deviation divided by the mean, in percent.
    pub cv_percent: f64,
    pub samples: Vec<f64>,
}

impl Summary {
    pub fn new(samples: Vec<f64>) -> Self {
        let mut s = samples.clone();
        s.sort_by(f64::total_cmp);
        let n = s.len();
        if n == 0 {
            return Self::default();
        }
        let mean = s.iter().sum::<f64>() / n as f64;
        let var = s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n.max(2) - 1) as f64;
        Self {
            median: (s[(n - 1) / 2] + s[n / 2]) / 2.0,
            min: s[0],
            max: s[n - 1],
            mean,
            cv_percent: if mean == 0.0 {
                0.0
            } else {
                var.sqrt() / mean * 100.0
            },
            samples,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarises() {
        let s = Summary::new(vec![4.0, 1.0, 3.0, 2.0]);
        assert_eq!((s.median, s.min, s.max, s.mean), (2.5, 1.0, 4.0, 2.5));
        assert!((s.cv_percent - 51.64).abs() < 0.01);
        assert_eq!(Summary::new(vec![7.0]).cv_percent, 0.0);
        assert_eq!(Summary::new(vec![]).median, 0.0);
    }
}
