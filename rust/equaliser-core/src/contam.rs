//! n-gram contamination probe, transcribed from `contamination.py`.
//!
//! Word characters follow Python's `\w` for ASCII (`[A-Za-z0-9_]`); for
//! non-ASCII the rule falls back to `char::is_alphanumeric`. That matches
//! Python on ASCII and Latin-1 text, which is the documented scope; the parity
//! test covers the shipped corpora and a mixed-ASCII sample.

use std::collections::HashSet;

fn is_word(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphanumeric() || c == '_'
    } else {
        c.is_alphanumeric()
    }
}

pub fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if is_word(ch) {
            for lower in ch.to_lowercase() {
                current.push(lower);
            }
        } else if !current.is_empty() {
            out.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

pub fn ngram_set(text: &str, n: usize) -> HashSet<Vec<String>> {
    let words = tokens(text);
    if words.len() < n || n == 0 {
        return HashSet::new();
    }
    let mut set = HashSet::new();
    for i in 0..=(words.len() - n) {
        set.insert(words[i..i + n].to_vec());
    }
    set
}

pub struct ScanRow {
    pub example_id: String,
    pub n_grams: usize,
    pub overlap: f64,
    pub status: &'static str,
}

pub struct ScanResult {
    pub rows: Vec<ScanRow>,
    pub flagged: usize,
    pub undecidable: usize,
    pub decidable: usize,
    pub contamination_rate: f64,
    pub reference_ngrams: usize,
}

pub fn scan(items: &[(String, String)], reference: &str, n: usize, threshold: f64) -> Result<ScanResult, String> {
    if n < 1 {
        return Err("n must be >= 1".into());
    }
    if !(0.0 < threshold && threshold <= 1.0) {
        return Err("threshold must be in (0, 1]".into());
    }
    let reference_set = ngram_set(reference, n);
    let mut rows = Vec::with_capacity(items.len());
    let mut flagged = 0;
    let mut undecidable = 0;
    for (id, text) in items {
        let grams = ngram_set(text, n);
        if grams.is_empty() {
            undecidable += 1;
            rows.push(ScanRow {
                example_id: id.clone(),
                n_grams: 0,
                overlap: 0.0,
                status: "undecidable",
            });
            continue;
        }
        let hits = grams.intersection(&reference_set).count();
        let fraction = hits as f64 / grams.len() as f64;
        let is_flagged = fraction >= threshold;
        if is_flagged {
            flagged += 1;
        }
        rows.push(ScanRow {
            example_id: id.clone(),
            n_grams: grams.len(),
            overlap: fraction,
            status: if is_flagged { "flagged" } else { "clear" },
        });
    }
    let decidable = rows.len() - undecidable;
    Ok(ScanResult {
        rows,
        flagged,
        undecidable,
        decidable,
        contamination_rate: if decidable > 0 {
            flagged as f64 / decidable as f64
        } else {
            0.0
        },
        reference_ngrams: reference_set.len(),
    })
}
