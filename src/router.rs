//! Offline lexical router and external Transformer Router score loader.

use crate::ffi::META_MAX_EXPERTS;
use crate::registry::EXPERTS;

/// Score natural-language query into Q16 logits per domain expert (zero external dependencies).
pub fn score_query_q16(query: &str) -> [u32; META_MAX_EXPERTS] {
    let mut scores = [0u32; META_MAX_EXPERTS];
    let ql = query.to_ascii_lowercase();
    let tokens: Vec<&str> = ql
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .filter(|s| !s.is_empty())
        .collect();

    for (idx, exp) in EXPERTS.iter().enumerate() {
        let mut s: u32 = 0;
        let ename = exp.name.to_ascii_lowercase();
        for tok in &tokens {
            if *tok == ename {
                s = s.saturating_add(65_536);
            }
            for &kw in exp.keywords {
                if *tok == kw {
                    s = s.saturating_add(40_960);
                } else if kw.len() >= 4 && tok.len() >= 4 && (tok.contains(kw) || kw.contains(tok))
                {
                    s = s.saturating_add(24_576);
                }
            }
        }
        // Subtle phrase hits (multi-char substring on full lowercase query)
        if ql.contains("6-dof") && exp.name == "ROBO" {
            s = s.saturating_add(32_768);
        }
        if ql.contains("su3cl3") && exp.name == "LEX" {
            s = s.saturating_add(49_152);
        }
        scores[idx] = s;
    }
    scores
}

#[derive(Clone, Debug)]
pub struct ExternalScoreRecord {
    pub query: String,
    pub expected_id: usize,
    pub scores_q16: [u32; META_MAX_EXPERTS],
}

/// Parse minimal JSON emitted by `router/neural_router.py`:
/// {"records":[{"query":"...","expected_id":N,"scores_q16":[15 ints]}, ...]}
pub fn parse_scores_json(raw: &str) -> Result<Vec<ExternalScoreRecord>, String> {
    let mut out = Vec::new();
    let mut rest = raw;

    while let Some(pos) = rest.find("\"query\"") {
        let after_q = &rest[pos + 7..];
        let q_start = after_q
            .find('"')
            .ok_or_else(|| "malformed query string".to_string())?;
        let after_quote = &after_q[q_start + 1..];
        let q_end = after_quote
            .find('"')
            .ok_or_else(|| "unterminated query string".to_string())?;
        let query = after_quote[..q_end].to_string();

        let after_exp = after_quote[q_end + 1..]
            .find("\"expected_id\"")
            .ok_or_else(|| "missing expected_id".to_string())?;
        let exp_slice = &after_quote[q_end + 1 + after_exp + 13..];
        let colon = exp_slice.find(':').ok_or_else(|| "missing ':'".to_string())?;
        let num_str: String = exp_slice[colon + 1..]
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        let expected_id: usize = num_str
            .parse()
            .map_err(|_| format!("invalid expected_id: '{num_str}'"))?;

        let arr_pos = exp_slice
            .find("\"scores_q16\"")
            .ok_or_else(|| "missing scores_q16".to_string())?;
        let arr_slice = &exp_slice[arr_pos + 12..];
        let lb = arr_slice.find('[').ok_or_else(|| "missing '['".to_string())?;
        let rb = arr_slice[lb + 1..]
            .find(']')
            .ok_or_else(|| "missing ']'".to_string())?;
        let inner = &arr_slice[lb + 1..lb + 1 + rb];
        let mut scores = [0u32; META_MAX_EXPERTS];
        let vals: Vec<u32> = inner
            .split(',')
            .map(|p| p.trim().parse::<u32>().unwrap_or(0))
            .collect();
        if vals.len() != META_MAX_EXPERTS {
            return Err(format!(
                "expected {META_MAX_EXPERTS} scores_q16, got {}",
                vals.len()
            ));
        }
        scores.copy_from_slice(&vals);
        out.push(ExternalScoreRecord {
            query,
            expected_id,
            scores_q16: scores,
        });

        rest = &arr_slice[lb + 1 + rb + 1..];
    }

    if out.is_empty() {
        return Err("no score records found in JSON".to_string());
    }
    Ok(out)
}
