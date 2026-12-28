//! Deterministic integer cross-entropy method, following LeWM's CEM solver:
//! candidate 0 is the current mean, elites refit mean and std, the final mean is the plan.

use crate::fixedpoint::{isqrt, round_div, sat_action, ACTION_LIMIT};
use crate::format::CemConfig;
use crate::model::{cost, Model};
use crate::prng::XorShift64Star;
use crate::sha256::plan_hash;

#[derive(Clone, Debug)]
pub struct Plan {
    /// Normalized actions; `actions[i] / 8192` is in dataset standard deviations.
    pub actions: Vec<i16>,
    pub cost: i64,
    pub hash: String,
    /// Latents after 0..=blocks action blocks under `actions`.
    pub imagined: Vec<i16>,
    pub goal: Vec<i16>,
}

/// `warm` is the initial mean, and its length sets the horizon: passing the unexecuted tail of
/// the previous plan replans towards the same arrival time. An empty `warm` plans the full
/// horizon from the proposal network, or from zero without one.
pub fn plan(
    model: &Model,
    observation: &[u8],
    goal: &[u8],
    seed: u64,
    cem: CemConfig,
    warm: &[i16],
) -> Result<Plan, String> {
    cem.validate()?;
    let span = model.header.action_span();
    if !warm.len().is_multiple_of(span) || warm.len() > model.header.plan_len() {
        return Err("the warm start must be 0..=horizon whole action blocks".into());
    }
    let start = model.encode(observation)?;
    let goal = model.encode(goal)?;
    let mut rng = XorShift64Star::new(seed);
    let mut mean = if warm.is_empty() {
        model
            .propose(&start, &goal)
            .unwrap_or_else(|| vec![0i16; model.header.plan_len()])
    } else {
        warm.iter().map(|a| sat_action(i64::from(*a))).collect()
    };
    let dim = mean.len();
    let mut std = vec![i64::from(cem.init_std); dim];

    let mut candidates = vec![0i16; cem.samples * dim];
    let mut ranked: Vec<(i64, usize)> = Vec::with_capacity(cem.samples);
    let mut scratch = model.scratch();
    let mut z = start.clone();

    for _ in 0..cem.iters {
        ranked.clear();
        for (index, candidate) in candidates.chunks_exact_mut(dim).enumerate() {
            if index == 0 {
                candidate.copy_from_slice(&mean);
            } else {
                for ((a, m), s) in candidate.iter_mut().zip(&mean).zip(&std) {
                    *a = sat_action(i64::from(*m) + rng.gaussian(*s));
                }
            }
            z.copy_from_slice(&start);
            for block in candidate.chunks_exact(span) {
                model.step(&mut z, block, &mut scratch);
            }
            ranked.push((cost(&z, &goal), index));
        }
        // (cost, index) is a total order, so the elite set is unique.
        ranked.select_nth_unstable(cem.elites - 1);
        let elites = &ranked[..cem.elites];
        for d in 0..dim {
            let value = |e: &(i64, usize)| i64::from(candidates[e.1 * dim + d]);
            let m = round_div(elites.iter().map(value).sum(), cem.elites as i64);
            let ss: i64 = elites.iter().map(|e| (value(e) - m).pow(2)).sum();
            mean[d] = m as i16;
            std[d] = isqrt(ss / (cem.elites as i64 - 1)).max(i64::from(cem.min_std));
        }
    }
    debug_assert!(mean.iter().all(|a| i64::from(*a).abs() <= ACTION_LIMIT));

    let imagined = model.rollout(&start, &mean);
    let last = &imagined[imagined.len() - start.len()..];
    Ok(Plan {
        cost: cost(last, &goal),
        hash: plan_hash(&mean),
        actions: mean,
        imagined,
        goal,
    })
}

/// Environment action in Q16 for one normalized coordinate.
pub fn env_action_q16(model: &Model, axis: usize, q: i16) -> i32 {
    let scaled = i64::from(q) * i64::from(model.header.action_std_q16[axis]);
    model.header.action_mean_q16[axis] + round_div(scaled, 8192) as i32
}
