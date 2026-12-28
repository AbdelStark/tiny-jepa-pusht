use crate::fixedpoint::{isqrt, round_div, sat_action};
use crate::format::Model;
use crate::nn::{cost, encode, propose, rollout};
use crate::prng::XorShift64Star;
use crate::sha256::plan_hash;

const IRWIN_HALL_N: usize = 12;
const IRWIN_HALL_MEAN: i64 = 6 * 65535;
const IRWIN_HALL_STD: i64 = 65536;
const MIN_STD: i32 = 256;

#[derive(Clone, Debug)]
pub struct PlanResult {
    pub actions: Vec<i16>,
    pub best_cost: i64,
    pub plan_sha256: String,
    pub imagined: Vec<Vec<i32>>,
    pub start_latent: Vec<i32>,
    pub goal_latent: Vec<i32>,
}

fn sample_action(rng: &mut XorShift64Star, mean: i32, std: i32) -> i32 {
    let mut total = 0i64;
    for _ in 0..IRWIN_HALL_N {
        total += i64::from(rng.next_u16());
    }
    let centered = total - IRWIN_HALL_MEAN;
    let noise = round_div(i64::from(std) * centered, IRWIN_HALL_STD);
    let sum = i64::from(mean) + noise;
    sat_action(if sum > i64::from(i32::MAX) {
        i32::MAX
    } else if sum < i64::from(i32::MIN) {
        i32::MIN
    } else {
        sum as i32
    })
}

pub fn plan(model: &Model, observation: &[u8], goal: &[u8], seed: Option<u64>) -> Result<PlanResult, String> {
    let start = encode(model, observation)?;
    let goal_z = encode(model, goal)?;
    let header = &model.header;
    let mut rng = XorShift64Star::new(seed.unwrap_or(header.cem_seed));
    let dim = header.horizon as usize * header.action_span();
    let mut mean = vec![0i32; dim];
    let mut std = vec![16384i32; dim];
    if let Some(proposal) = propose(model, &start, &goal_z)? {
        if proposal.len() != dim {
            return Err("proposal length mismatch".into());
        }
        mean = proposal;
    }

    let mut best_cost: Option<i64> = None;
    let mut best_plan = vec![0i32; dim];
    let samples = header.cem_samples as usize;
    let elites_n = header.cem_elites as usize;
    if elites_n == 0 || elites_n > samples {
        return Err("invalid CEM elite count".into());
    }

    for _ in 0..header.cem_iters {
        let mut candidates = vec![0i32; samples * dim];
        let mut costs = vec![0i64; samples];
        for sample in 0..samples {
            for d in 0..dim {
                candidates[sample * dim + d] = sample_action(&mut rng, mean[d], std[d]);
            }
            let plan_slice = &candidates[sample * dim..(sample + 1) * dim];
            let imagined = rollout(model, &start, plan_slice)?;
            let sample_cost = cost(imagined.last().unwrap(), &goal_z);
            costs[sample] = sample_cost;
            if best_cost.is_none() || sample_cost < best_cost.unwrap() {
                best_cost = Some(sample_cost);
                best_plan.copy_from_slice(plan_slice);
            }
        }
        let mut order: Vec<usize> = (0..samples).collect();
        order.sort_by_key(|i| (costs[*i], *i));
        let elites = &order[..elites_n];
        for d in 0..dim {
            let mut total = 0i64;
            for elite in elites {
                total += i64::from(candidates[elite * dim + d]);
            }
            let rounded = round_div(total, elites_n as i64);
            mean[d] = sat_action(if rounded > i64::from(i32::MAX) {
                i32::MAX
            } else if rounded < i64::from(i32::MIN) {
                i32::MIN
            } else {
                rounded as i32
            });
            let mut var_acc = 0i64;
            for elite in elites {
                let diff = i64::from(candidates[elite * dim + d]) - i64::from(mean[d]);
                var_acc += diff * diff;
            }
            let variance = var_acc / elites_n as i64;
            std[d] = (isqrt(variance) as i32).max(MIN_STD);
        }
    }

    let best_cost = best_cost.ok_or_else(|| "CEM produced no candidates".to_string())?;
    let imagined = rollout(model, &start, &best_plan)?;
    let actions: Vec<i16> = best_plan.iter().map(|v| *v as i16).collect();
    let plan_sha256 = plan_hash(&actions);
    Ok(PlanResult {
        actions,
        best_cost,
        plan_sha256,
        imagined,
        start_latent: start,
        goal_latent: goal_z,
    })
}
