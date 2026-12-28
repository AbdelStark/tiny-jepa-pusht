use jepa_pusht::format::load_jepa;
use jepa_pusht::planner::plan;
use std::env;
use std::fs;
use std::process;

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|pair| pair[0] == flag).map(|pair| pair[1].clone())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let model_path = arg_value(&args, "--model").unwrap_or_else(|| fail("--model is required"));
    let obs_path = arg_value(&args, "--obs").unwrap_or_else(|| fail("--obs is required"));
    let goal_path = arg_value(&args, "--goal").unwrap_or_else(|| fail("--goal is required"));
    let out_path = arg_value(&args, "--out").unwrap_or_else(|| fail("--out is required"));
    let seed = arg_value(&args, "--seed").map(|s| s.parse::<u64>().unwrap_or_else(|_| fail("bad --seed")));

    let model = load_jepa(&model_path).unwrap_or_else(|e| fail(&e));
    let obs = fs::read(&obs_path).unwrap_or_else(|e| fail(&e.to_string()));
    let goal = fs::read(&goal_path).unwrap_or_else(|e| fail(&e.to_string()));
    let result = plan(&model, &obs, &goal, seed).unwrap_or_else(|e| fail(&e));
    let mut bytes = Vec::with_capacity(result.actions.len() * 2);
    for value in &result.actions {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&out_path, bytes).unwrap_or_else(|e| fail(&e.to_string()));
    let actions: Vec<i32> = result.actions.iter().map(|v| i32::from(*v)).collect();
    println!(
        "{{\"plan_sha256\":\"{}\",\"best_cost\":{},\"actions\":{:?},\"deployed_bytes\":{}}}",
        result.plan_sha256, result.best_cost, actions, model.raw_len
    );
}

fn fail(message: &str) -> ! {
    eprintln!("{message}");
    process::exit(1);
}
