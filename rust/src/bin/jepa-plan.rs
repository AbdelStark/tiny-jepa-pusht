use jepa_pusht::{plan, Model};
use std::{env, fs, process, time::Instant};

const USAGE: &str =
    "usage: jepa-plan --model M.jepa --obs OBS.rgb --goal GOAL.rgb [--seed N] [--out PLAN.i16]";

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let get = |flag: &str| {
        args.windows(2)
            .find(|p| p[0] == flag)
            .map(|p| p[1].as_str())
    };
    let read = |flag: &str| {
        let path = get(flag).ok_or_else(|| format!("{flag} is required\n{USAGE}"))?;
        fs::read(path).map_err(|e| format!("{path}: {e}"))
    };
    let model = Model::from_bytes(&read("--model")?)?;
    let (obs, goal) = (read("--obs")?, read("--goal")?);
    let seed = match get("--seed") {
        Some(s) => s
            .parse()
            .map_err(|_| "--seed must be an unsigned integer")?,
        None => model.header.cem_seed,
    };
    let started = Instant::now();
    let p = plan(&model, &obs, &goal, seed, model.header.cem, &[])?;
    let ms = started.elapsed().as_secs_f64() * 1e3;
    if let Some(path) = get("--out") {
        let bytes: Vec<u8> = p.actions.iter().flat_map(|a| a.to_le_bytes()).collect();
        fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))?;
    }
    println!(
        "{{\"plan_sha256\":\"{}\",\"cost\":{},\"plan_ms\":{ms:.2},\"model_bytes\":{},\"actions\":{:?}}}",
        p.hash, p.cost, model.file_bytes, p.actions
    );
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("{message}");
        process::exit(1);
    }
}
