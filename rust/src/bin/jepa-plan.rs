use jepa_pusht::{format::MAX_FILE, plan, Model};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;
use std::{env, process, time::Instant};

const USAGE: &str =
    "usage: jepa-plan --model M.jepa --obs OBS.rgb --goal GOAL.rgb [--seed N] [--out PLAN.i16]";

type Failure = (&'static str, &'static str);
const USAGE_ERROR: Failure = ("E_USAGE", "Invalid arguments. See --help.");

fn io_error(e: io::Error) -> Failure {
    if e.kind() == io::ErrorKind::Interrupted {
        ("E_CANCELLED", "Operation interrupted.")
    } else {
        ("E_IO", "Local file operation failed.")
    }
}

fn native_error(message: String) -> Failure {
    match message.split_once(' ').map(|p| p.0) {
        Some("E_LIMIT") => ("E_LIMIT", "Model exceeds the file limit."),
        Some("E_FORMAT") => ("E_FORMAT", "Invalid model format."),
        Some("E_INTEGRITY") => ("E_INTEGRITY", "Model digest mismatch."),
        Some("E_INPUT") => ("E_INPUT", "Invalid planner input."),
        _ => ("E_INTERNAL", "Planner failed."),
    }
}

fn read(path: &str, limit: usize) -> Result<Vec<u8>, Failure> {
    let file = File::open(path).map_err(io_error)?;
    if !file.metadata().map_err(io_error)?.is_file() {
        return Err(("E_IO", "Expected a regular file."));
    }
    let mut bytes = Vec::new();
    file.take((limit + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if limit != MAX_FILE && bytes.len() != limit {
        return Err(("E_INPUT", "Expected exactly 12288 RGB bytes."));
    }
    Ok(bytes)
}

fn check_output(out: &Path, inputs: [&str; 3]) -> Result<(), Failure> {
    let collision = ("E_CONFIG", "Output must be a distinct regular file.");
    if out.file_name().is_none() {
        return Err(collision);
    }
    match out.symlink_metadata() {
        Ok(meta) => {
            if !meta.is_file() {
                return Err(collision);
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if meta.nlink() > 1 {
                    return Err(collision);
                }
            }
            let path = out.canonicalize().map_err(io_error)?;
            for input in inputs {
                if Path::new(input).canonicalize().map_err(io_error)? == path {
                    return Err(collision);
                }
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        Err(e) => return Err(io_error(e)),
    }
    Ok(())
}

fn publish(out: &Path, actions: &[i16]) -> Result<(), Failure> {
    let name = out.file_name().ok_or(USAGE_ERROR)?.to_string_lossy();
    let tmp = out.with_file_name(format!(".{name}.part"));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&tmp)
        .map_err(|e| {
            if e.kind() == io::ErrorKind::AlreadyExists {
                ("E_BUSY", "Output reserved.")
            } else {
                io_error(e)
            }
        })?;
    let result = (|| -> io::Result<()> {
        for action in actions {
            file.write_all(&action.to_le_bytes())?;
        }
        file.flush()?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, out)?;
        #[cfg(unix)]
        {
            let parent = out
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            File::open(parent)?.sync_all()?;
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result.map_err(io_error)
}

fn run() -> Result<(), Failure> {
    let args: Vec<String> = env::args_os()
        .skip(1)
        .map(|s| s.into_string().map_err(|_| USAGE_ERROR))
        .collect::<Result<_, _>>()?;
    if args == ["--help"] || args == ["-h"] {
        println!("{USAGE}");
        return Ok(());
    }
    let mut opts = BTreeMap::new();
    if !args.len().is_multiple_of(2) {
        return Err(USAGE_ERROR);
    }
    for [key, value] in args.as_chunks::<2>().0 {
        if !matches!(
            key.as_str(),
            "--model" | "--obs" | "--goal" | "--seed" | "--out"
        ) || value.is_empty()
            || value.starts_with("--")
            || opts.insert(key.as_str(), value.as_str()).is_some()
        {
            return Err(USAGE_ERROR);
        }
    }
    let required = |key| opts.get(key).copied().ok_or(USAGE_ERROR);
    let inputs = [
        required("--model")?,
        required("--obs")?,
        required("--goal")?,
    ];
    let seed = opts
        .get("--seed")
        .map(|s| {
            if s.len() > 20
                || !s.bytes().all(|c| c.is_ascii_digit())
                || (s.starts_with('0') && s.len() > 1)
            {
                return Err(USAGE_ERROR);
            }
            s.parse::<u64>().map_err(|_| USAGE_ERROR)
        })
        .transpose()?;
    let output = opts.get("--out").map(Path::new);
    if let Some(out) = output {
        check_output(out, inputs)?;
    }
    let model = Model::from_bytes(&read(inputs[0], MAX_FILE)?).map_err(native_error)?;
    let obs = read(inputs[1], 12288)?;
    let goal = read(inputs[2], 12288)?;
    let started = Instant::now();
    let p = plan(
        &model,
        &obs,
        &goal,
        seed.unwrap_or(model.header().cem_seed),
        model.header().cem,
    )
    .map_err(native_error)?;
    let ms = started.elapsed().as_secs_f64() * 1000.;
    if let Some(out) = output {
        check_output(out, inputs)?;
        publish(out, &p.actions)?;
    }
    writeln!(io::stdout().lock(),
        "{{\"plan_sha256\":\"{}\",\"cost\":{},\"plan_ms\":{ms:.6},\"model_bytes\":{},\"actions\":{:?}}}",
        p.hash,p.cost,model.file_bytes,p.actions
    ).map_err(io_error)
}

fn main() {
    if let Err((code, message)) = run() {
        eprintln!("{{\"schema\":1,\"kind\":\"error\",\"stage\":\"plan\",\"code\":\"{code}\",\"message\":\"{message}\",\"retryable\":false,\"field\":null,\"run_id\":null}}");
        process::exit(match code {
            "E_USAGE" => 2,
            "E_CANCELLED" => 130,
            _ => 1,
        });
    }
}
