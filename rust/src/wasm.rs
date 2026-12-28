use crate::format::parse_jepa;
use crate::nn::{encode, rollout};
use crate::planner::plan;
use std::sync::Mutex;

static MODEL_BYTES: Mutex<Option<Vec<u8>>> = Mutex::new(None);
static LAST_HASH: Mutex<[u8; 64]> = Mutex::new([0u8; 64]);
static LAST_ACTIONS: Mutex<Vec<i16>> = Mutex::new(Vec::new());
static LAST_IMAGINED: Mutex<Vec<i32>> = Mutex::new(Vec::new());
static LAST_COST: Mutex<i64> = Mutex::new(0);
static LAST_ERROR: Mutex<Vec<u8>> = Mutex::new(Vec::new());

fn set_error(message: String) {
    *LAST_ERROR.lock().unwrap() = message.into_bytes();
}

#[no_mangle]
pub extern "C" fn jepa_alloc(len: usize) -> *mut u8 {
    let mut buf = vec![0u8; len];
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

#[no_mangle]
pub extern "C" fn jepa_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        drop(Vec::from_raw_parts(ptr, len, len));
    }
}

#[no_mangle]
pub extern "C" fn jepa_load(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() {
        set_error("null model pointer".into());
        return -1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec();
    match parse_jepa(&bytes) {
        Ok(_) => {
            *MODEL_BYTES.lock().unwrap() = Some(bytes);
            0
        }
        Err(err) => {
            set_error(err);
            -2
        }
    }
}

#[no_mangle]
pub extern "C" fn jepa_model_bytes() -> u32 {
    MODEL_BYTES
        .lock()
        .unwrap()
        .as_ref()
        .map(|b| b.len() as u32)
        .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn jepa_plan(
    obs_ptr: *const u8,
    goal_ptr: *const u8,
    img_bytes: usize,
    seed: u64,
) -> i32 {
    let model_bytes = match MODEL_BYTES.lock().unwrap().clone() {
        Some(bytes) => bytes,
        None => {
            set_error("model not loaded".into());
            return -1;
        }
    };
    let model = match parse_jepa(&model_bytes) {
        Ok(model) => model,
        Err(err) => {
            set_error(err);
            return -2;
        }
    };
    if obs_ptr.is_null() || goal_ptr.is_null() {
        set_error("null image pointer".into());
        return -3;
    }
    let obs = unsafe { std::slice::from_raw_parts(obs_ptr, img_bytes) };
    let goal = unsafe { std::slice::from_raw_parts(goal_ptr, img_bytes) };
    match plan(&model, obs, goal, Some(seed)) {
        Ok(result) => {
            let mut hash = [0u8; 64];
            let hex = result.plan_sha256.as_bytes();
            hash[..hex.len()].copy_from_slice(hex);
            *LAST_HASH.lock().unwrap() = hash;
            *LAST_ACTIONS.lock().unwrap() = result.actions;
            let mut imagined = Vec::new();
            for state in result.imagined {
                imagined.extend(state);
            }
            *LAST_IMAGINED.lock().unwrap() = imagined;
            *LAST_COST.lock().unwrap() = result.best_cost;
            0
        }
        Err(err) => {
            set_error(err);
            -4
        }
    }
}

#[no_mangle]
pub extern "C" fn jepa_action_count() -> u32 {
    LAST_ACTIONS.lock().unwrap().len() as u32
}

#[no_mangle]
pub extern "C" fn jepa_copy_actions(ptr: *mut i16, max_len: usize) -> u32 {
    let actions = LAST_ACTIONS.lock().unwrap();
    let n = actions.len().min(max_len);
    if !ptr.is_null() {
        unsafe {
            std::ptr::copy_nonoverlapping(actions.as_ptr(), ptr, n);
        }
    }
    n as u32
}

#[no_mangle]
pub extern "C" fn jepa_copy_hash(ptr: *mut u8, max_len: usize) -> u32 {
    let hash = LAST_HASH.lock().unwrap();
    let n = 64.min(max_len);
    if !ptr.is_null() {
        unsafe {
            std::ptr::copy_nonoverlapping(hash.as_ptr(), ptr, n);
        }
    }
    n as u32
}

#[no_mangle]
pub extern "C" fn jepa_best_cost() -> i64 {
    *LAST_COST.lock().unwrap()
}

#[no_mangle]
pub extern "C" fn jepa_imagined_len() -> u32 {
    LAST_IMAGINED.lock().unwrap().len() as u32
}

#[no_mangle]
pub extern "C" fn jepa_copy_imagined(ptr: *mut i32, max_len: usize) -> u32 {
    let imagined = LAST_IMAGINED.lock().unwrap();
    let n = imagined.len().min(max_len);
    if !ptr.is_null() {
        unsafe {
            std::ptr::copy_nonoverlapping(imagined.as_ptr(), ptr, n);
        }
    }
    n as u32
}

#[no_mangle]
pub extern "C" fn jepa_encode(obs_ptr: *const u8, img_bytes: usize, out_ptr: *mut i32, out_len: usize) -> i32 {
    let model_bytes = match MODEL_BYTES.lock().unwrap().clone() {
        Some(bytes) => bytes,
        None => return -1,
    };
    let model = match parse_jepa(&model_bytes) {
        Ok(model) => model,
        Err(err) => {
            set_error(err);
            return -2;
        }
    };
    let obs = unsafe { std::slice::from_raw_parts(obs_ptr, img_bytes) };
    match encode(&model, obs) {
        Ok(latent) => {
            let n = latent.len().min(out_len);
            unsafe {
                std::ptr::copy_nonoverlapping(latent.as_ptr(), out_ptr, n);
            }
            n as i32
        }
        Err(err) => {
            set_error(err);
            -4
        }
    }
}

#[no_mangle]
pub extern "C" fn jepa_rollout_plan(latent_ptr: *const i32, latent_len: usize, actions_ptr: *const i16, action_len: usize) -> i32 {
    let model_bytes = match MODEL_BYTES.lock().unwrap().clone() {
        Some(bytes) => bytes,
        None => return -1,
    };
    let model = match parse_jepa(&model_bytes) {
        Ok(model) => model,
        Err(err) => {
            set_error(err);
            return -2;
        }
    };
    let latent = unsafe { std::slice::from_raw_parts(latent_ptr, latent_len) };
    let actions_i16 = unsafe { std::slice::from_raw_parts(actions_ptr, action_len) };
    let actions: Vec<i32> = actions_i16.iter().map(|v| i32::from(*v)).collect();
    match rollout(&model, latent, &actions) {
        Ok(states) => {
            let mut imagined = Vec::new();
            for state in states {
                imagined.extend(state);
            }
            *LAST_IMAGINED.lock().unwrap() = imagined;
            0
        }
        Err(err) => {
            set_error(err);
            -4
        }
    }
}
