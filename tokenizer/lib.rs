use std::{ffi::CStr, os::raw::c_char, panic::catch_unwind, ptr, slice};
use tokenizers::Tokenizer;

// Internal FFI. Model bytes and output buffers belong to the calling C++ object.
#[no_mangle]
pub unsafe extern "C" fn fd3_tok_new(data: *const u8, len: usize) -> *mut Tokenizer {
    catch_unwind(|| {
        let Ok(t) = Tokenizer::from_bytes(slice::from_raw_parts(data, len)) else {
            return ptr::null_mut();
        };
        let controls = [
            ("im_start", 248045),
            ("im_end", 248046),
            ("voice", 248081),
            ("semantic:0", 248099),
            ("semantic:4095", 252194),
        ];
        if controls
            .iter()
            .any(|(s, id)| t.token_to_id(&format!("<|{s}|>")) != Some(*id))
            || (0..16).any(|i| t.token_to_id(&format!("<|speaker:{i}|>")) != Some(248083 + i))
        {
            return ptr::null_mut();
        }
        Box::into_raw(Box::new(t))
    })
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn fd3_tok_free(tokenizer: *mut Tokenizer) {
    if !tokenizer.is_null() {
        drop(Box::from_raw(tokenizer));
    }
}

fn prompt(t: &Tokenizer, text: &str) -> Result<Vec<u32>, i32> {
    let reserved = [
        "<|im_start|>",
        "<|im_end|>",
        "<|voice|>",
        "<|text|>",
        "<|interleave|>",
        "<|semantic:",
    ];
    if text.trim().is_empty() || reserved.iter().any(|word| text.contains(word)) {
        return Err(-1);
    }
    for (i, _) in text.match_indices("<|speaker") {
        if !(0..16).any(|n| text[i..].starts_with(&format!("<|speaker:{n}|>"))) {
            return Err(-1);
        }
    }
    let tagged = if text.trim_start().starts_with("<|speaker:") {
        text.to_owned()
    } else {
        format!("<|speaker:0|> {text}")
    };
    let mut ids = Vec::new();
    for s in [
        "<|im_start|>system\n",
        "convert the provided text to speech",
        "<|im_end|>\n",
        "<|im_start|>user\n",
        &tagged,
        "<|im_end|>\n",
        "<|im_start|>assistant\n<|voice|>",
    ] {
        let encoded = t.encode(s, true).map_err(|_| -1)?;
        ids.extend_from_slice(encoded.get_ids());
    }
    Ok(ids)
}

#[no_mangle]
pub unsafe extern "C" fn fd3_tok_encode(
    t: *const Tokenizer,
    input: *const c_char,
    out: *mut u32,
    capacity: usize,
) -> i32 {
    catch_unwind(|| {
        let Ok(text) = CStr::from_ptr(input).to_str() else {
            return -1;
        };
        match prompt(&*t, text) {
            Ok(ids) if ids.len() <= capacity => {
                ptr::copy_nonoverlapping(ids.as_ptr(), out, ids.len());
                ids.len() as i32
            }
            Ok(_) => -2,
            Err(status) => status,
        }
    })
    .unwrap_or(-3)
}
