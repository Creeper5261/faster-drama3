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

fn tagged(text: &str) -> Result<String, i32> {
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
    Ok(if text.trim_start().starts_with("<|speaker:") {
        text.to_owned()
    } else {
        format!("<|speaker:0|> {text}")
    })
}

#[repr(C)]
pub struct Reference {
    text: *const c_char,
    frames: usize,
    offset: usize,
}

fn prompt(
    t: &Tokenizer,
    text: &str,
    refs: &mut [Reference],
    capacity: usize,
) -> Result<(Vec<u32>, usize), i32> {
    let mut ids = Vec::new();
    let add = |ids: &mut Vec<u32>, s: &str| -> Result<(), i32> {
        let encoded = t.encode(s, true).map_err(|_| -1)?;
        ids.extend_from_slice(encoded.get_ids());
        if ids.len() > capacity {
            return Err(-2);
        }
        Ok(())
    };
    add(&mut ids, "<|im_start|>system\n")?;
    let instruction = if refs.is_empty() {
        "convert the provided text to speech"
    } else {
        "convert the provided text to speech reference to the following:"
    };
    add(&mut ids, instruction)?;
    for (i, reference) in refs.iter_mut().enumerate() {
        let transcript = unsafe { CStr::from_ptr(reference.text) }
            .to_str()
            .map_err(|_| -1)?;
        let s = tagged(transcript)?;
        let body = s.trim_start();
        let stop = body.find("|>").ok_or(-1)? + 2;
        let (tag, rest) = body.split_at(stop);
        let spaces = &s[..s.len() - body.len()];
        let label = format!(
            "\n\n[Reference {}]\nText: {tag}{spaces}{rest}\nSpeech: ",
            i + 1
        );
        add(&mut ids, &label)?;
        reference.offset = ids.len();
        if reference.frames > capacity - ids.len() {
            return Err(-2);
        }
        ids.resize(ids.len() + reference.frames, 0);
    }
    add(&mut ids, "<|im_end|>\n")?;
    add(&mut ids, "<|im_start|>user\n")?;
    let prefix = ids.len();
    add(&mut ids, &tagged(text)?)?;
    add(&mut ids, "<|im_end|>\n")?;
    add(&mut ids, "<|im_start|>assistant\n<|voice|>")?;
    Ok((ids, prefix))
}

#[no_mangle]
pub unsafe extern "C" fn fd3_tok_encode(
    t: *const Tokenizer,
    input: *const c_char,
    out: *mut u32,
    capacity: usize,
    refs: *mut Reference,
    count: usize,
    prefix: *mut usize,
) -> i32 {
    catch_unwind(|| {
        let Ok(text) = CStr::from_ptr(input).to_str() else {
            return -1;
        };
        let entries = if count == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(refs, count)
        };
        match prompt(&*t, text, entries, capacity) {
            Ok((ids, end)) => {
                *prefix = end;
                ptr::copy_nonoverlapping(ids.as_ptr(), out, ids.len());
                ids.len() as i32
            }
            Err(status) => status,
        }
    })
    .unwrap_or(-3)
}
