//! Native, bounded-memory conversion of the official FP8 Drama-3 checkpoint.
mod checkpoint;
mod codec;
mod source;
use anyhow::{bail, ensure, Context, Result};
use half::f16;
use rayon::prelude::*;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Read, Seek, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const F32: u32 = 0;
const F16: u32 = 1;
const Q8: u32 = 8;
const Q4: u32 = 12;
fn bf(b: &[u8]) -> f32 {
    f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)
}
fn elements(shape: &[usize]) -> Result<usize> {
    ensure!((1..=4).contains(&shape.len()) && !shape.contains(&0));
    shape.iter().try_fold(1usize, |p, &v| {
        p.checked_mul(v)
            .filter(|&n| n <= 1 << 30)
            .context("invalid shape")
    })
}
fn read(dir: &Path, name: &str, max: u64) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    File::open(dir.join(name))
        .with_context(|| name.to_string())?
        .take(max + 1)
        .read_to_end(&mut data)?;
    ensure!(data.len() as u64 <= max, "oversized {name}");
    Ok(data)
}
fn bytes(kind: u32, n: usize) -> usize {
    match kind {
        Q4 => n / 256 * 144,
        Q8 => n / 32 * 34,
        F16 => n * 2,
        F32 => n * 4,
        _ => unreachable!(),
    }
}
extern "C" {
    fn fd3_pack(q4: bool, src: *const f32, dst: *mut u8, n: usize) -> bool;
}
fn pack(v: &[f32], kind: u32) -> Result<Vec<u8>> {
    ensure!(
        v.iter().all(|x| x.is_finite() && x.abs() <= 65504.),
        "nonfinite or out-of-range weights"
    );
    let mut out = vec![0; bytes(kind, v.len())];
    match kind {
        Q4 | Q8 => {
            ensure!(v.len() % (if kind == Q4 { 256 } else { 32 }) == 0);
            // Input is block-aligned in length and output capacity matches GGML block sizes.
            ensure!(
                unsafe { fd3_pack(kind == Q4, v.as_ptr(), out.as_mut_ptr(), v.len()) },
                "failed quantization"
            );
        }
        F16 => {
            for (x, b) in v.iter().zip(out.chunks_exact_mut(2)) {
                b.copy_from_slice(&f16::from_f32(*x).to_le_bytes());
            }
        }
        F32 => {
            for (x, b) in v.iter().zip(out.chunks_exact_mut(4)) {
                b.copy_from_slice(&x.to_le_bytes());
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

struct Tensor {
    name: String,
    shape: Vec<usize>,
    kind: u32,
}
impl Tensor {
    fn codec(key: &str, shape: Vec<usize>) -> Self {
        Self {
            name: format!("codec_weights/{key}"),
            shape,
            kind: F16,
        }
    }
    fn model(key: &str, shape: Vec<usize>, kind: u32) -> Self {
        Self {
            name: format!("model_weights/{key}"),
            shape,
            kind,
        }
    }
}
fn string(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes())
}
fn header(ts: &[Tensor], tokenizer: &[u8]) -> Result<(Vec<u8>, Vec<u64>)> {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((ts.len() as u64).to_le_bytes());
    b.extend(4u64.to_le_bytes());
    string(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    string(&mut b, "drama3");
    string(&mut b, "drama3.version");
    b.extend(4u32.to_le_bytes());
    b.extend(1u32.to_le_bytes());
    string(&mut b, "drama3.tokenizer");
    b.extend(9u32.to_le_bytes());
    b.extend(0u32.to_le_bytes());
    b.extend((tokenizer.len() as u64).to_le_bytes());
    b.extend(tokenizer);
    string(&mut b, "drama3.tensor_names");
    b.extend(9u32.to_le_bytes());
    b.extend(8u32.to_le_bytes());
    b.extend((ts.len() as u64).to_le_bytes());
    for t in ts {
        string(&mut b, &t.name);
    }
    let mut offsets = vec![0u64];
    for (i, t) in ts.iter().enumerate() {
        let offset = *offsets.last().unwrap();
        string(&mut b, &format!("_fd3.{i}"));
        b.extend((t.shape.len() as u32).to_le_bytes());
        for &n in t.shape.iter().rev() {
            b.extend((n as u64).to_le_bytes());
        }
        b.extend(t.kind.to_le_bytes());
        b.extend(offset.to_le_bytes());
        offsets.push(offset + (bytes(t.kind, elements(&t.shape)?) as u64).next_multiple_of(32));
    }
    b.resize(b.len().next_multiple_of(32), 0);
    Ok((b, offsets))
}
fn run(dir: &Path, path: &Path, check: bool, resume: bool, expert_kind: u32) -> Result<()> {
    let start = Instant::now();
    ensure!(check || !path.try_exists()?, "destination already exists");
    let tokenizer = read(dir, "tokenizer.json", 64 << 20)?;
    let tok: serde_json::Value = serde_json::from_slice(&tokenizer)?;
    ensure!(tok["model"]["vocab"].is_object(), "invalid tokenizer");
    drop(tok);
    let mut source = source::Shards::open(dir)?;
    let mut codec = codec::Codec::open(&dir.join("codec.pth")).context("codec.pth")?;
    let mut ts = source.tensors(expert_kind)?;
    ts.extend(codec.tensors());
    ensure!(ts.len() == 1386, "unexpected tensor count {}", ts.len());
    let (hdr, offsets) = header(&ts, &tokenizer)?;
    let total = hdr.len() as u64 + offsets.last().unwrap();
    eprintln!(
        "{} tensors, {} bytes, {} CPU workers",
        ts.len(),
        total,
        rayon::current_num_threads()
    );
    if check {
        return Ok(());
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".part");
    let tmp = PathBuf::from(tmp);
    let identity = resume
        .then(|| checkpoint::identity(dir, source.inputs(), &hdr))
        .transpose()?;
    let (output, done) = checkpoint::Output::open(&tmp, identity.as_deref(), &hdr, &offsets)?;
    let mut out = BufWriter::with_capacity(4 << 20, output);
    for (i, t) in ts.iter().enumerate().skip(done) {
        if let Some(name) = t.name.strip_prefix("codec_weights/") {
            codec.write(name, &mut out)
        } else {
            source.write(t, &mut out)
        }
        .with_context(|| t.name.clone())?;
        let end = hdr.len() as u64 + offsets[i + 1];
        let pos = out.stream_position()?;
        ensure!(
            pos <= end && end - pos < 32,
            "wrong payload size for {}",
            t.name
        );
        out.write_all(&[0; 32][..(end - pos) as usize])?;
        if resume {
            out.flush()?;
            out.get_mut().mark(end)?;
        }
        if (i < 120 && i % 3 == 2) || i % 100 == 99 || i + 1 == ts.len() {
            eprintln!(
                "{}/{} {:.2}s {} bytes {}",
                i + 1,
                ts.len(),
                start.elapsed().as_secs_f64(),
                end,
                t.name
            );
        }
    }
    out.flush()?;
    out.into_inner()
        .map_err(|e| e.into_error())?
        .finish(total)?;
    // Atomic no-clobber publication on the same volume.
    fs::hard_link(&tmp, path).context("cannot publish model; completed data retained in .part")?;
    fs::remove_file(tmp)?;
    Ok(())
}
fn main() -> Result<()> {
    let mut a: Vec<_> = std::env::args_os().skip(1).collect();
    const USAGE: &str = "fd3-convert [--experts q4_k|q8_0] [--resume] INPUT_DIR OUTPUT.gguf\nfd3-convert [--experts q4_k|q8_0] --check INPUT_DIR";
    if a.len() == 1 && a[0] == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    let (mut resume, mut check, mut kind) = (false, false, None);
    while let Some(flag) = a.first().and_then(|v| v.to_str()) {
        match flag {
            "--resume" if !resume => resume = true,
            "--check" if !check => check = true,
            "--experts" if kind.is_none() => {
                a.remove(0);
                kind = Some(match a.first().and_then(|v| v.to_str()) {
                    Some("q4_k") => Q4,
                    Some("q8_0") => Q8,
                    _ => bail!("expected --experts q4_k or q8_0"),
                });
            }
            opt if opt.starts_with("--") => bail!("{USAGE}"),
            _ => break,
        }
        a.remove(0);
    }
    ensure!(!check || !resume, "{USAGE}");
    ensure!(a.len() == if check { 1 } else { 2 }, "{USAGE}");
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build_global()?;
    run(
        Path::new(&a[0]),
        Path::new(a.last().unwrap()),
        check,
        resume,
        kind.unwrap_or(Q4),
    )
}

fn reserve(file: &File, total: u64) -> std::io::Result<()> {
    // NTFS compression can reserve almost twice the payload while writing GGUF.
    #[cfg(windows)]
    {
        use std::os::windows::{fs::MetadataExt, io::AsRawHandle};
        extern "C" {
            fn fd3_uncompress(file: std::os::windows::io::RawHandle) -> bool;
        }
        const FILE_ATTRIBUTE_COMPRESSED: u32 = 0x800;
        if file.metadata()?.file_attributes() & FILE_ATTRIBUTE_COMPRESSED != 0
            && !unsafe { fd3_uncompress(file.as_raw_handle()) }
        {
            return Err(std::io::Error::last_os_error());
        }
    }
    file.set_len(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_payloads() {
        assert!(elements(&[usize::MAX, 256]).is_err());
        assert!(elements(&[2, 0]).is_err());
        assert!(pack(&[1.; 255], Q4).is_err());
        assert!(pack(&[1.; 33], Q8).is_err());
        assert!(pack(&[f32::NAN], F16).is_err());
    }
    #[test]
    fn native_blocks() {
        // Exercise the actual cargo-built C++ bridge against tests/quantize.cpp.
        let x: Vec<_> = (0..256)
            .map(|i| (((i * 113 + 11) % 193 - 96) * (i / 32 + 1)) as f32 / 4096.)
            .collect();
        assert_eq!(crc32fast::hash(&pack(&x, Q4).unwrap()), 0xe79fd8b6);
        let mut y = [0.; 32];
        y[..6].copy_from_slice(&[127., -127., 0.5, -0.5, 2.5, -2.5]);
        let mut expected = [0; 34];
        expected[..8].copy_from_slice(&[0, 60, 127, 129, 1, 255, 3, 253]);
        assert_eq!(pack(&y, Q8).unwrap(), expected);
    }
    #[test]
    fn layout() {
        assert_eq!(bytes(Q4, 2048 * 512), 589824);
        assert_eq!(bytes(Q8, 32), 34);
        assert_eq!(bytes(Q8, 2048 * 512), 1114112);
        assert_eq!(pack(&[1., -2.], F16).unwrap(), [0, 60, 0, 192]);
    }
}
