//! Optional private trailer. CRCs detect accidental corruption, not malicious input.
use super::*;
use crc32fast::Hasher;
use std::io::{self, SeekFrom};

fn digest(file: &mut File, len: u64) -> Result<u32> {
    let mut hash = Hasher::new();
    let mut buf = vec![0; 1 << 20];
    let mut input = file.take(len);
    while input.limit() > 0 {
        let n = input.read(&mut buf)?;
        ensure!(n > 0, "incomplete checkpoint");
        hash.update(&buf[..n]);
    }
    Ok(hash.finalize())
}

pub fn identity(dir: &Path, shards: &mut [File], header: &[u8]) -> Result<Vec<u8>> {
    let mut id = b"FD3PART1".to_vec();
    id.extend(crc32fast::hash(header).to_le_bytes());
    let mut inputs = ["config.json", "model.safetensors.index.json", "codec.pth"]
        .into_iter()
        .map(|name| File::open(dir.join(name)))
        .collect::<io::Result<Vec<_>>>()?;
    for file in inputs.iter_mut().chain(shards) {
        let len = file.metadata()?.len();
        file.rewind()?;
        id.extend(len.to_le_bytes());
        id.extend(digest(file, len)?.to_le_bytes());
        file.rewind()?;
    }
    Ok(id)
}

fn private(file: &File) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        file.metadata().is_ok_and(|m| m.nlink() == 1)
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::{AsRawHandle, RawHandle};
        extern "C" {
            fn fd3_private_file(file: RawHandle) -> bool;
        }
        unsafe { fd3_private_file(file.as_raw_handle()) }
    }
}

pub struct Output {
    file: File,
    hash: Hasher,
    journal: Option<u64>,
}

impl Output {
    pub fn open(
        path: &Path,
        id: Option<&[u8]>,
        hdr: &[u8],
        offsets: &[u64],
    ) -> Result<(Self, usize)> {
        let total = hdr.len() as u64 + offsets.last().unwrap();
        let mut opts = fs::OpenOptions::new();
        opts.read(true).write(true);
        let existing = id.is_some() && path.try_exists()?;
        if existing {
            ensure!(path.symlink_metadata()?.is_file(), "invalid partial path");
        }
        let mut file = opts
            .create_new(!existing)
            .open(path)
            .context("cannot open .part file")?;
        file.try_lock().context("conversion already in progress")?;
        ensure!(private(&file), "refusing linked output");
        let mut done = 0;
        let mut journal = None;
        if !existing {
            if let Err(err) = reserve(&file, total) {
                drop(file);
                fs::remove_file(path)?;
                return Err(err).context("cannot reserve output space");
            }
            file.write_all(hdr)?;
        }
        if let Some(id) = id {
            file.seek(SeekFrom::Start(total))?;
            if existing {
                let mut saved = vec![0; id.len()];
                file.read_exact(&mut saved)?;
                ensure!(saved == id, "checkpoint source or layout changed");
                let mut records = Vec::new();
                (&mut file)
                    .take(8 * offsets.len() as u64)
                    .read_to_end(&mut records)?;
                ensure!(records.len() < offsets.len() * 8);
                file.rewind()?;
                ensure!(
                    digest(&mut file, hdr.len() as u64)? == crc32fast::hash(hdr),
                    "damaged header"
                );
                for (record, pair) in records.chunks_exact(8).zip(offsets.windows(2)) {
                    let crc = digest(&mut file, pair[1] - pair[0])?;
                    ensure!(
                        record[..4] == crc.to_le_bytes() && record[4..] == (!crc).to_le_bytes(),
                        "damaged payload at tensor {done}"
                    );
                    done += 1;
                }
                eprintln!("Resuming after {done} tensors");
            } else {
                file.write_all(id)?;
            }
            journal = Some(total + id.len() as u64 + 8 * done as u64);
        }
        file.seek(SeekFrom::Start(hdr.len() as u64 + offsets[done]))?;
        Ok((
            Self {
                file,
                hash: Hasher::new(),
                journal,
            },
            done,
        ))
    }

    pub fn mark(&mut self, end: u64) -> Result<()> {
        ensure!(self.file.stream_position()? == end);
        if let Some(pos) = &mut self.journal {
            let crc = std::mem::take(&mut self.hash).finalize();
            self.file.seek(SeekFrom::Start(*pos))?;
            self.file
                .write_all(&[crc.to_le_bytes(), (!crc).to_le_bytes()].concat())?;
            *pos += 8;
            self.file.seek(SeekFrom::Start(end))?;
        }
        Ok(())
    }

    pub fn finish(self, total: u64) -> Result<()> {
        self.file.set_len(total)?;
        self.file.sync_all()?;
        Ok(())
    }
}
impl Write for Output {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let n = self.file.write(data)?;
        if self.journal.is_some() {
            self.hash.update(&data[..n]);
        }
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}
impl Seek for Output {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.file.seek(pos)
    }
    fn stream_position(&mut self) -> io::Result<u64> {
        self.file.stream_position()
    }
}

#[test]
fn resume_only_intact_tensors() -> Result<()> {
    let path = std::env::temp_dir().join(format!("fd3-checkpoint-{}", std::process::id()));
    ensure!(!path.try_exists()?);
    let open = |key: &[u8]| Output::open(&path, Some(key), b"hdr", &[0, 3, 6]);
    let (mut out, n) = open(b"v1")?;
    assert_eq!(n, 0);
    out.write_all(b"abc")?;
    out.mark(6)?;
    out.write_all(b"X")?;
    assert!(open(b"v1").is_err());
    drop(out);
    assert!(open(b"v2").is_err());
    let (mut out, n) = open(b"v1")?;
    assert_eq!(n, 1);
    out.write_all(b"def")?;
    out.mark(9)?;
    drop(out);
    let (out, n) = open(b"v1")?;
    assert_eq!(n, 2);
    out.finish(9)?;
    assert_eq!(fs::read(&path)?, b"hdrabcdef");
    assert!(open(b"v1").is_err());
    fs::remove_file(&path)?;
    let (mut out, _) = open(b"v1")?;
    out.write_all(b"abc")?;
    out.mark(6)?;
    drop(out);
    let mut file = fs::OpenOptions::new().write(true).open(&path)?;
    file.seek(SeekFrom::Start(4))?;
    file.write_all(b"X")?;
    drop(file);
    assert!(open(b"v1").is_err());
    fs::remove_file(path)?;
    Ok(())
}
