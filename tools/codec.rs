//! Read only the tensor records of the official protocol-2 OrderedDict.
//! No pickle VM, module imports, object construction or Python execution.
use super::*;
use std::io::Cursor;
use zip::ZipArchive;

struct Records {
    input: Cursor<Vec<u8>>,
    memo: BTreeMap<u32, String>,
}
impl Records {
    fn byte(&mut self) -> Result<u8> {
        let mut b = [0];
        self.input.read_exact(&mut b)?;
        Ok(b[0])
    }
    fn word(&mut self) -> Result<u32> {
        let mut b = [0; 4];
        self.input.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn expect(&mut self, seq: &[u8]) -> Result<()> {
        for &b in seq {
            ensure!(
                self.byte()? == b,
                "unexpected codec record at {}",
                self.input.position()
            );
        }
        Ok(())
    }
    fn put(&mut self) -> Result<u32> {
        match self.byte()? {
            b'q' => Ok(self.byte()? as u32),
            b'r' => self.word(),
            _ => bail!("expected memo index"),
        }
    }
    fn sym(&mut self) -> Result<String> {
        let s = match self.byte()? {
            b'h' | b'j' => {
                let at = self.input.position() as usize;
                let i = if self.input.get_ref()[at - 1] == b'h' {
                    self.byte()? as u32
                } else {
                    self.word()?
                };
                return self.memo.get(&i).cloned().context("unknown codec symbol");
            }
            b'X' => {
                let n = self.word()? as usize;
                ensure!(n <= 512);
                let mut s = vec![0; n];
                self.input.read_exact(&mut s)?;
                String::from_utf8(s)?
            }
            b'c' => {
                let mut s = Vec::new();
                for i in 0..2 {
                    if i == 1 {
                        s.push(b' ')
                    }
                    loop {
                        let c = self.byte()?;
                        if c == 10 {
                            break;
                        }
                        ensure!(s.len() < 96);
                        s.push(c)
                    }
                }
                String::from_utf8(s)?
            }
            _ => bail!("expected codec symbol"),
        };
        let i = self.put()?;
        ensure!(self.memo.insert(i, s.clone()).is_none());
        Ok(s)
    }
    fn number(&mut self, tag: u8) -> Result<usize> {
        Ok(match tag {
            b'K' => self.byte()? as usize,
            b'M' => self.byte()? as usize + 256 * self.byte()? as usize,
            b'J' => self.word()? as usize,
            _ => bail!("invalid integer"),
        })
    }
    fn dims(&mut self) -> Result<Vec<usize>> {
        let mut v = vec![];
        loop {
            let b = self.byte()?;
            if (0x85..=0x87).contains(&b) {
                ensure!(v.len() + 0x84 == b as usize);
                break;
            }
            ensure!(v.len() < 3);
            v.push(self.number(b)?);
        }
        self.put()?;
        Ok(v)
    }
    fn parse(mut self) -> Result<BTreeMap<String, Storage>> {
        self.expect(b"\x80\x02")?;
        ensure!(self.sym()? == "collections OrderedDict");
        self.expect(b")R")?;
        self.put()?;
        self.expect(b"(")?;
        let mut out = BTreeMap::new();
        while self.input.get_ref().get(self.input.position() as usize) != Some(&b'u') {
            ensure!(out.len() < 1024);
            let name = self.sym()?;
            ensure!(self.sym()? == "torch._utils _rebuild_tensor_v2");
            self.expect(b"((")?;
            ensure!(self.sym()? == "storage");
            let dtype = self.sym()?;
            let id = self.sym()?.parse::<usize>()?;
            ensure!(self.sym()? == "cpu");
            let b = self.byte()?;
            let count = self.number(b)?;
            self.expect(b"t")?;
            self.put()?;
            self.expect(b"QK\0")?;
            let shape = self.dims()?;
            let strides = self.dims()?;
            ensure!(
                elements(&shape)? == count
                    && count <= 256 * 1024 * 1024
                    && shape.len() == strides.len(),
                "{name} {count} {shape:?} {strides:?}"
            );
            let mut stride = 1;
            for (&n, &s) in shape.iter().zip(&strides).rev() {
                ensure!(s == stride || n == 1, "noncontiguous codec {name}");
                stride *= n;
            }
            self.expect(b"\x89")?;
            ensure!(self.sym()? == "collections OrderedDict");
            for seq in [b")R".as_slice(), b"t", b"R"] {
                self.expect(seq)?;
                self.put()?;
            }
            ensure!(out.insert(name, Storage { dtype, id, shape }).is_none());
        }
        ensure!(out.len() == 541, "unexpected codec inventory");
        Ok(out)
    }
}
struct Storage {
    dtype: String,
    id: usize,
    shape: Vec<usize>,
}
impl Storage {
    fn width(&self) -> Result<usize> {
        Ok(match self.dtype.as_str() {
            "torch FloatStorage" => 4,
            "torch BFloat16Storage" => 2,
            "torch BoolStorage" => 1,
            _ => bail!("unsupported codec type"),
        })
    }
}
pub struct Codec {
    zip: ZipArchive<File>,
    prefix: String,
    rows: BTreeMap<String, Storage>,
    norm: BTreeMap<String, (String, String)>,
}
impl Codec {
    pub fn open(path: &Path) -> Result<Self> {
        let mut zip = ZipArchive::new(File::open(path)?)?;
        let prefix = zip
            .file_names()
            .find_map(|s| s.strip_suffix("/data.pkl"))
            .context("missing codec metadata")?
            .to_owned();
        let mut buf = Vec::new();
        zip.by_name(&format!("{prefix}/byteorder"))?
            .take(10)
            .read_to_end(&mut buf)?;
        ensure!(buf == b"little");
        buf.clear();
        let mut p = zip.by_name(&format!("{prefix}/data.pkl"))?;
        ensure!(p.size() <= 4 << 20);
        p.read_to_end(&mut buf)?;
        drop(p);
        let rows = Records {
            input: Cursor::new(buf),
            memo: BTreeMap::new(),
        }
        .parse()?;
        for row in rows.values() {
            let file = zip.by_name(&format!("{prefix}/data/{}", row.id))?;
            ensure!(
                file.size() == (elements(&row.shape)? * row.width()?) as u64,
                "invalid codec storage length"
            );
        }
        let mut norm = BTreeMap::new();
        for name in rows.keys() {
            for (a, b) in [
                (
                    ".parametrizations.weight.original1",
                    ".parametrizations.weight.original0",
                ),
                (".weight_v", ".weight_g"),
            ] {
                if let Some(base) = name.strip_suffix(a) {
                    let g = format!("{base}{b}");
                    ensure!(
                        rows.contains_key(&g) && elements(&rows[&g].shape)? == rows[name].shape[0]
                    );
                    ensure!(norm
                        .insert(format!("{base}.weight"), (name.clone(), g))
                        .is_none());
                }
            }
        }
        ensure!(norm.len() == 80);
        Ok(Self {
            zip,
            prefix,
            rows,
            norm,
        })
    }
    pub fn tensors(&self) -> Vec<Tensor> {
        let mut ts = vec![];
        for (name, r) in &self.rows {
            if !name.contains(".parametrizations.")
                && !name.ends_with(".weight_g")
                && !name.ends_with(".weight_v")
            {
                ts.push(Tensor::codec(name, r.shape.clone()));
            }
        }
        for (name, (v, _)) in &self.norm {
            ts.push(Tensor::codec(name, self.rows[v].shape.clone()));
        }
        ts
    }
    fn values(&mut self, name: &str) -> Result<Vec<f32>> {
        let row = &self.rows[name];
        let width = row.width()?;
        let mut file = self
            .zip
            .by_name(&format!("{}/data/{}", self.prefix, row.id))?;
        let n = elements(&row.shape)?;
        ensure!(file.size() == (n * width) as u64);
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        ensure!(bytes.len() == n * width);
        Ok(bytes
            .chunks_exact(width)
            .map(|b| match width {
                1 => b[0] as f32,
                2 => bf(b),
                _ => f32::from_le_bytes(b.try_into().unwrap()),
            })
            .collect())
    }
    pub fn write(&mut self, name: &str, out: &mut impl Write) -> Result<()> {
        if let Some(r) = self
            .rows
            .get(name)
            .filter(|r| r.dtype == "torch BoolStorage")
        {
            let mut file = self
                .zip
                .by_name(&format!("{}/data/{}", self.prefix, r.id))?;
            ensure!(file.size() == elements(&r.shape)? as u64);
            let mut input = vec![0u8; 1 << 20];
            let mut output = vec![0u8; 2 << 20];
            loop {
                let n = file.read(&mut input)?;
                if n == 0 {
                    break;
                }
                for (b, d) in input[..n].iter().zip(output.chunks_exact_mut(2)) {
                    ensure!(*b <= 1);
                    d[1] = *b * 0x3c;
                }
                out.write_all(&output[..2 * n])?;
            }
            return Ok(());
        }
        let values = if let Some((v, g)) = self.norm.get(name).cloned() {
            let mut values = self.values(&v)?;
            let scales = self.values(&g)?;
            ensure!(scales.len() == self.rows[&v].shape[0]);
            let width = values.len() / scales.len();
            values
                .par_chunks_mut(width)
                .zip(scales)
                .for_each(|(row, g)| {
                    let norm = row.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt() as f32;
                    let mul = g / norm;
                    for x in row {
                        *x *= mul;
                    }
                });
            values
        } else {
            self.values(name)?
        };
        for chunk in values.chunks(1 << 20) {
            out.write_all(&pack(chunk, F16)?)?;
        }
        Ok(())
    }
}
