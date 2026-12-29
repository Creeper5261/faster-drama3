use super::*;
use serde::Deserialize;
use std::collections::BTreeSet;
use std::io::{Seek, SeekFrom};

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}
#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}
struct Slice {
    file: usize,
    offset: u64,
    shape: Vec<usize>,
    dtype: String,
}
pub struct Shards {
    files: Vec<File>,
    entries: BTreeMap<String, Slice>,
}
impl Shards {
    pub fn inputs(&mut self) -> &mut [File] {
        &mut self.files
    }
    pub fn open(dir: &Path) -> Result<Self> {
        let config: serde_json::Value =
            serde_json::from_slice(&read(dir, "config.json", 1 << 20)?)?;
        let text = &config["text_config"];
        ensure!(
            config["model_type"] == "fish_omni"
                && text["num_hidden_layers"] == 40
                && text["num_experts"] == 256
                && text["num_experts_per_tok"] == 8
                && config["quantization_config"]["weight_block_size"]
                    == serde_json::json!([128, 128]),
            "expected Drama-3 256e FP8 with 128x128 scales"
        );
        let index: Index =
            serde_json::from_slice(&read(dir, "model.safetensors.index.json", 32 << 20)?)?;
        let names = index.weight_map.values().collect::<BTreeSet<_>>();
        ensure!(names.len() <= 256);
        let mut files = vec![];
        let mut entries = BTreeMap::new();
        for name in names {
            ensure!(
                name.ends_with(".safetensors")
                    && name
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c)),
                "invalid shard name"
            );
            let mut f = File::open(dir.join(name)).with_context(|| name.clone())?;
            let mut len = [0; 8];
            f.read_exact(&mut len)?;
            let n = u64::from_le_bytes(len);
            ensure!(n <= 64 << 20);
            let mut buf = vec![0; n as usize];
            f.read_exact(&mut buf)?;
            let mut hdr: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&buf)?;
            hdr.remove("__metadata__");
            let size = f.metadata()?.len();
            let mut ranges = vec![];
            for (key, v) in hdr {
                let e: Entry = serde_json::from_value(v)?;
                ensure!(
                    index.weight_map.get(&key) == Some(name),
                    "unindexed tensor {key}"
                );
                let [a, b] = e.data_offsets;
                let w = match e.dtype.as_str() {
                    "BF16" => 2,
                    "F8_E4M3" => 1,
                    "F32" => 4,
                    _ => bail!("unexpected dtype for {key}"),
                };
                ensure!(
                    a < b && b <= size && b - a == elements(&e.shape)? as u64 * w,
                    "invalid bounds for {key}"
                );
                ranges.push((a, b));
                entries.insert(
                    key,
                    Slice {
                        file: files.len(),
                        offset: 8 + n + a,
                        shape: e.shape,
                        dtype: e.dtype,
                    },
                );
            }
            ranges.sort_unstable();
            let mut end = 0;
            for (a, b) in ranges {
                ensure!(a == end, "gap or overlap in {name}");
                end = b;
            }
            ensure!(
                8 + n + end == size,
                "truncated or trailing shard data: {name}"
            );
            files.push(f);
        }
        ensure!(
            entries.len() == index.weight_map.len() && entries.len() == 62245,
            "expected complete official FP8 index"
        );
        Ok(Self { files, entries })
    }
    fn bytes(&mut self, key: &str, start: usize, len: usize) -> Result<Vec<u8>> {
        let e = &self.entries[key];
        let f = &mut self.files[e.file];
        f.seek(SeekFrom::Start(e.offset + start as u64))?;
        let mut buf = vec![0; len];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }
    pub fn tensors(&self, expert_kind: u32) -> Result<Vec<Tensor>> {
        let mut out = vec![];
        for layer in 0..40 {
            for proj in ["down", "gate", "up"] {
                let (h, w) = if proj == "down" {
                    (2048, 512)
                } else {
                    (512, 2048)
                };
                let name =
                    format!("model.language_model.layers.{layer}.mlp.experts.{proj}_proj.weight");
                for i in 0..256 {
                    let k = expert(&name, i);
                    let a = self
                        .entries
                        .get(&k)
                        .with_context(|| format!("missing {k}"))?;
                    let b = self
                        .entries
                        .get(&format!("{k}_scale_inv"))
                        .context("missing scale")?;
                    ensure!(
                        a.dtype == "F8_E4M3"
                            && b.dtype == "F32"
                            && a.shape == [h, w]
                            && b.shape == [h / 128, w / 128],
                        "invalid expert {k}"
                    );
                }
                out.push(Tensor::model(&name, vec![256, h, w], expert_kind));
            }
        }
        for (name, shape) in dense_schema() {
            let e = self
                .entries
                .get(&name)
                .with_context(|| format!("missing {name}"))?;
            ensure!(
                e.dtype == "BF16" && e.shape == shape,
                "invalid dense tensor {name}"
            );
        }
        for (name, e) in &self.entries {
            if e.dtype != "BF16" {
                continue;
            }
            let mut shape = e.shape.clone();
            let kind = if shape.len() == 1 {
                F32
            } else if name.starts_with("audio_decoder")
                || name.ends_with(".mlp.gate.weight")
                || name.ends_with(".conv1d.weight")
            {
                F16
            } else {
                Q8
            };
            if name.ends_with(".shared_expert_gate.weight") && shape == [1, 2048] {
                shape.remove(0);
            }
            ensure!(kind != Q8 || shape.last().unwrap() % 32 == 0);
            out.push(Tensor::model(name, shape, kind));
        }
        ensure!(out.len() == 925);
        Ok(out)
    }
    pub fn write(&mut self, t: &Tensor, out: &mut impl Write) -> Result<()> {
        let key = t.name.strip_prefix("model_weights/").unwrap();
        // Dense projections and routed experts can both target Q8_0.
        if !key.contains(".mlp.experts.") {
            let n = elements(&t.shape)?;
            for start in (0..n).step_by(1 << 22) {
                let raw = self.bytes(key, 2 * start, 2 * (n - start).min(1 << 22))?;
                let v: Vec<_> = raw
                    .chunks_exact(2)
                    .map(|x| {
                        if t.kind == Q8 {
                            f16::from_f32(bf(x)).to_f32()
                        } else {
                            bf(x)
                        }
                    })
                    .collect();
                out.write_all(&pack(&v, t.kind)?)?;
            }
            return Ok(());
        }
        // Batch independent matrices in expert-ID order, regardless of shard order.
        let lut: [f32; 256] = std::array::from_fn(|i| fp8(i as u8));
        for start in (0..256).step_by(16) {
            let mut batch = Vec::new();
            for i in start..start + 16 {
                let k = expert(key, i);
                let raw = self.bytes(&k, 0, 1 << 20)?;
                let scales = self.bytes(&format!("{k}_scale_inv"), 0, 256)?;
                batch.push((raw, scales));
            }
            let packed = batch
                .into_par_iter()
                .map(|(raw, scales)| -> Result<_> {
                    let scale: Vec<_> = scales
                        .chunks_exact(4)
                        .map(|s| f32::from_le_bytes(s.try_into().unwrap()))
                        .collect();
                    let width = t.shape[2];
                    let mut v = vec![0.; raw.len()];
                    for (i, (src, dst)) in raw
                        .chunks_exact(128)
                        .zip(v.chunks_exact_mut(128))
                        .enumerate()
                    {
                        let s = scale[scale_index(i, width)];
                        for (x, y) in src.iter().zip(dst) {
                            *y = lut[*x as usize] * s;
                        }
                    }
                    pack(&v, t.kind)
                })
                .collect::<Result<Vec<_>>>()?;
            for block in packed {
                out.write_all(&block)?;
            }
        }
        Ok(())
    }
}
fn expert(name: &str, i: usize) -> String {
    name.replace(".experts.", &format!(".experts.{i}."))
}
fn scale_index(group: usize, width: usize) -> usize {
    (group / width) * (width / 128) + group % (width / 128)
}
fn fp8(x: u8) -> f32 {
    let a = x & 127;
    let e = a >> 3;
    let m = (a & 7) as f32;
    let v = if a == 127 {
        f32::NAN
    } else if e == 0 {
        m / 512.
    } else {
        (1. + m / 8.) * 2f32.powi(e as i32 - 7)
    };
    if x >= 128 {
        -v
    } else {
        v
    }
}
#[test]
fn block_layout() {
    assert_eq!(fp8(1), 1. / 512.);
    assert_eq!(fp8(126), 448.);
    assert_eq!(fp8(184), -1.);
    assert!(fp8(255).is_nan());
    for w in [512, 2048] {
        assert_eq!(scale_index(w - 1, w), w / 128 - 1);
        assert_eq!(scale_index(w, w), w / 128);
        assert_eq!(scale_index(8191, w), 63);
    }
}

// Validate by logical name so re-sharding does not change the accepted model.
fn dense_schema() -> BTreeMap<String, Vec<usize>> {
    let mut schema = BTreeMap::new();
    let mut add = |prefix: &str, names: &str, shape: &[usize]| {
        for name in names.split_whitespace() {
            schema.insert(format!("{prefix}{name}"), shape.to_vec());
        }
    };
    add(
        "",
        "lm_head.weight model.language_model.embed_tokens.weight",
        &[252288, 2048],
    );
    add("", "model.language_model.norm.weight", &[2048]);
    add(
        "",
        "audio_decoder.codebook_embeddings.weight",
        &[40960, 2048],
    );
    for i in 0..40 {
        let p = format!("model.language_model.layers.{i}.");
        add(
            &p,
            "input_layernorm.weight post_attention_layernorm.weight",
            &[2048],
        );
        add(&p, "mlp.gate.weight", &[256, 2048]);
        add(&p, "mlp.shared_expert_gate.weight", &[1, 2048]);
        add(&p, "mlp.shared_expert.down_proj.weight", &[2048, 512]);
        add(
            &p,
            "mlp.shared_expert.up_proj.weight mlp.shared_expert.gate_proj.weight",
            &[512, 2048],
        );
        if i % 4 == 3 {
            let p = format!("{p}self_attn.");
            add(&p, "k_norm.weight q_norm.weight", &[256]);
            add(&p, "k_proj.weight v_proj.weight", &[512, 2048]);
            add(&p, "o_proj.weight", &[2048, 4096]);
            add(&p, "q_proj.weight", &[8192, 2048]);
        } else {
            let p = format!("{p}linear_attn.");
            add(&p, "A_log dt_bias", &[32]);
            add(&p, "conv1d.weight", &[8192, 1, 4]);
            add(&p, "in_proj_a.weight in_proj_b.weight", &[32, 2048]);
            add(&p, "in_proj_qkv.weight", &[8192, 2048]);
            add(&p, "in_proj_z.weight", &[4096, 2048]);
            add(&p, "norm.weight", &[128]);
            add(&p, "out_proj.weight", &[2048, 4096]);
        }
    }
    for (tower, count) in [("audio_decoder_mtp", 9), ("audio_decoder_mtp_shared", 4)] {
        for i in 0..count {
            let p = format!("{tower}.layers.{i}.");
            if count == 9 {
                add(&format!("{tower}.heads.{i}."), "weight", &[4096, 2048]);
                add(&p, "codebook_embedding.weight", &[4096, 2048]);
            } else {
                add(&p, "semantic_embedding.weight", &[4096, 2048]);
            }
            add(&p, "eh_proj.weight", &[2048, 4096]);
            add(
                &p,
                "enorm.weight hnorm.weight final_layernorm.weight",
                &[2048],
            );
            let p = format!("{p}transformer_layer.");
            add(&p, "attention_norm.weight ffn_norm.weight", &[2048]);
            add(
                &p,
                "attention.k_norm.weight attention.q_norm.weight",
                &[256],
            );
            add(&p, "attention.wo.weight", &[2048, 4096]);
            add(&p, "attention.wqkv.weight", &[9216, 2048]);
            add(
                &p,
                "feed_forward.w1.weight feed_forward.w3.weight",
                &[6144, 2048],
            );
            add(&p, "feed_forward.w2.weight", &[2048, 6144]);
        }
    }
    schema
}
