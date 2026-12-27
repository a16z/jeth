use alloy_primitives::{keccak256, Bytes, B256};
use anyhow::{Context, Result};
use jeth_core::{
    code_library::{
        LibraryView, CODE_LEN_OFFSET, CODE_OFFSET_OFFSET, HASH_OFFSET, INDEX_HEADER_SIZE,
        INDEX_MAGIC, INDEX_RECORD_SIZE, INDEX_VERSION, JT_BIT_LEN_OFFSET, JT_LEN_OFFSET,
        JT_OFFSET_OFFSET, KIND_EIP7702, KIND_LEGACY, KIND_OFFSET, ORIGINAL_LEN_OFFSET,
    },
    container::ContainerReader,
    ExecutionWitness,
};
use revm_bytecode::{Bytecode, BytecodeKind};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const DEFAULT_MANIFEST: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../library/production/manifest.json"
);

#[derive(Clone)]
struct Candidate {
    code: Bytes,
    block_frequency: u64,
    last_seen: u64,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Coverage {
    pub codes_total: usize,
    pub codes_covered: usize,
    pub code_bytes_total: usize,
    pub code_bytes_covered: usize,
    pub keccak_perms_total: u64,
    pub keccak_perms_covered: u64,
}

impl Coverage {
    pub fn code_percent(self) -> f64 {
        percent(self.codes_covered as u64, self.codes_total as u64)
    }

    pub fn perm_percent(self) -> f64 {
        percent(self.keccak_perms_covered, self.keccak_perms_total)
    }
}

#[derive(Serialize)]
struct Manifest {
    format: u32,
    library_id: String,
    source_blocks: Vec<u64>,
    entry_count: usize,
    original_code_bytes: usize,
    analyzed_code_bytes: usize,
    jump_table_bytes: usize,
    index_bytes: usize,
    top_n: Option<usize>,
    ranking: &'static str,
}

pub struct LoadedLibrary {
    pub id: [u8; 32],
    hashes: BTreeSet<B256>,
}

impl LoadedLibrary {
    pub fn load(manifest_path: &str) -> Result<Self> {
        let manifest_path = Path::new(manifest_path);
        let dir = if manifest_path.is_dir() {
            manifest_path
        } else {
            manifest_path
                .parent()
                .context("code-library manifest has no parent")?
        };
        let manifest_path = if manifest_path.is_dir() {
            dir.join("manifest.json")
        } else {
            manifest_path.to_path_buf()
        };
        let manifest: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&manifest_path)
                .with_context(|| format!("reading {}", manifest_path.display()))?,
        )?;
        let expected_id = parse_id(
            manifest["library_id"]
                .as_str()
                .context("manifest library_id")?,
        )?;
        let index = std::fs::read(dir.join("index.bin"))?;
        let codes = std::fs::read(dir.join("codes.bin"))?;
        let jump_tables = std::fs::read(dir.join("jt.bin"))?;
        let actual_id = artifact_id(&index, &codes, &jump_tables);
        anyhow::ensure!(actual_id == expected_id, "code-library id mismatch");
        let view = LibraryView::new(&index, &codes, &jump_tables)
            .map_err(|error| anyhow::anyhow!("invalid code library: {error:?}"))?;
        view.validate()
            .map_err(|error| anyhow::anyhow!("invalid code library: {error:?}"))?;
        let hashes = (0..view.len())
            .map(|index| {
                view.entry(index)
                    .map(|entry| B256::from(*entry.hash))
                    .map_err(|error| anyhow::anyhow!("invalid code-library entry: {error:?}"))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            id: expected_id,
            hashes,
        })
    }

    pub fn filter(&self, codes: &mut Vec<Bytes>) -> Coverage {
        let mut coverage = Coverage {
            codes_total: codes.len(),
            codes_covered: 0,
            code_bytes_total: 0,
            code_bytes_covered: 0,
            keccak_perms_total: 0,
            keccak_perms_covered: 0,
        };
        codes.retain(|code| {
            let bytes = code.len();
            let perms = code_keccak_perms(bytes);
            coverage.code_bytes_total += bytes;
            coverage.keccak_perms_total += perms;
            if self.hashes.contains(&keccak256(code)) {
                coverage.codes_covered += 1;
                coverage.code_bytes_covered += bytes;
                coverage.keccak_perms_covered += perms;
                false
            } else {
                true
            }
        });
        coverage
    }
}

pub fn build(block_dirs: &[String], top_n: Option<usize>, out: &str) -> Result<()> {
    anyhow::ensure!(
        !block_dirs.is_empty(),
        "--blocks requires at least one directory"
    );
    let mut base_entries = BTreeMap::<B256, Bytes>::new();
    let mut base_library_ids = BTreeSet::<u64>::new();
    let mut required_library_ids = BTreeSet::<u64>::new();
    let mut candidates = BTreeMap::<B256, Candidate>::new();
    let mut source_blocks = Vec::with_capacity(block_dirs.len());

    for block_dir in block_dirs {
        let dir = Path::new(block_dir);
        if dir.join("manifest.json").is_file() && dir.join("index.bin").is_file() {
            load_base_library(
                dir,
                &mut base_entries,
                &mut base_library_ids,
                &mut source_blocks,
            )?;
            continue;
        }
        let (block_number, codes) = if dir.join("witness.json").is_file() {
            read_witness_dir(dir)?
        } else if dir.join("input.bin").is_file() {
            let (block_number, library_id_lo, codes) = read_container_dir(dir)?;
            if library_id_lo != 0 {
                required_library_ids.insert(library_id_lo);
            }
            (block_number, codes)
        } else {
            anyhow::bail!(
                "{} contains neither witness.json, input.bin, nor a code library",
                dir.display()
            );
        };
        source_blocks.push(block_number);
        let mut seen = BTreeSet::new();
        for code in codes {
            let hash = keccak256(&code);
            let entry = candidates.entry(hash).or_insert_with(|| Candidate {
                code: code.clone(),
                block_frequency: 0,
                last_seen: block_number,
            });
            anyhow::ensure!(entry.code == code, "code hash collision for {hash}");
            entry.last_seen = entry.last_seen.max(block_number);
            if seen.insert(hash) {
                entry.block_frequency += 1;
            }
        }
    }

    for required in &required_library_ids {
        anyhow::ensure!(
            base_library_ids.contains(required),
            "input.bin was filtered against code library 0x{required:016x}; pass that library directory in --blocks or use witness.json"
        );
    }

    source_blocks.sort_unstable();
    source_blocks.dedup();
    let oldest_block = *source_blocks.iter().min().context("no source blocks")?;

    for (hash, base_code) in &base_entries {
        if let Some(candidate) = candidates.remove(hash) {
            anyhow::ensure!(
                candidate.code == *base_code,
                "code hash collision for {hash}"
            );
        }
    }

    let score = |candidate: &Candidate| {
        candidate
            .block_frequency
            .saturating_mul(candidate.last_seen - oldest_block + 1)
    };
    let mut ranked: Vec<_> = candidates.into_iter().collect();
    ranked.sort_by(|(hash_a, a), (hash_b, b)| {
        score(b).cmp(&score(a)).then_with(|| hash_a.cmp(hash_b))
    });
    if let Some(limit) = top_n {
        anyhow::ensure!(
            limit >= base_entries.len(),
            "--top-n ({limit}) is smaller than {} retained base-library entries",
            base_entries.len()
        );
        ranked.truncate(limit - base_entries.len());
    }

    let ranking = if base_entries.is_empty() {
        "block_frequency * (last_seen_block - oldest_source_block + 1); hash ascending on ties"
    } else {
        "retained base library entries + top remaining by block_frequency * (last_seen_block - oldest_source_block + 1); hash ascending on ties"
    };
    let mut selected: Vec<(B256, Bytes)> = Vec::with_capacity(base_entries.len() + ranked.len());
    selected.extend(base_entries);
    selected.extend(
        ranked
            .into_iter()
            .map(|(hash, candidate)| (hash, candidate.code)),
    );
    selected.sort_by_key(|(hash, _)| *hash);

    let mut index = vec![0; INDEX_HEADER_SIZE];
    index[0..4].copy_from_slice(&INDEX_MAGIC.to_le_bytes());
    index[4..6].copy_from_slice(&INDEX_VERSION.to_le_bytes());
    index[6..8].copy_from_slice(&(INDEX_RECORD_SIZE as u16).to_le_bytes());
    put_u32(&mut index, 8, selected.len())?;
    let mut codes = Vec::new();
    let mut jump_tables = Vec::new();
    let mut original_code_bytes = 0usize;

    for (hash, code) in &selected {
        align(&mut codes);
        align(&mut jump_tables);
        let analyzed = Bytecode::new_raw(code.clone());
        let code_offset = codes.len();
        codes.extend_from_slice(analyzed.bytes_slice());
        let jump_table_offset = jump_tables.len();
        let (jump_table_len, jump_table_bit_len, kind) = match analyzed.kind() {
            BytecodeKind::LegacyAnalyzed => {
                let jump_table = analyzed
                    .legacy_jump_table()
                    .context("legacy bytecode missing jump table")?;
                jump_tables.extend_from_slice(jump_table.as_slice());
                (jump_table.as_slice().len(), jump_table.len(), KIND_LEGACY)
            }
            BytecodeKind::Eip7702 => (0, 0, KIND_EIP7702),
        };
        original_code_bytes += code.len();

        let mut record = vec![0; INDEX_RECORD_SIZE];
        record[HASH_OFFSET..HASH_OFFSET + 32].copy_from_slice(hash.as_slice());
        put_u32(&mut record, CODE_OFFSET_OFFSET, code_offset)?;
        put_u32(&mut record, CODE_LEN_OFFSET, analyzed.bytes_slice().len())?;
        put_u32(&mut record, ORIGINAL_LEN_OFFSET, analyzed.len())?;
        put_u32(&mut record, JT_OFFSET_OFFSET, jump_table_offset)?;
        put_u32(&mut record, JT_LEN_OFFSET, jump_table_len)?;
        put_u32(&mut record, JT_BIT_LEN_OFFSET, jump_table_bit_len)?;
        put_u32(&mut record, KIND_OFFSET, kind as usize)?;
        index.extend_from_slice(&record);
    }

    let id = artifact_id(&index, &codes, &jump_tables);
    let manifest = Manifest {
        format: 1,
        library_id: format!("0x{}", alloy_primitives::hex::encode(id)),
        source_blocks,
        entry_count: selected.len(),
        original_code_bytes,
        analyzed_code_bytes: codes.len(),
        jump_table_bytes: jump_tables.len(),
        index_bytes: index.len(),
        top_n,
        ranking,
    };
    let out = PathBuf::from(out);
    std::fs::create_dir_all(&out)?;
    std::fs::write(out.join("index.bin"), &index)?;
    std::fs::write(out.join("codes.bin"), &codes)?;
    std::fs::write(out.join("jt.bin"), &jump_tables)?;
    std::fs::write(
        out.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    println!(
        "library: {} entries, {:.1} MB code, {:.1} MB jump tables, id {}",
        selected.len(),
        codes.len() as f64 / 1e6,
        jump_tables.len() as f64 / 1e6,
        manifest.library_id
    );
    println!("wrote {}", out.display());
    Ok(())
}

fn read_witness_dir(dir: &Path) -> Result<(u64, Vec<Bytes>)> {
    let witness: ExecutionWitness = serde_json::from_slice(
        &std::fs::read(dir.join("witness.json"))
            .with_context(|| format!("reading {}/witness.json", dir.display()))?,
    )?;
    let block: reth_ethereum_primitives::Block =
        alloy_rlp::decode_exact(&std::fs::read(dir.join("block.rlp"))?)
            .map_err(|error| anyhow::anyhow!("decoding {}/block.rlp: {error}", dir.display()))?;
    Ok((block.header.number, witness.codes))
}

fn read_container_dir(dir: &Path) -> Result<(u64, u64, Vec<Bytes>)> {
    let raw = std::fs::read(dir.join("input.bin"))
        .with_context(|| format!("reading {}/input.bin", dir.display()))?;
    let pad_len = usize::from(*raw.first().context("empty input.bin")?);
    anyhow::ensure!(
        pad_len <= 7 && raw.len() > 1 + pad_len,
        "invalid JEF prefix"
    );
    let body = &raw[1 + pad_len..];
    // Re-pad to 8-byte alignment for this host buffer so ContainerReader accepts it.
    let mut aligned = vec![0u8; 8 + body.len()];
    let host_pad = (8 - (aligned.as_ptr() as usize + 1) % 8) % 8;
    aligned[0] = host_pad as u8;
    let end = 1 + host_pad + body.len();
    aligned[1 + host_pad..end].copy_from_slice(body);
    let view = ContainerReader::read(&aligned[..end])
        .map_err(|error| anyhow::anyhow!("decoding {}/input.bin: {error}", dir.display()))?;
    let block: reth_ethereum_primitives::Block =
        alloy_rlp::decode_exact(view.block_rlp).map_err(|error| {
            anyhow::anyhow!("decoding block in {}/input.bin: {error}", dir.display())
        })?;
    let codes = view.codes.into_iter().map(Bytes::copy_from_slice).collect();
    Ok((block.header.number, view.library_id_lo, codes))
}

fn load_base_library(
    dir: &Path,
    base_entries: &mut BTreeMap<B256, Bytes>,
    base_library_ids: &mut BTreeSet<u64>,
    source_blocks: &mut Vec<u64>,
) -> Result<()> {
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.join("manifest.json"))
            .with_context(|| format!("reading {}/manifest.json", dir.display()))?,
    )?;
    let expected_id = parse_id(
        manifest["library_id"]
            .as_str()
            .context("base library manifest library_id")?,
    )?;
    let index = std::fs::read(dir.join("index.bin"))?;
    let codes = std::fs::read(dir.join("codes.bin"))?;
    let jump_tables = std::fs::read(dir.join("jt.bin"))?;
    anyhow::ensure!(
        artifact_id(&index, &codes, &jump_tables) == expected_id,
        "base code-library id mismatch in {}",
        dir.display()
    );
    let view = LibraryView::new(&index, &codes, &jump_tables)
        .map_err(|error| anyhow::anyhow!("invalid base code library: {error:?}"))?;
    view.validate()
        .map_err(|error| anyhow::anyhow!("invalid base code library: {error:?}"))?;

    if let Some(blocks) = manifest["source_blocks"].as_array() {
        for block in blocks {
            if let Some(number) = block.as_u64() {
                source_blocks.push(number);
            }
        }
    }
    base_library_ids.insert(u64::from_le_bytes(expected_id.as_chunks::<8>().0[0]));

    for i in 0..view.len() {
        let entry = view
            .entry(i)
            .map_err(|error| anyhow::anyhow!("invalid base code-library entry: {error:?}"))?;
        let raw = Bytes::copy_from_slice(&entry.code[..entry.original_len]);
        let hash = B256::from(*entry.hash);
        anyhow::ensure!(
            keccak256(&raw) == hash,
            "base code-library hash mismatch for {hash}"
        );
        if let Some(existing) = base_entries.insert(hash, raw.clone()) {
            anyhow::ensure!(existing == raw, "code hash collision for {hash}");
        }
    }
    Ok(())
}

pub fn filter_witness(
    witness: &mut ExecutionWitness,
    manifest_path: &str,
) -> Result<([u8; 32], Coverage)> {
    let library = LoadedLibrary::load(manifest_path)?;
    let coverage = library.filter(&mut witness.codes);
    println!(
        "code library: {}/{} codes ({:.1}%), {}/{} keccak perms ({:.1}%), {} misses",
        coverage.codes_covered,
        coverage.codes_total,
        coverage.code_percent(),
        coverage.keccak_perms_covered,
        coverage.keccak_perms_total,
        coverage.perm_percent(),
        witness.codes.len(),
    );
    Ok((library.id, coverage))
}

fn artifact_id(index: &[u8], codes: &[u8], jump_tables: &[u8]) -> [u8; 32] {
    let mut artifact = Vec::with_capacity(index.len() + codes.len() + jump_tables.len());
    artifact.extend_from_slice(index);
    artifact.extend_from_slice(codes);
    artifact.extend_from_slice(jump_tables);
    keccak256(artifact).into()
}

fn parse_id(value: &str) -> Result<[u8; 32]> {
    let value = value.strip_prefix("0x").context("library id prefix")?;
    anyhow::ensure!(value.len() == 64, "library id length");
    let mut id = [0; 32];
    alloy_primitives::hex::decode_to_slice(value, &mut id).context("library id hex")?;
    Ok(id)
}

fn align(bytes: &mut Vec<u8>) {
    bytes.resize(bytes.len().next_multiple_of(8), 0);
}

fn put_u32(bytes: &mut [u8], offset: usize, value: usize) -> Result<()> {
    let value = u32::try_from(value).context("code-library artifact exceeds u32")?;
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn code_keccak_perms(len: usize) -> u64 {
    len as u64 / 136 + 1
}

fn percent(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 * 100.0 / denominator as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_rlp::Encodable;
    use jeth_core::container::ContainerWriter;
    use reth_ethereum_primitives::Block;

    fn write_block_witness_dir(dir: &Path, number: u64, codes: Vec<Bytes>) {
        std::fs::create_dir_all(dir).unwrap();
        let mut block = Block::default();
        block.header.number = number;
        let mut block_rlp = Vec::new();
        block.encode(&mut block_rlp);
        std::fs::write(dir.join("block.rlp"), &block_rlp).unwrap();
        let witness = ExecutionWitness {
            codes,
            ..Default::default()
        };
        std::fs::write(
            dir.join("witness.json"),
            serde_json::to_vec(&witness).unwrap(),
        )
        .unwrap();
    }

    fn write_container_dir(dir: &Path, number: u64, codes: Vec<Bytes>, library_id_lo: u64) {
        std::fs::create_dir_all(dir).unwrap();
        let mut block = Block::default();
        block.header.number = number;
        let mut block_rlp = Vec::new();
        block.encode(&mut block_rlp);
        let witness = ExecutionWitness {
            codes,
            ..Default::default()
        };
        let encoded =
            ContainerWriter::write(&block_rlp, &[], &witness, 0x1000, library_id_lo).unwrap();
        std::fs::write(dir.join("input.bin"), &encoded).unwrap();
    }

    #[test]
    fn build_merges_base_library_and_filtered_container_inputs() {
        let root = std::env::temp_dir().join(format!("jeth-lib-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let b1 = root.join("b1");
        let base_out = root.join("base");
        let b2 = root.join("b2");
        let merged_out = root.join("merged");

        let code_a = Bytes::from_static(&[0x60, 0x01, 0x00]);
        let code_b = Bytes::from_static(&[0x60, 0x02, 0x00]);
        let code_c = Bytes::from_static(&[0x60, 0x03, 0x00]);
        write_block_witness_dir(&b1, 100, vec![code_a.clone()]);
        build(
            &[b1.to_string_lossy().into_owned()],
            None,
            &base_out.to_string_lossy(),
        )
        .unwrap();

        let base_lib = LoadedLibrary::load(&base_out.to_string_lossy()).unwrap();
        let base_id_lo = u64::from_le_bytes(base_lib.id.as_chunks::<8>().0[0]);
        write_container_dir(&b2, 200, vec![code_b.clone(), code_c.clone()], base_id_lo);

        assert!(build(
            &[b2.to_string_lossy().into_owned()],
            None,
            &merged_out.to_string_lossy()
        )
        .is_err());

        build(
            &[
                base_out.to_string_lossy().into_owned(),
                b2.to_string_lossy().into_owned(),
            ],
            Some(2),
            &merged_out.to_string_lossy(),
        )
        .unwrap();

        let merged = LoadedLibrary::load(&merged_out.to_string_lossy()).unwrap();
        assert_eq!(merged.hashes.len(), 2);
        assert!(merged.hashes.contains(&keccak256(&code_a)));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn build_rejects_base_library_entry_hash_mismatch() {
        let root = std::env::temp_dir().join(format!("jeth-lib-tamper-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let b1 = root.join("b1");
        let base_out = root.join("base");
        let rebuilt_out = root.join("rebuilt");

        let code_a = Bytes::from_static(&[0x60, 0x01, 0x00]);
        write_block_witness_dir(&b1, 100, vec![code_a]);
        build(
            &[b1.to_string_lossy().into_owned()],
            None,
            &base_out.to_string_lossy(),
        )
        .unwrap();

        let index = std::fs::read(base_out.join("index.bin")).unwrap();
        let mut codes = std::fs::read(base_out.join("codes.bin")).unwrap();
        let jump_tables = std::fs::read(base_out.join("jt.bin")).unwrap();
        assert_eq!(codes[1], 0x01);
        codes[1] = 0x02;
        std::fs::write(base_out.join("codes.bin"), &codes).unwrap();

        let manifest_bytes = std::fs::read(base_out.join("manifest.json")).unwrap();
        let mut manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes).unwrap();
        let tampered_id = format!(
            "0x{}",
            alloy_primitives::hex::encode(artifact_id(&index, &codes, &jump_tables))
        );
        manifest["library_id"] = serde_json::Value::String(tampered_id);
        std::fs::write(
            base_out.join("manifest.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        LoadedLibrary::load(&base_out.to_string_lossy()).unwrap();
        assert!(build(
            &[base_out.to_string_lossy().into_owned()],
            None,
            &rebuilt_out.to_string_lossy(),
        )
        .is_err());
        let _ = std::fs::remove_dir_all(&root);
    }
}
