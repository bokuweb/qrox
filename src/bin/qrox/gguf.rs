//! Read Q8_0 matrices, F32 routers and individual K experts from a GGUF v3 shard.
use qrox::q8::Block;
use std::io::{self, Read, Seek, SeekFrom};

fn invalid() -> io::Error {
    io::Error::from(io::ErrorKind::InvalidData)
}
fn read<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut data = [0; N];
    r.read_exact(&mut data)?;
    Ok(data)
}
fn u32le(r: &mut impl Read) -> io::Result<u32> {
    Ok(u32::from_le_bytes(read(r)?))
}
fn u64le(r: &mut impl Read) -> io::Result<u64> {
    Ok(u64::from_le_bytes(read(r)?))
}
fn name(r: &mut impl Read) -> io::Result<String> {
    let n = u64le(r)?;
    if n > 65536 {
        return Err(invalid());
    }
    let mut buf = vec![0; n as usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|_| invalid())
}
fn skip(r: &mut (impl Read + Seek), kind: u32, count: u64) -> io::Result<()> {
    let size = match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            for _ in 0..count {
                let n = u64le(r)?;
                r.seek_relative(n.try_into().map_err(|_| invalid())?)?;
            }
            return Ok(());
        }
        9 if count == 1 => {
            let item = u32le(r)?;
            if item == 9 {
                return Err(invalid());
            }
            let n = u64le(r)?;
            return skip(r, item, n);
        }
        _ => return Err(invalid()),
    };
    let n = count.checked_mul(size).ok_or_else(invalid)?;
    r.seek_relative(n.try_into().map_err(|_| invalid())?)?;
    Ok(())
}

pub enum Blocks {
    Owned(Vec<Block>),
    #[cfg(feature = "runtime")]
    Mapped(std::sync::Arc<memmap2::Mmap>, std::ops::Range<usize>),
}
impl Default for Blocks {
    fn default() -> Self {
        Self::Owned(Vec::new())
    }
}
impl FromIterator<Block> for Blocks {
    fn from_iter<T: IntoIterator<Item = Block>>(iter: T) -> Self {
        Self::Owned(iter.into_iter().collect())
    }
}
impl std::ops::Deref for Blocks {
    type Target = [Block];
    fn deref(&self) -> &[Block] {
        match self {
            Self::Owned(v) => v,
            #[cfg(feature = "runtime")]
            Self::Mapped(map, range) => {
                const _: () = assert!(std::mem::align_of::<Block>() == 1);
                let data = &map[range.clone()];
                // SAFETY: Block is a padding-free pair of byte arrays, valid
                // for all bits. The immutable mapping lives as long as self.
                unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() / 34) }
            }
        }
    }
}
impl Blocks {
    pub fn make_mut(&mut self) -> &mut Vec<Block> {
        #[cfg(feature = "runtime")]
        if matches!(self, Self::Mapped(..)) {
            *self = Self::Owned(self.to_vec());
        }
        match self {
            Self::Owned(v) => v,
            #[cfg(feature = "runtime")]
            Self::Mapped(..) => unreachable!(),
        }
    }
}

pub struct Matrix {
    pub blocks: Blocks,
    pub width: usize,
    pub rows: usize,
}
struct Tensor {
    rank: u32,
    kind: u32,
    dims: [u64; 4],
    offset: u64,
}
pub enum ExpertData {
    Owned(Vec<u8>),
    #[cfg(feature = "runtime")]
    Mapped(std::sync::Arc<memmap2::Mmap>, std::ops::Range<usize>),
}
impl std::ops::Deref for ExpertData {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(x) => x,
            #[cfg(feature = "runtime")]
            Self::Mapped(map, range) => &map[range.clone()],
        }
    }
}
pub struct Index {
    nano: bool,
    #[cfg(feature = "runtime")]
    pub expert_map: Option<std::sync::Arc<memmap2::Mmap>>,
    #[cfg(feature = "runtime")]
    pub map_q8: bool,
    base: u64,
    tensors: std::collections::HashMap<String, Tensor>,
}
impl Index {
    pub fn scan(r: &mut (impl Read + Seek)) -> io::Result<Self> {
        r.rewind()?;
        if read::<4>(r)? != *b"GGUF" || u32le(r)? != 3 {
            return Err(invalid());
        }
        let tensors = u64le(r)?;
        let mut alignment = 32u64;
        let mut nano = false;
        for _ in 0..u64le(r)? {
            let key = name(r)?;
            let kind = u32le(r)?;
            if key == "general.architecture" && kind == 8 {
                nano = name(r)? == "nemochonk";
            } else if key == "general.alignment" {
                if kind != 4 {
                    return Err(invalid());
                }
                alignment = u32le(r)? as u64;
                if !alignment.is_power_of_two() || alignment < 8 {
                    return Err(invalid());
                }
            } else {
                skip(r, kind, 1)?
            }
        }
        let mut map = std::collections::HashMap::new();
        for _ in 0..tensors {
            let key = name(r)?;
            let rank = u32le(r)?;
            if !(1..=4).contains(&rank) {
                return Err(invalid());
            }
            let mut dims = [1; 4];
            for d in &mut dims[..rank as usize] {
                *d = u64le(r)?;
            }
            let kind = u32le(r)?;
            let offset = u64le(r)?;
            if offset % alignment != 0
                || map
                    .insert(
                        key,
                        Tensor {
                            rank,
                            kind,
                            dims,
                            offset,
                        },
                    )
                    .is_some()
            {
                return Err(invalid());
            }
        }
        Ok(Self {
            nano,
            base: r
                .stream_position()?
                .checked_next_multiple_of(alignment)
                .ok_or_else(invalid)?,
            tensors: map,
            #[cfg(feature = "runtime")]
            expert_map: None,
            #[cfg(feature = "runtime")]
            map_q8: false,
        })
    }
    fn region(
        &self,
        r: &mut (impl Read + Seek),
        wanted: &str,
        expert: Option<u64>,
        kind_expected: u32,
    ) -> io::Result<(usize, usize, usize)> {
        let t = self.tensors.get(wanted).ok_or(io::ErrorKind::NotFound)?;
        if t.rank
            != if expert.is_some() {
                3
            } else if kind_expected == 0 && t.dims[1] == 1 {
                1
            } else {
                2
            }
            || t.kind != kind_expected
            || expert.unwrap_or(0) >= t.dims[2]
        {
            return Err(invalid());
        }
        let (group, size) = match t.kind {
            0 => (1, 4),
            1 => (1, 2),
            30 => (1, 2),
            8 => (32, 34),
            12 => (256, 144),
            13 => (256, 176),
            14 => (256, 210),
            23 => (256, 136),
            _ => return Err(invalid()),
        };
        let [width, rows, _, _] = t.dims;
        if width == 0 || width % group != 0 || width > 8192 || !(1..=248320).contains(&rows) {
            return Err(invalid());
        }
        let bytes = width / group * rows * size;
        let relative = expert.unwrap_or(0).checked_mul(bytes).ok_or_else(invalid)?;
        let start = self
            .base
            .checked_add(t.offset)
            .and_then(|p| p.checked_add(relative))
            .ok_or_else(invalid)?;

        if start.checked_add(bytes).ok_or_else(invalid)? > r.seek(SeekFrom::End(0))? {
            return Err(invalid());
        }
        r.seek(SeekFrom::Start(start))?;
        Ok((
            width as usize,
            rows as usize,
            bytes.try_into().map_err(|_| invalid())?,
        ))
    }

    pub fn expert_data(
        &self,
        r: &mut (impl Read + Seek),
        name: &str,
        id: u64,
        shape: [u64; 4],
    ) -> io::Result<(u32, ExpertData)> {
        #[cfg(feature = "runtime")]
        if let Some(map) = &self.expert_map {
            let t = self.tensors.get(name).ok_or(io::ErrorKind::NotFound)?;
            if t.dims != shape || !matches!(t.kind, 12..=14 | 23) {
                return Err(invalid());
            }
            let (_, _, len) = self.region(r, name, Some(id), t.kind)?;
            let start = usize::try_from(r.stream_position()?).map_err(|_| invalid())?;
            let end = start
                .checked_add(len)
                .filter(|&end| end <= map.len())
                .ok_or_else(invalid)?;
            return Ok((t.kind, ExpertData::Mapped(map.clone(), start..end)));
        }
        self.load(r, name, Some(id), shape)
            .map(|(k, w)| (k, ExpertData::Owned(w)))
    }
    pub fn bf16(
        &self,
        r: &mut (impl Read + Seek),
        name: &str,
        rows: usize,
    ) -> io::Result<Vec<f32>> {
        let (width, height, len) = self.region(r, name, None, 30)?;
        if (width, height) != (2048, rows) {
            return Err(invalid());
        }
        let mut bytes = vec![0; len];
        r.read_exact(&mut bytes)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| f32::from_bits((u16::from_le_bytes(*v) as u32) << 16))
            .collect())
    }
    pub fn load(
        &self,
        r: &mut (impl Read + Seek),
        name: &str,
        id: Option<u64>,
        shape: [u64; 4],
    ) -> io::Result<(u32, Vec<u8>)> {
        let t = self.tensors.get(name).ok_or(io::ErrorKind::NotFound)?;
        if t.dims != shape || !(matches!((id, t.kind), (None, 0) | (Some(_), 12..=14 | 23))) {
            return Err(invalid());
        }
        let (_, _, len) = self.region(r, name, id, t.kind)?;
        let mut bytes = vec![0; len];
        r.read_exact(&mut bytes)?;
        Ok((t.kind, bytes))
    }
}
pub fn expert(
    r: &mut (impl Read + Seek),
    wanted: &str,
    index: u64,
) -> io::Result<(usize, usize, Vec<u8>)> {
    let (width, rows, bytes) = Index::scan(r)?.region(r, wanted, Some(index), 14)?;
    let mut w = vec![0; bytes];
    r.read_exact(&mut w)?;
    Ok((width, rows, w))
}

pub fn matrix(r: &mut (impl Read + Seek), wanted: &str) -> io::Result<Matrix> {
    Index::scan(r)?.q8(r, wanted)
}
impl Index {
    pub fn q8(&self, r: &mut (impl Read + Seek), wanted: &str) -> io::Result<Matrix> {
        self.q8_part(r, wanted, None)
    }
    /// One matrix of a rank-3 expert tensor, or a whole rank-2 tensor.
    pub fn q8_part(
        &self,
        r: &mut (impl Read + Seek),
        wanted: &str,
        expert: Option<u64>,
    ) -> io::Result<Matrix> {
        let (width, rows, bytes) = self.region(r, wanted, expert, 8)?;
        #[cfg(feature = "runtime")]
        if self.map_q8 {
            let map = self.expert_map.as_ref().ok_or_else(invalid)?;
            let start = usize::try_from(r.stream_position()?).map_err(|_| invalid())?;
            let end = start
                .checked_add(bytes)
                .filter(|&n| n <= map.len())
                .ok_or_else(invalid)?;
            r.seek(SeekFrom::Start(end as u64))?;
            return Ok(Matrix {
                blocks: Blocks::Mapped(map.clone(), start..end),
                width,
                rows,
            });
        }
        let count = bytes / 34;
        let mut blocks = vec![
            Block {
                scale: [0; 2],
                values: [0; 32]
            };
            count
        ];
        // Block has alignment one, no padding, and all bit patterns are valid.
        let dst =
            unsafe { std::slice::from_raw_parts_mut(blocks.as_mut_ptr().cast::<u8>(), bytes) };
        r.read_exact(dst)?;
        Ok(Matrix {
            blocks: Blocks::Owned(blocks),
            width,
            rows,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    #[cfg(feature = "runtime")]
    #[test]
    fn mapped_vocabulary_checks_sizes_and_encoding() {
        let mut data = vec![0; 16];
        data.extend(1u64.to_le_bytes());
        let key = b"tokenizer.ggml.tokens";
        data.extend((key.len() as u64).to_le_bytes());
        data.extend(key);
        data.extend(9u32.to_le_bytes());
        data.extend(8u32.to_le_bytes());
        data.extend(248320u64.to_le_bytes());
        let start = data.len();
        data.extend(1u64.to_le_bytes());
        data.push(b'a');
        data.resize(data.len() + 8 * 248319, 0);
        fn read(slice: &[u8]) -> io::Result<Vec<&str>> {
            vocabulary(&mut Cursor::new(slice), slice)
        }
        assert_eq!(read(&data).unwrap()[0], "a");
        for end in [start - 1, start, start + 8, data.len() - 1] {
            assert!(read(&data[..end]).is_err());
        }
        data[start + 8] = 0xff;
        assert!(read(&data).is_err());
        data[start..start + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(read(&data).is_err());
    }

    #[test]
    fn reads_aligned_q8_and_rejects_truncated_data() {
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes());
        for n in [1u64, 1, 1] {
            data.extend(n.to_le_bytes());
        }
        data.push(b'k');
        data.extend(9u32.to_le_bytes());
        data.extend(8u32.to_le_bytes());
        for n in [1u64, 0, 1] {
            data.extend(n.to_le_bytes());
        }
        data.push(b'w');
        data.extend(2u32.to_le_bytes());
        for n in [32u64, 1] {
            data.extend(n.to_le_bytes());
        }
        data.extend(8u32.to_le_bytes());
        data.extend(0u64.to_le_bytes());
        data.resize(data.len().next_multiple_of(32), 0);
        data.extend([1u8; 34]);
        let m = matrix(&mut Cursor::new(&data), "w").unwrap();
        assert_eq!((m.width, m.rows, m.blocks[0].values[31]), (32, 1, 1));
        assert!(matrix(&mut Cursor::new(&data), "missing").is_err());
        #[cfg(feature = "runtime")]
        {
            let mut r = Cursor::new(&data);
            let mut idx = Index::scan(&mut r).unwrap();
            idx.map_q8 = true;
            let mapped = |bytes: &[u8]| {
                let mut buf = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
                buf.copy_from_slice(bytes);
                std::sync::Arc::new(buf.make_read_only().unwrap())
            };
            idx.expert_map = Some(mapped(&data));
            let mut direct = idx.q8(&mut r, "w").unwrap();
            assert_eq!(r.position(), data.len() as u64);
            assert!(matches!(direct.blocks, Blocks::Mapped(..)));
            assert_eq!(direct.blocks[0].values, m.blocks[0].values);
            direct.blocks.make_mut()[0].values[0] = 7;
            assert_eq!(idx.q8(&mut r, "w").unwrap().blocks[0].values[0], 1);
            idx.expert_map = Some(mapped(&data[..data.len() - 1]));
            assert!(idx.q8(&mut r, "w").is_err());
        }
        data.pop();
        assert!(matrix(&mut Cursor::new(data), "w").is_err());
    }

    #[test]
    fn selects_q6_expert_within_tensor_only() {
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes());
        for n in [1u64, 0, 1] {
            data.extend(n.to_le_bytes())
        }
        data.push(b'w');
        data.extend(3u32.to_le_bytes());
        for n in [256u64, 1, 2] {
            data.extend(n.to_le_bytes())
        }
        data.extend(14u32.to_le_bytes());
        data.extend(0u64.to_le_bytes());
        data.resize(data.len().next_multiple_of(32), 0);
        data.extend([1u8; 210]);
        data.extend([2u8; 210]);
        data.extend([3u8; 210]);
        let mut r = Cursor::new(data);
        let idx = Index::scan(&mut r).unwrap();
        let shape = [256, 1, 2, 1];
        assert_eq!(
            idx.load(&mut r, "w", Some(1), shape).unwrap(),
            (14, vec![2; 210])
        );
        assert_eq!(
            idx.load(&mut r, "w", Some(0), shape).unwrap(),
            (14, vec![1; 210])
        );
        assert!(idx.load(&mut r, "w", Some(2), shape).is_err());
        assert!(idx.load(&mut r, "w", Some(1), [256, 2, 1, 1]).is_err());
        assert_eq!(expert(&mut r, "w", 1).unwrap(), (256, 1, vec![2; 210]));
        assert!(expert(&mut r, "w", 2).is_err());
        assert!(matrix(&mut r, "w").is_err());
    }
}

impl Index {
    fn row<const N: usize>(
        &self,
        r: &mut (impl Read + Seek),
        key: &str,
        kind: u32,
        dims: [u64; 2],
        id: u64,
    ) -> io::Result<[u8; N]> {
        let t = self.tensors.get(key).ok_or(io::ErrorKind::NotFound)?;
        if t.kind != kind || t.rank != 2 || t.dims[..2] != dims || id >= dims[1] {
            return Err(invalid());
        }
        let start = self
            .base
            .checked_add(t.offset)
            .and_then(|x| x.checked_add(id * N as u64))
            .ok_or_else(invalid)?;
        r.seek(SeekFrom::Start(start))?;
        read(r)
    }
    fn kind(&self, key: &str) -> io::Result<u32> {
        Ok(self.tensors.get(key).ok_or(io::ErrorKind::NotFound)?.kind)
    }
    pub(super) fn q6_embedding(&self) -> bool {
        matches!(self.kind("token_embd.weight"), Ok(14))
    }
    /// UD-Q4_K_M stores the embedding in Q5_K, UD-Q6_K in Q6_K.
    pub fn token(&self, r: &mut (impl Read + Seek), id: u64) -> io::Result<[f32; 2048]> {
        const KEY: &str = "token_embd.weight";
        const DIMS: [u64; 2] = [2048, 248320];
        let blocks: [[f32; 256]; 8] = if self.kind(KEY)? == 14 {
            let w = self.row::<1680>(r, KEY, 14, DIMS, id)?;
            std::array::from_fn(|i| qrox::q6::decode(&w.as_chunks().0[i]))
        } else {
            let w = self.row::<1408>(r, KEY, 13, DIMS, id)?;
            std::array::from_fn(|i| qrox::q45::decode_q5(&w.as_chunks().0[i]))
        };
        Ok(blocks.as_flattened().try_into().unwrap())
    }
    /// UD-Q4_K_M stores the table in IQ4_NL, UD-Q6_K in Q8_0.
    pub fn ple(&self, r: &mut (impl Read + Seek), id: u64) -> io::Result<[f32; 128]> {
        const KEY: &str = "per_layer_token_embd.weight";
        const DIMS: [u64; 2] = [128, 160003584];
        let blocks: [[f32; 32]; 4] = if self.kind(KEY)? == 8 {
            let w = self.row::<136>(r, KEY, 8, DIMS, id)?;
            std::array::from_fn(|i| qrox::q8::decode(&w.as_chunks().0[i]))
        } else {
            let w = self.row::<72>(r, KEY, 20, DIMS, id)?;
            std::array::from_fn(|i| qrox::iq4::decode_nl(&w.as_chunks().0[i]))
        };
        Ok(blocks.as_flattened().try_into().unwrap())
    }
    pub fn conv(&self, r: &mut (impl Read + Seek)) -> io::Result<Vec<f32>> {
        let (w, h, n) = self.region(r, "blk.1.ple_conv1d.weight", None, 1)?;
        if (w, h) != (4, 8192) {
            return Err(invalid());
        }
        let mut buf = vec![0; n];
        r.read_exact(&mut buf)?;
        Ok(buf
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(qrox::q8::half)
            .collect())
    }
}

pub struct Ngrams {
    pub mult: [u64; 3],
    pub size: [u64; 16],
    pub offset: [u64; 16],
    pub eos: u64,
}
impl Ngrams {
    pub fn load(r: &mut (impl Read + Seek)) -> io::Result<Self> {
        fn array<const N: usize>(r: &mut impl Read, k: u32) -> io::Result<[u64; N]> {
            if k != 9 || u32le(r)? != 10 || u64le(r)? != N as u64 {
                return Err(invalid());
            }
            let mut a = [0; N];
            for x in &mut a {
                *x = u64le(r)?
            }
            Ok(a)
        }
        // Index::scan already validated the GGUF header.
        r.seek(SeekFrom::Start(16))?;
        let (mut m, mut s, mut o, mut e) = (None, None, None, None);
        for _ in 0..u64le(r)? {
            let key = name(r)?;
            let k = u32le(r)?;
            match key.as_str() {
                "qwen4exp.ple.layer_multipliers" => m = Some(array(r, k)?),
                "qwen4exp.ple.head_vocab_sizes" => s = Some(array(r, k)?),
                "qwen4exp.ple.head_offsets" => o = Some(array(r, k)?),
                "qwen4exp.ple.eos_token_id" if k == 4 => e = Some(u32le(r)? as u64),
                _ => skip(r, k, 1)?,
            }
            if let (Some(mult), Some(size), Some(offset), Some(eos)) = (m, s, o, e) {
                let cfg = Self {
                    mult,
                    size,
                    offset,
                    eos,
                };
                for i in 0..16 {
                    if size[i] == 0 || offset[i].saturating_add(size[i]) > 160003584 {
                        return Err(invalid());
                    }
                }
                return Ok(cfg);
            }
        }
        Err(invalid())
    }
}

#[cfg(feature = "runtime")]
fn vocabulary_start(r: &mut (impl Read + Seek)) -> io::Result<u64> {
    // As with Ngrams, Index::scan validates the shard before this call.
    r.seek(SeekFrom::Start(16))?;
    for _ in 0..u64le(r)? {
        let key = name(r)?;
        let k = u32le(r)?;
        if key == "tokenizer.ggml.tokens" {
            if k != 9 || u32le(r)? != 8 || u64le(r)? != 248320 {
                return Err(invalid());
            }
            return r.stream_position();
        }
        skip(r, k, 1)?;
    }
    Err(invalid())
}

#[cfg(all(test, feature = "runtime"))]
pub fn owned_vocabulary(r: &mut (impl Read + Seek)) -> io::Result<Vec<String>> {
    vocabulary_start(r)?;
    (0..248320).map(|_| name(r)).collect()
}

#[cfg(feature = "runtime")]
pub fn vocabulary<'a>(r: &mut (impl Read + Seek), mapped: &'a [u8]) -> io::Result<Vec<&'a str>> {
    let offset = usize::try_from(vocabulary_start(r)?).map_err(|_| invalid())?;
    let mut data = mapped.get(offset..).ok_or_else(invalid)?;
    (0..248320)
        .map(|_| {
            let size = u64le(&mut data)?;
            if size > 65536 {
                return Err(invalid());
            }
            let (word, rest) = data.split_at_checked(size as usize).ok_or_else(invalid)?;
            data = rest;
            std::str::from_utf8(word).map_err(|_| invalid())
        })
        .collect()
}

#[cfg(unix)]
impl Index {
    pub fn nano_mtp(&self, size: u64) -> io::Result<()> {
        if self.nano_layers(size)? != 1 {
            return Err(invalid());
        }
        for (key, dims, kind) in [
            ("blk.40.ffn_up_exps.weight", [768, 4096, 512, 1], 39),
            ("blk.40.nextn.eh_proj.weight", [6144, 3072, 1, 1], 8),
            ("blk.40.nextn.enorm.weight", [3072, 1, 1, 1], 0),
            ("blk.40.nextn.hnorm.weight", [3072, 1, 1, 1], 0),
            ("blk.40.nextn.shared_head_norm.weight", [3072, 1, 1, 1], 0),
            ("output.weight", [3072, 262144, 1, 1], 8),
            ("token_embd.weight", [3072, 262144, 1, 1], 8),
        ] {
            let t = self.tensors.get(key).ok_or_else(invalid)?;
            if t.kind != kind || t.dims != dims {
                return Err(invalid());
            }
            let n = dims.iter().product::<u64>();
            let bytes = match kind {
                0 => n * 4,
                8 => n / 32 * 34,
                _ => n / 32 * 17,
            };
            if self
                .base
                .checked_add(t.offset)
                .and_then(|v| v.checked_add(bytes))
                .is_none_or(|end| end > size)
            {
                return Err(invalid());
            }
        }
        Ok(())
    }

    pub fn nano_layers(&self, size: u64) -> io::Result<usize> {
        let fail = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "expected a NemoChonk Nano GGUF with complete MXFP4 up/down expert pairs",
            )
        };
        if !self.nano {
            return Err(fail());
        }
        let mut layers = 0;
        for (key, up) in &self.tensors {
            let Some(prefix) = key.strip_suffix(".ffn_up_exps.weight") else {
                continue;
            };
            let down = self
                .tensors
                .get(&format!("{prefix}.ffn_down_exps.weight"))
                .ok_or_else(fail)?;
            let experts = up.dims[2];
            if !(10..=512).contains(&experts)
                || up.dims != [768, 4096, experts, 1]
                || down.dims != [4096, 768, experts, 1]
            {
                return Err(fail());
            }
            for t in [up, down] {
                let bytes = 768 * 4096 / 32 * 17 * experts;
                if t.kind != 39
                    || self
                        .base
                        .checked_add(t.offset)
                        .and_then(|v| v.checked_add(bytes))
                        .is_none_or(|end| end > size)
                {
                    return Err(fail());
                }
            }
            layers += 1;
        }
        if layers == 0
            || layers
                != self
                    .tensors
                    .keys()
                    .filter(|k| k.ends_with(".ffn_down_exps.weight"))
                    .count()
        {
            return Err(fail());
        }
        Ok(layers)
    }
}

#[cfg(all(test, unix))]
#[test]
fn nano_preflight_checks_arch_shapes_types_and_size() {
    use std::io::Cursor;
    fn string(v: &mut Vec<u8>, s: &str) {
        v.extend((s.len() as u64).to_le_bytes());
        v.extend(s.as_bytes());
    }
    let bytes = 768u64 * 4096 / 32 * 17 * 512;
    let mut buf = b"GGUF".to_vec();
    buf.extend(3u32.to_le_bytes());
    buf.extend(2u64.to_le_bytes());
    buf.extend(1u64.to_le_bytes());
    string(&mut buf, "general.architecture");
    buf.extend(8u32.to_le_bytes());
    string(&mut buf, "nemochonk");
    for (k, w, h, offset) in [("up", 768u64, 4096u64, 0), ("down", 4096, 768, bytes)] {
        string(&mut buf, &format!("blk.3.ffn_{k}_exps.weight"));
        buf.extend(4u32.to_le_bytes());
        for dim in [w, h, 512, 1] {
            buf.extend(dim.to_le_bytes());
        }
        buf.extend(39u32.to_le_bytes());
        buf.extend(offset.to_le_bytes());
    }
    let mut idx = Index::scan(&mut Cursor::new(buf)).unwrap();
    let size = idx.base + 2 * bytes;
    assert_eq!(idx.nano_layers(size).unwrap(), 1);
    assert!(idx.nano_mtp(size).is_err());
    assert!(idx.nano_layers(size - 1).is_err());
    idx.nano = false;
    assert!(idx.nano_layers(size).is_err());
    idx.nano = true;
    let down = "blk.3.ffn_down_exps.weight";
    idx.tensors.get_mut(down).unwrap().kind = 8;
    assert!(idx.nano_layers(size).is_err());
    idx.tensors.get_mut(down).unwrap().kind = 39;
    idx.tensors.get_mut(down).unwrap().dims.swap(0, 1);
    assert!(idx.nano_layers(size).is_err());
    idx.tensors.remove(down);
    assert!(idx.nano_layers(size).is_err());
}

#[cfg(all(test, unix))]
mod nano_fixture;

#[test]
#[ignore = "requires the pinned Nano MTP GGUF"]
fn nano_mtp_file() {
    let file = std::fs::File::open(std::env::var_os("QROX_NANO_MTP").unwrap()).unwrap();
    let len = file.metadata().unwrap().len();
    let mut idx = Index::scan(&mut std::io::BufReader::new(file)).unwrap();
    idx.nano_mtp(len).unwrap();
    assert!(idx.nano_mtp(len - 1).is_err());
    idx.tensors.remove("blk.40.nextn.hnorm.weight");
    assert!(idx.nano_mtp(len).is_err());
}

impl Index {
    /// Stream the stored codes. Counts describe file contents, not DRAM reads.
    pub fn profile_nano_weights(
        &self,
        r: &mut (impl Read + Seek),
        mut out: impl io::Write,
    ) -> io::Result<()> {
        if !self.nano {
            return Err(invalid());
        }
        let mut tensors: Vec<_> = self
            .tensors
            .iter()
            .filter(|(name, t)| matches!(t.kind, 8 | 39) && name.as_str() != "token_embd.weight")
            .collect();
        tensors.sort_by_key(|(_, t)| t.offset);
        let mut hist = [[0u64; 256]; 3];
        let mut buf = vec![0; 34 * 4096];
        for (name, t) in tensors {
            let (bucket, bytes) = match t.kind {
                8 => (0, 34),
                39 if name.ends_with(".ffn_up_exps.weight") => (1, 17),
                39 if name.ends_with(".ffn_down_exps.weight") => (2, 17),
                _ => return Err(invalid()),
            };
            if t.dims[0] % 32 != 0 {
                return Err(invalid());
            }
            let mut left = t
                .dims
                .iter()
                .try_fold(1u64, |a, &b| a.checked_mul(b))
                .ok_or_else(invalid)?
                / 32;
            r.seek(SeekFrom::Start(
                self.base.checked_add(t.offset).ok_or_else(invalid)?,
            ))?;
            while left > 0 {
                let count = left.min(4096);
                let chunk = &mut buf[..count as usize * bytes];
                r.read_exact(chunk)?;
                for block in chunk.chunks_exact(bytes) {
                    if bucket == 0 {
                        for &code in &block[2..] {
                            hist[0][code as usize] += 1;
                        }
                    } else {
                        hist[bucket][block[0] as usize] += 1;
                    }
                }
                left -= count;
            }
        }
        for (label, h) in ["q8_without_embedding", "mxfp4_up", "mxfp4_down"]
            .into_iter()
            .zip(hist)
        {
            let n = h.iter().sum::<u64>();
            let first = h.iter().position(|&v| v != 0).ok_or_else(invalid)?;
            let last = h.iter().rposition(|&v| v != 0).ok_or_else(invalid)?;
            let entropy: f64 = h
                .iter()
                .filter(|&&v| v != 0)
                .map(|&v| {
                    let p = v as f64 / n as f64;
                    -p * p.log2()
                })
                .sum();
            if label.starts_with("q8") {
                writeln!(
                    out,
                    "{label} blocks={} code_entropy_bits={entropy:.5}",
                    n / 32
                )?;
            } else {
                writeln!(out,"{label} blocks={n} exponent={first}..{last} exponent_entropy_bits={entropy:.5}")?;
            }
        }
        Ok(())
    }
}

#[test]
fn nano_weight_histograms() {
    use std::io::Cursor;
    let mut idx = Index {
        nano: true,
        base: 0,
        tensors: Default::default(),
        #[cfg(feature = "runtime")]
        expert_map: None,
        #[cfg(feature = "runtime")]
        map_q8: false,
    };
    for (name, kind, offset) in [
        ("output.weight", 8, 0),
        ("blk.3.ffn_up_exps.weight", 39, 34),
        ("blk.3.ffn_down_exps.weight", 39, 51),
        ("token_embd.weight", 8, 68),
    ] {
        idx.tensors.insert(
            name.into(),
            Tensor {
                rank: 2,
                kind,
                offset,
                dims: [32, 1, 1, 1],
            },
        );
    }
    let mut data = [0u8; 68];
    data[2..18].fill(255);
    data[34] = 61;
    data[51] = 125;
    let mut out = vec![];
    idx.profile_nano_weights(&mut Cursor::new(data), &mut out)
        .unwrap();
    let s = String::from_utf8(out).unwrap();
    assert!(s.contains("q8_without_embedding blocks=1 code_entropy_bits=1.00000"));
    assert!(s.contains("mxfp4_up blocks=1 exponent=61..61"));
    assert!(s.contains("mxfp4_down blocks=1 exponent=125..125"));
    assert!(idx
        .profile_nano_weights(&mut Cursor::new(&data[..67]), io::sink())
        .is_err());
}

#[cfg(test)]
impl Index {
    // Logical matrix traffic for a full-vocabulary Qwen4 target pass.
    // Exclude the one-row lookup, MTP block, norms and recurrent state.
    pub(super) fn target_matrices(&self) -> [u64; 6] {
        let mut groups = [0; 6];
        for (name, t) in &self.tensors {
            if t.rank < 2 || name.ends_with("token_embd.weight") || name.starts_with("blk.40.") {
                continue;
            }
            let group = if name == "output.weight" {
                0
            } else if name.starts_with("output_hc_") {
                4
            } else {
                let (_, tail) = name.strip_prefix("blk.").unwrap().split_once('.').unwrap();
                match tail {
                    s if s.ends_with("_exps.weight") => 5,
                    s if s.starts_with("hc_") || s.starts_with("ple_") => 4,
                    s if s.starts_with("indexer.") => 2,
                    s if s.starts_with("ffn_") => 1,
                    s if s.starts_with("attn_") => 2,
                    s if s.starts_with("ssm_") => 3,
                    _ => panic!("unknown matrix {name}"),
                }
            };
            let (block, bytes) = match t.kind {
                0 => (1, 4),
                1 | 30 => (1, 2),
                8 => (32, 34),
                13 => (256, 176),
                14 => (256, 210),
                k => panic!("unknown type {k} for {name}"),
            };
            assert_eq!(t.dims[0] % block, 0);
            groups[group] += t.dims[..t.rank as usize].iter().product::<u64>() / block * bytes;
        }
        groups
    }
}
