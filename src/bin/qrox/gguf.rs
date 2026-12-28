//! Read Q8_0 matrices and individual Q6_K experts from a GGUF v3 shard.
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
                r.seek(SeekFrom::Current(n.try_into().map_err(|_| invalid())?))?;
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
    r.seek(SeekFrom::Current(n.try_into().map_err(|_| invalid())?))?;
    Ok(())
}

pub struct Matrix {
    pub blocks: Vec<Block>,
    pub width: usize,
    pub rows: usize,
}
fn region(
    r: &mut (impl Read + Seek),
    wanted: &str,
    expert: Option<u64>,
) -> io::Result<(usize, usize, usize)> {
    let (rank_expected, kind_expected, group, size) = if expert.is_some() {
        (3, 14, 256, 210)
    } else {
        (2, 8, 32, 34)
    };
    r.rewind()?;
    if read::<4>(r)? != *b"GGUF" || u32le(r)? != 3 {
        return Err(invalid());
    }
    let tensors = u64le(r)?;
    let mut alignment = 32u64;
    for _ in 0..u64le(r)? {
        let key = name(r)?;
        let kind = u32le(r)?;
        if key == "general.alignment" {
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
    let mut found = None;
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
        if key == wanted {
            if found.is_some()
                || rank != rank_expected
                || kind != kind_expected
                || expert.unwrap_or(0) >= dims[2]
                || offset % alignment != 0
            {
                return Err(invalid());
            }
            found = Some((dims[0], dims[1], offset));
        }
    }
    let (width, rows, offset) = found.ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))?;
    if width == 0 || width % group != 0 || width > 8192 || !(1..=248320).contains(&rows) {
        return Err(invalid());
    }
    let bytes = width / group * rows * size;
    let relative = expert.unwrap_or(0).checked_mul(bytes).ok_or_else(invalid)?;
    let start = r
        .stream_position()?
        .checked_next_multiple_of(alignment)
        .and_then(|base| base.checked_add(offset))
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

pub fn expert(
    r: &mut (impl Read + Seek),
    wanted: &str,
    index: u64,
) -> io::Result<(usize, usize, Vec<u8>)> {
    let (width, rows, bytes) = region(r, wanted, Some(index))?;
    let mut w = vec![0; bytes];
    r.read_exact(&mut w)?;
    Ok((width, rows, w))
}

pub fn matrix(r: &mut (impl Read + Seek), wanted: &str) -> io::Result<Matrix> {
    let (width, rows, bytes) = region(r, wanted, None)?;
    let count = bytes / 34;
    let mut blocks = vec![
        Block {
            scale: [0; 2],
            values: [0; 32]
        };
        count
    ];
    // Block has alignment one, no padding, and all bit patterns are valid.
    let dst = unsafe { std::slice::from_raw_parts_mut(blocks.as_mut_ptr().cast::<u8>(), bytes) };
    r.read_exact(dst)?;
    Ok(Matrix {
        blocks,
        width,
        rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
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
        assert_eq!(expert(&mut r, "w", 1).unwrap(), (256, 1, vec![2; 210]));
        assert!(expert(&mut r, "w", 2).is_err());
        assert!(matrix(&mut r, "w").is_err());
    }
}
