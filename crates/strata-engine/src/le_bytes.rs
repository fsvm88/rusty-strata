//! Large arrays to little-endian bytes and back: slot files and the caches a device engine takes over. A session's KV is gigabytes at
//! depth, so long arrays convert in parallel (element by element into a growing vector ran at about 1 GB/s).

use rayon::prelude::*;

/// Bytes per parallel task; an array of less than two tasks is converted by the caller's thread.
const TASK: usize = 1 << 20;

/// Fills `out` with the `N` bytes that `bytes` gives for each value of `v`: as many values as fit, the rest of `out` stays.
pub fn write<T: Copy + Sync, const N: usize>(
    v: &[T],
    out: &mut [u8],
    bytes: impl Fn(T) -> [u8; N] + Sync,
) {
    let fill = |out: &mut [u8], v: &[T]| {
        for (o, &x) in out.as_chunks_mut::<N>().0.iter_mut().zip(v) {
            *o = bytes(x);
        }
    };
    let n = TASK / N;
    if v.len() < 2 * n {
        return fill(out, v);
    }
    out.par_chunks_mut(n * N)
        .zip(v.par_chunks(n))
        .for_each(|(o, v)| fill(o, v));
}

/// [`write`] into bytes of their own.
#[must_use]
pub fn to_vec<T: Copy + Sync, const N: usize>(
    v: &[T],
    bytes: impl Fn(T) -> [u8; N] + Sync,
) -> Vec<u8> {
    let mut out = vec![0; N * v.len()];
    write(v, &mut out, bytes);
    out
}

/// The values that `value` makes of each `N` bytes of `raw`; bytes left over at the end are dropped.
#[must_use]
pub fn read<T: Copy + Default + Send, const N: usize>(
    raw: &[u8],
    value: impl Fn([u8; N]) -> T + Sync,
) -> Vec<T> {
    // zeroed pages that the worker threads touch first
    let mut out = vec![T::default(); raw.len() / N];
    let fill = |out: &mut [T], raw: &[u8]| {
        for (o, c) in out.iter_mut().zip(raw.as_chunks::<N>().0) {
            *o = value(*c);
        }
    };
    let n = TASK / N;
    if out.len() < 2 * n {
        fill(&mut out, raw);
    } else {
        out.par_chunks_mut(n)
            .zip(raw.par_chunks(n * N))
            .for_each(|(o, raw)| fill(o, raw));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{TASK, read, to_vec, write};

    #[test]
    fn values_come_back_at_every_length_around_the_parallel_one() {
        let two = 2 * TASK / 4;
        for n in [0, 1, 3, two - 1, two, two + 1, 3 * TASK / 4 + 5] {
            let v: Vec<f32> = (0..n).map(|i| i as f32 - 0.5).collect();
            let raw = to_vec(&v, f32::to_le_bytes);
            // the plain form of the same bytes
            assert!(
                raw.iter()
                    .copied()
                    .eq(v.iter().flat_map(|x| x.to_le_bytes())),
                "{n}"
            );
            assert!(read(&raw, f32::from_le_bytes) == v, "{n}");
        }
        let two = TASK;
        for n in [two - 1, two, two + 1] {
            let v: Vec<u16> = (0..n).map(|i| (i * 7) as u16).collect();
            let raw = to_vec(&v, u16::to_le_bytes);
            assert!(
                raw.iter()
                    .copied()
                    .eq(v.iter().flat_map(|x| x.to_le_bytes())),
                "{n}"
            );
            assert!(read(&raw, u16::from_le_bytes) == v, "{n}");
        }
    }

    #[test]
    fn a_length_that_does_not_fit_touches_nothing_else() {
        assert_eq!(read(&[1, 0, 2, 0, 3], u16::from_le_bytes), [1, 2]);
        let mut out = [9u8; 5];
        write(&[1u16, 2, 3], &mut out, u16::to_le_bytes);
        assert_eq!(out, [1, 0, 2, 0, 9]);
    }
}
