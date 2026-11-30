//! AVX-512 vectorised payload rounds for [`super::lanes_strip`] (adapted from
//! PR #3798 onto the phase-tracked [`super::Lane`] state machine): runs all
//! 12, 15 or 16 rANS lanes in parallel whenever every lane is inside its
//! payload (`phase == 3`, `left >= 2`, `remaining >= 2`) and at least
//! [`ROUND_BYTES`] remain in `src`, where no header/drain/finish transitions
//! can occur and every lane's bucket table stays constant for the whole burst.

use std::arch::x86_64::*;
use std::sync::OnceLock;

use super::{BUCKETS, Error, LOW, Lane, ModelTable, NONE, ROUND_BYTES, Tables};

/// Whether this processor runs the AVX-512 payload rounds (Zen 4+ and Intel
/// parts with AVX-512 F, BW, VL, VBMI2, BMI2 and POPCNT).
pub(super) fn available() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vbmi2")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("popcnt")
    })
}

/// A lane's buckets as the vector decode takes them: the starts of buckets
/// 1-8 (65536 past the model's last), and every bucket's frequency and
/// reciprocal (0 for bucket 0 or frequency 1 where `recip == 2^32`).
fn buckets(m: &ModelTable) -> ([u32; BUCKETS - 1], [u32; BUCKETS], [u32; BUCKETS]) {
    let (mut starts, mut freqs, mut recips) = ([0; BUCKETS - 1], [0; BUCKETS], [0; BUCKETS]);
    for k in 0..BUCKETS {
        let b = &m.buckets[k];
        if k > 0 {
            starts[k - 1] = u32::from(m.buckets[k - 1].last_slot) + 1;
        }
        freqs[k] = u32::from(b.eff_freq);
        recips[k] = u32::try_from(b.recip).unwrap_or(0);
    }
    (starts, freqs, recips)
}

/// Runs up to `rounds` fused payload rounds across all `LANES` simultaneously.
/// Returns `Ok(true)` if a non-final strip finished (`pos == symbols`), or
/// `Ok(false)` when `rounds` or `src` budget is exhausted.
///
/// # Safety
/// The processor must support the features checked by [`available`], and every
/// lane must have `phase == 3`, `left > rounds`, `remaining > rounds`, and
/// `remaining <= u32::MAX as usize`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn payload_rounds<const LANES: usize, const PER: usize, const STRIDE: usize>(
    t: &Tables,
    lanes: &mut [Lane; LANES],
    src: &[u8],
    src_pos: &mut usize,
    records: &mut [[u8; STRIDE]],
    symbols: usize,
    final_strip: bool,
    pos: &mut usize,
    slots: &mut u32,
    idle: &mut u32,
    mut rounds: usize,
) -> Result<bool, Error> {
    const { assert!(LANES <= 16 && (PER == 1 || PER == 2) && STRIDE == LANES * PER) };
    let flat = records.as_flattened_mut();
    let active = ((1u32 << LANES) - 1) as u16;
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi32(1);
    let low = _mm512_set1_epi32(LOW as i32);
    let slot_mask = _mm512_set1_epi32(0xffff);
    let lane_vec = |v: u32| _mm512_set1_epi32(v as i32);

    let mut v = [[0u32; 16]; 5];
    let (mut latched, mut holds) = (0u16, 0u16);
    let (mut starts, mut freqs, mut recips) = ([zero; BUCKETS - 1], [zero; BUCKETS], [zero; BUCKETS]);
    for (j, l) in lanes.iter().enumerate() {
        let bit = 1u16 << j;
        v[0][j] = l.x;
        v[1][j] = l.left;
        v[2][j] = l.latch.max(0) as u32;
        v[3][j] = l.out.max(0) as u32;
        v[4][j] = l.remaining as u32;
        latched |= if l.latch >= 0 { bit } else { 0 };
        holds |= if l.out >= 0 { bit } else { 0 };
        let (s, f, r) = buckets(&t.models[usize::from(l.model & 127)]);
        for k in 0..BUCKETS {
            if k > 0 {
                starts[k - 1] = _mm512_mask_mov_epi32(starts[k - 1], bit, lane_vec(s[k - 1]));
            }
            freqs[k] = _mm512_mask_mov_epi32(freqs[k], bit, lane_vec(f[k]));
            recips[k] = _mm512_mask_mov_epi32(recips[k], bit, lane_vec(r[k]));
        }
    }
    // SAFETY: 64 bytes each.
    let [mut x, mut left, mut latch, mut out, mut rem] =
        v.map(|arr| unsafe { _mm512_loadu_si512(arr.as_ptr().cast()) });

    let mut cur_pos = *pos;
    let mut cur_slots = *slots as u16;
    let mut cur_idle = *idle;
    let mut next = *src_pos;
    let mut at = (cur_pos / PER) * STRIDE + (cur_pos % PER);
    let mut strip_done = false;

    while rounds > 0 && src.len() - next >= ROUND_BYTES {
        let blocked = holds & cur_slots;
        let need = !latched;
        let want = need & !blocked & active;
        let take = _pdep_u32((1 << ROUND_BYTES) - 1, u32::from(want)) as u16;
        let taken = take.count_ones() as usize;
        let late = if taken == ROUND_BYTES {
            !((2u32 << (15 - take.leading_zeros())) - 1) as u16
        } else {
            0
        };
        let step = active & !blocked & !(need & late);
        if take != 0 {
            // SAFETY: `taken <= ROUND_BYTES <= src.len() - next`.
            let bytes = unsafe { _mm_maskz_expandloadu_epi8(take, src.as_ptr().add(next).cast()) };
            latch = _mm512_mask_mov_epi32(latch, take, _mm512_cvtepu8_epi32(bytes));
            latched |= take;
            next += taken;
        }
        let deliver = step & holds;
        if deliver != 0 {
            debug_assert!(cur_pos < symbols);
            let sym_bytes = _mm512_cvtepi32_epi8(out);
            // SAFETY: `at + j * PER` lies within `flat` for every active lane `j`.
            unsafe {
                let to = flat.as_mut_ptr().add(at).cast();
                if PER == 1 {
                    _mm_mask_storeu_epi8(to, deliver, sym_bytes);
                } else {
                    let spread = _pdep_u32(u32::from(deliver), 0x5555_5555);
                    _mm256_mask_storeu_epi8(to, spread, _mm256_cvtepu8_epi16(sym_bytes));
                }
            }
            holds &= !deliver;
            cur_slots |= deliver;
        }
        let read = step & latched & _mm512_cmplt_epu32_mask(x, low);
        let x1 = _mm512_mask_mov_epi32(x, read, _mm512_or_si512(_mm512_slli_epi32::<8>(x), latch));
        left = _mm512_mask_sub_epi32(left, read, left, one);
        latched &= !read;

        let decoded = step & _mm512_cmpgt_epu32_mask(x1, low);
        if decoded != 0 {
            let slot = _mm512_and_si512(x1, slot_mask);
            if decoded & _mm512_cmpeq_epi32_mask(slot, zero) != 0 {
                return Err(Error("unused rANS slot"));
            }
            let (mut first, mut f, mut recip, mut b) = (one, freqs[0], recips[0], zero);
            let mut above = 0u16;
            for k in 0..BUCKETS - 1 {
                let on = _mm512_cmple_epu32_mask(starts[k], slot);
                above |= on;
                first = _mm512_mask_mov_epi32(first, on, starts[k]);
                f = _mm512_mask_mov_epi32(f, on, freqs[k + 1]);
                recip = _mm512_mask_mov_epi32(recip, on, recips[k + 1]);
                b = _mm512_mask_add_epi32(b, on, b, one);
            }
            let base = _mm512_srli_epi32::<1>(_mm512_sllv_epi32(one, b));
            let whole = above & _mm512_cmpeq_epi32_mask(f, one);
            let offset = _mm512_sub_epi32(slot, first);
            let even = _mm512_srli_epi64::<32>(_mm512_mul_epu32(offset, recip));
            let odd = _mm512_mul_epu32(_mm512_srli_epi64::<32>(offset), _mm512_srli_epi64::<32>(recip));
            let q = _mm512_mask_blend_epi32(0xaaaa, even, odd);
            let q = _mm512_mask_mov_epi32(q, whole, offset);
            let rem_slot = _mm512_sub_epi32(offset, _mm512_mullo_epi32(q, f));
            let after = _mm512_add_epi32(_mm512_mullo_epi32(_mm512_srli_epi32::<16>(x1), f), rem_slot);
            x = _mm512_mask_mov_epi32(x, decoded, after);
            out = _mm512_mask_mov_epi32(out, decoded, _mm512_add_epi32(base, q));
            holds |= decoded;
            rem = _mm512_mask_sub_epi32(rem, decoded, rem, one);
        }
        x = _mm512_mask_mov_epi32(x, step & !decoded, x1);

        if cur_slots == active {
            cur_slots = 0;
            cur_pos += 1;
            at += if cur_pos % PER == 0 { STRIDE - PER + 1 } else { 1 };
            if !final_strip && cur_pos == symbols {
                strip_done = true;
                break;
            }
        }
        cur_idle = if taken > 0 || deliver != 0 { 0 } else { cur_idle + 1 };
        if cur_idle > 64 {
            return Err(Error("the stream ends early or is corrupt"));
        }
        rounds -= 1;
    }

    *src_pos = next;
    *pos = cur_pos;
    *slots = u32::from(cur_slots);
    *idle = cur_idle;
    let mut back = [[0u32; 16]; 5];
    for (arr, vec) in back.iter_mut().zip([x, left, latch, out, rem]) {
        // SAFETY: 64 bytes each.
        unsafe { _mm512_storeu_si512(arr.as_mut_ptr().cast(), vec) };
    }
    for (j, l) in lanes.iter_mut().enumerate() {
        let on = |mask: u16| mask & (1u16 << j) != 0;
        l.x = back[0][j];
        l.left = back[1][j];
        l.latch = if on(latched) { back[2][j] as i16 } else { NONE };
        l.out = if on(holds) { back[3][j] as i16 } else { NONE };
        l.remaining = back[4][j] as usize;
    }
    Ok(strip_done)
}
