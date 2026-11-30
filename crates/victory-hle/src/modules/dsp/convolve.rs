//! The DSP's convolution, computed on the CPU.
//!
//! The title hands over each impulse response already in the coprocessor's
//! layout. Read from the responses the retail title passes to `XDspActivate`
//! (every block below checked against its neighbours): blocks of 2048 floats, each
//! the unscaled 2048-point FFT of a 2048-sample window of the response that
//! starts one block (1024 samples) before that block's own 1024 samples
//! (window k covers samples (k-1)*1024 .. (k+1)*1024, zeros before 0). The
//! bins are interleaved re/im, 0 to 1023 in natural order; bin 0's imaginary
//! slot is 0 (the Nyquist bin is not kept). A last block that starts with
//! the word 0xFFFFACE1 holds the hardware's schedule and is not response data.
//!
//! With windows like that, an input block zero-padded to 2048 samples and
//! multiplied with window k gives, in the second half of the inverse FFT,
//! that block's part of the output k blocks later: each output block is the
//! second half of IFFT(sum over k of X[t-k] * H[k]) / 2048. How the hardware
//! scales its result is not known; `dsp::GAIN` makes up for it.
//!
//! Every signal here is real, so each 2048-point transform is done as a
//! 1024-point complex one (even samples as the real part, odd ones as the
//! imaginary part), with each stage's rotations side by side so the compiler
//! can vectorise the butterflies (`PR #4433`, AVX2 dispatch without FMA).

const N: usize = 2048;
const B: usize = 1024;
const TRAILER: u32 = 0xFFFF_ACE1;

/// A complex radix-2 FFT of 1024 points, and what turns it into the
/// transforms of 2048 real samples.
struct Fft {
    /// The butterfly rotations of every stage, the stage of length `len`
    /// starting at `len / 2 - 1`.
    twiddle_re: Vec<f32>,
    twiddle_im: Vec<f32>,
    rev: Vec<u16>,
    /// `exp(-2πik/2048)`, between the 1024-point and the 2048-point bins.
    split_re: Vec<f32>,
    split_im: Vec<f32>,
}

fn fft() -> &'static Fft {
    static FFT: std::sync::OnceLock<Fft> = std::sync::OnceLock::new();
    FFT.get_or_init(|| {
        let bits = B.trailing_zeros();
        let rev = (0..B).map(|i| (i.reverse_bits() >> (usize::BITS - bits)) as u16).collect();
        let turn = |k: usize, n: usize| {
            let a = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
            (a.cos() as f32, a.sin() as f32)
        };
        let (twiddle_re, twiddle_im) = std::iter::successors(Some(2), |&len| (len < B).then_some(len * 2))
            .flat_map(|len| (0..len / 2).map(move |k| turn(k, len)))
            .unzip();
        let (split_re, split_im) = (0..B).map(|k| turn(k, N)).unzip();
        Fft { twiddle_re, twiddle_im, rev, split_re, split_im }
    })
}

impl Fft {
    /// In place; `INVERSE` flips the sign of the exponent and does not scale.
    #[inline(always)]
    fn run<const INVERSE: bool>(&self, re: &mut [f32; B], im: &mut [f32; B]) {
        for i in 0..B {
            let j = self.rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= B {
            let half = len / 2;
            let wr = &self.twiddle_re[half - 1..][..half];
            let wi = &self.twiddle_im[half - 1..][..half];
            for (re, im) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
                let (are, bre) = re.split_at_mut(half);
                let (aim, bim) = im.split_at_mut(half);
                let lanes = are.iter_mut().zip(aim).zip(bre.iter_mut().zip(bim)).zip(wr.iter().zip(wi));
                for (((ar, ai), (br, bi)), (&cr, &s)) in lanes {
                    let ci = if INVERSE { -s } else { s };
                    let (tr, ti) = (*br * cr - *bi * ci, *br * ci + *bi * cr);
                    *br = *ar - tr;
                    *bi = *ai - ti;
                    *ar += tr;
                    *ai += ti;
                }
            }
            len *= 2;
        }
    }

    /// Bins 0 to 1023 of the 2048-point transform of `samples` (an even
    /// number of them, zeros after them); a non-finite sample counts as zero.
    #[inline(always)]
    fn forward_real(&self, samples: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
        let mut re = [0f32; B];
        let mut im = [0f32; B];
        let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
        for (pair, (r, i)) in samples.chunks_exact(2).zip(re.iter_mut().zip(im.iter_mut())) {
            *r = finite(pair[0]);
            *i = finite(pair[1]);
        }
        self.run::<false>(&mut re, &mut im);
        for k in 0..B {
            let j = (B - k) % B;
            // the spectra of the even and of the odd samples
            let (even_re, even_im) = (0.5 * (re[k] + re[j]), 0.5 * (im[k] - im[j]));
            let (odd_re, odd_im) = (0.5 * (im[k] + im[j]), 0.5 * (re[j] - re[k]));
            let (wr, wi) = (self.split_re[k], self.split_im[k]);
            out_re[k] = even_re + odd_re * wr - odd_im * wi;
            out_im[k] = even_im + odd_re * wi + odd_im * wr;
        }
    }

    /// Samples 1024 to 2047, times `scale`, of the unscaled inverse transform
    /// of a real signal's spectrum, given its bins 0 to 1023. Bin 0's
    /// imaginary part and the Nyquist bin count as zero.
    #[inline(always)]
    fn inverse_real_second_half(&self, yr: &[f32; B], yi: &[f32; B], output: &mut [f32], scale: f32) {
        let mut re = [0f32; B];
        let mut im = [0f32; B];
        for k in 0..B {
            // bin k + 1024 is the mirror of bin 1024 - k
            let (mr, mi) = if k == 0 { (0.0, 0.0) } else { (yr[B - k], -yi[B - k]) };
            let own_im = if k == 0 { 0.0 } else { yi[k] };
            let (even_re, even_im) = (yr[k] + mr, own_im + mi);
            let (diff_re, diff_im) = (yr[k] - mr, own_im - mi);
            let (wr, wi) = (self.split_re[k], -self.split_im[k]);
            let (odd_re, odd_im) = (diff_re * wr - diff_im * wi, diff_re * wi + diff_im * wr);
            // even samples come out in the real part, odd ones in the imaginary
            re[k] = even_re - odd_im;
            im[k] = even_im + odd_re;
        }
        self.run::<true>(&mut re, &mut im);
        for ((pair, &r), &i) in output.chunks_exact_mut(2).zip(&re[B / 2..]).zip(&im[B / 2..]) {
            pair[0] = r * scale;
            pair[1] = i * scale;
        }
    }
}

/// One mono convolution stream's state.
pub(super) struct Convolver {
    /// The response's windows: `parts` blocks of 1024 bins, split re/im.
    h_re: Vec<f32>,
    h_im: Vec<f32>,
    parts: usize,
    /// The last `parts` input spectra, a ring; `head` is the newest.
    x_re: Vec<f32>,
    x_im: Vec<f32>,
    head: usize,
    /// Input blocks in a row that were silent: once the ring holds only
    /// silence, the output is silence without any arithmetic.
    quiet: usize,
}

impl Convolver {
    /// `None` when the response is not in the layout described above.
    pub(super) fn new(ir: &[f32]) -> Option<Self> {
        if ir.is_empty() || !ir.len().is_multiple_of(N) {
            return None;
        }
        let mut blocks = ir.len() / N;
        if ir[(blocks - 1) * N].to_bits() == TRAILER {
            blocks -= 1;
        }
        // trailing windows of zeros add nothing
        while blocks > 0 && ir[(blocks - 1) * N..blocks * N].iter().all(|&v| v == 0.0) {
            blocks -= 1;
        }
        let parts = blocks.max(1);
        let mut h_re = vec![0f32; parts * B];
        let mut h_im = vec![0f32; parts * B];
        for k in 0..blocks {
            let block = &ir[k * N..(k + 1) * N];
            for bin in 0..B {
                let (r, i) = (block[2 * bin], block[2 * bin + 1]);
                // a non-finite value is not response data; leave it out
                h_re[k * B + bin] = if r.is_finite() { r } else { 0.0 };
                h_im[k * B + bin] = if i.is_finite() { i } else { 0.0 };
            }
        }
        Some(Self {
            h_re,
            h_im,
            parts,
            x_re: vec![0f32; parts * B],
            x_im: vec![0f32; parts * B],
            head: 0,
            quiet: usize::MAX,
        })
    }

    /// One block: 1024 input samples in, 1024 output samples out, times `gain`.
    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gain: f32) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2.
            unsafe { self.process_avx2(input, output, gain) };
            return;
        }
        self.process_block(input, output, gain);
    }

    /// [`Convolver::process_block`], compiled with its callees for AVX2.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    fn process_avx2(&mut self, input: &[f32], output: &mut [f32], gain: f32) {
        self.process_block(input, output, gain);
    }

    #[inline(always)]
    fn process_block(&mut self, input: &[f32], output: &mut [f32], gain: f32) {
        let silent = input.iter().all(|&v| v == 0.0 || !v.is_finite());
        self.quiet = if silent { self.quiet.saturating_add(1) } else { 0 };
        self.head = (self.head + 1) % self.parts;
        let slot = self.head * B;
        if silent {
            self.x_re[slot..slot + B].fill(0.0);
            self.x_im[slot..slot + B].fill(0.0);
            if self.quiet >= self.parts {
                output.fill(0.0);
                return;
            }
        } else {
            fft().forward_real(input, &mut self.x_re[slot..slot + B], &mut self.x_im[slot..slot + B]);
        }
        // sum over k of X[t-k] * H[k]
        let mut yr = [0f32; B];
        let mut yi = [0f32; B];
        for k in 0..self.parts {
            let x = ((self.head + self.parts - k) % self.parts) * B;
            let h = k * B;
            let (xr, xi) = (&self.x_re[x..x + B], &self.x_im[x..x + B]);
            let (hr, hi) = (&self.h_re[h..h + B], &self.h_im[h..h + B]);
            for bin in 0..B {
                yr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
                yi[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
            }
        }
        fft().inverse_real_second_half(&yr, &yi, output, gain / N as f32);
    }
}

/// Builds a response in the hardware layout from time-domain samples, as
/// the title's responses were found to be laid out.
#[cfg(test)]
pub(super) fn layout(ir: &[f32]) -> Vec<f32> {
    // one window more than the response has blocks: its first half holds the last block
    let blocks = ir.len().div_ceil(B) + 1;
    let mut out = vec![0f32; (blocks + 1) * N];
    for k in 0..blocks {
        let mut window = [0f32; N];
        for (i, w) in window.iter_mut().enumerate() {
            let t = (k * B + i) as isize - B as isize;
            if t >= 0 && (t as usize) < ir.len() {
                *w = ir[t as usize];
            }
        }
        let mut re = [0f32; B];
        let mut im = [0f32; B];
        fft().forward_real(&window, &mut re, &mut im);
        for bin in 0..B {
            out[k * N + 2 * bin] = re[bin];
            out[k * N + 2 * bin + 1] = if bin == 0 { 0.0 } else { im[bin] };
        }
    }
    out[blocks * N] = f32::from_bits(TRAILER);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_direct_convolution_across_blocks() {
        let ir: Vec<f32> = (0..2500).map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0 * (-(i as f32) / 900.0).exp()).collect();
        let mut c = Convolver::new(&layout(&ir)).unwrap();
        let input: Vec<f32> = (0..B * 5).map(|i| ((i * 13 % 29) as f32 - 14.0) / 20.0).collect();
        let mut got = vec![0f32; B * 5];
        for (i, o) in input.chunks(B).zip(got.chunks_mut(B)) {
            c.process(i, o, 1.0);
        }
        for n in 0..B * 5 {
            let want: f32 = (0..=n).filter(|&m| n - m < ir.len()).map(|m| input[m] * ir[n - m]).sum();
            assert!((got[n] - want).abs() < 2e-3, "sample {n}: {} vs {want}", got[n]);
        }
    }

    #[test]
    fn the_real_transform_matches_a_plain_sum() {
        let samples: Vec<f32> = (0..N).map(|i| ((i * 31 % 97) as f32 - 48.0) / 64.0).collect();
        let (mut re, mut im) = ([0f32; B], [0f32; B]);
        fft().forward_real(&samples, &mut re, &mut im);
        for bin in 0..B {
            let (mut want_re, mut want_im) = (0f64, 0f64);
            for (n, &v) in samples.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * ((bin * n) % N) as f64 / N as f64;
                want_re += f64::from(v) * a.cos();
                want_im += f64::from(v) * a.sin();
            }
            let off = (f64::from(re[bin]) - want_re).abs().max((f64::from(im[bin]) - want_im).abs());
            assert!(off < 2e-3, "bin {bin}: off by {off}");
        }
    }

    #[test]
    fn what_the_processor_selects_gives_the_portable_bits() {
        let ir: Vec<f32> = (0..2500).map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0).collect();
        let mut selected = Convolver::new(&layout(&ir)).unwrap();
        let mut portable = Convolver::new(&layout(&ir)).unwrap();
        for block in 0..8 {
            let input: Vec<f32> = (0..B).map(|i| (((i + block * B) * 13 % 29) as f32 - 14.0) / 20.0).collect();
            let (mut a, mut b) = ([0f32; B], [0f32; B]);
            selected.process(&input, &mut a, 2.0);
            portable.process_block(&input, &mut b, 2.0);
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "block {block}");
        }
    }

    #[test]
    fn a_silent_ring_gives_silence() {
        let mut c = Convolver::new(&layout(&[1.0, 0.5])).unwrap();
        let mut out = vec![1f32; B];
        for _ in 0..4 {
            c.process(&[0.0; B], &mut out, 1.0);
        }
        assert!(out.iter().all(|&v| v == 0.0));
    }
}
