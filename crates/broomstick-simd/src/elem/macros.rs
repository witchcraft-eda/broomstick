//! Single-source-of-truth macro generators for `f64` and `f32` vectorized
//! elementary math kernels.
//!
//! Each architecture backend (`portable`, `neon`, `wasm`, `avx2`, `avx512`)
//! implements a small register wrapper (`VecF64` / `VecF32`) and invokes
//! [`impl_elem_f64_kernels!`] and [`impl_elem_f32_kernels!`] with its optional
//! `#[target_feature(...)]` attribute so LLVM inlines every register primitive
//! directly into the hot loop with zero function-call overhead.
//!
//! For 128-bit/256-bit SIMD backends (`LANES <= 4`, notably `aarch64` NEON
//! `f64x2` / `f32x4`), every kernel runs a call-free 4-way ILP unrolled inner
//! loop (`1 uminv` per 8 `f64` or 16 `f32` elements). Breaking out of the
//! inner loop on rare edge chunks keeps all 32 SIMD registers live across
//! iterations without ABI call-clobber spills (critical on AAPCS64 where no
//! full 128-bit `q` register is callee-saved), while preserving exact
//! bit-for-bit parity with the scalar/portable paths.

macro_rules! impl_elem_f64_kernels {
    ($vec:ty, $vis:vis $(, #[$tf:meta])?) => {
        const EXP_LIMIT_F64: f64 = 708.0;
        const LN2_HI_F64: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
        const LN2_LO_F64: f64 = f64::from_bits(0x3d2e_f357_93c7_6730);
        const LOG2_E_F64: f64 = core::f64::consts::LOG2_E;
        const PIO2_1_F64: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
        const PIO2_2_F64: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
        const PIO2_3_F64: f64 = f64::from_bits(0x3ba3_198a_2e03_7073);
        const FRAC_2_PI_F64: f64 = core::f64::consts::FRAC_2_PI;
        const TRIG_LIMIT_F64: f64 = 524_288.0;
        const UNROLL_4_F64: bool = <$vec>::LANES <= 4;

        $(#[$tf])?
        #[inline]
        fn exp_m1_poly_f64(r: $vec) -> $vec {
            let r2 = r.mul(r);
            let r4 = r2.mul(r2);
            let r8 = r4.mul(r4);

            let p01 = r.fmadd(<$vec>::splat(1.0 / 6.0), <$vec>::splat(0.5));
            let p23 = r.fmadd(<$vec>::splat(1.0 / 120.0), <$vec>::splat(1.0 / 24.0));
            let p45 = r.fmadd(<$vec>::splat(1.0 / 5_040.0), <$vec>::splat(1.0 / 720.0));
            let p67 = r.fmadd(<$vec>::splat(1.0 / 362_880.0), <$vec>::splat(1.0 / 40_320.0));
            let p89 = r.fmadd(
                <$vec>::splat(1.0 / 39_916_800.0),
                <$vec>::splat(1.0 / 3_628_800.0),
            );
            let pab = r.fmadd(
                <$vec>::splat(1.0 / 6_227_020_800.0),
                <$vec>::splat(1.0 / 479_001_600.0),
            );
            let pcd = r.fmadd(
                <$vec>::splat(1.0 / 1_307_674_368_000.0),
                <$vec>::splat(1.0 / 87_178_291_200.0),
            );

            let q0 = r2.fmadd(p23, p01);
            let q1 = r2.fmadd(p67, p45);
            let q2 = r2.fmadd(pab, p89);
            let q = r8.fmadd(r4.fmadd(pcd, q2), r4.fmadd(q1, q0));

            r2.fmadd(q, r)
        }

        $(#[$tf])?
        #[inline]
        fn exp_core_f64(x: $vec) -> $vec {
            let k = x.mul(<$vec>::splat(LOG2_E_F64)).round_nearest();
            let nk = k.neg();
            let r = nk.fmadd(
                <$vec>::splat(LN2_LO_F64),
                nk.fmadd(<$vec>::splat(LN2_HI_F64), x),
            );
            let poly = <$vec>::splat(1.0).add(exp_m1_poly_f64(r));

            poly.mul(<$vec>::exp2_int(k))
        }

        $(#[$tf])?
        #[inline]
        fn expm1_core_f64(x: $vec, ax: $vec) -> $vec {
            let small_bound = <$vec>::splat(0.55);
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let neg_one = <$vec>::splat(-1.0);
            let k_lo = <$vec>::splat(-54.0);
            let k_hi = <$vec>::splat(54.0);

            let is_small = ax.cmple(small_bound);
            let k_raw = x.mul(<$vec>::splat(LOG2_E_F64)).round_nearest();
            let k = <$vec>::select(is_small, zero, k_raw);
            let nk = k.neg();
            let r_red = nk.fmadd(
                <$vec>::splat(LN2_LO_F64),
                nk.fmadd(<$vec>::splat(LN2_HI_F64), x),
            );
            let r = <$vec>::select(is_small, x, r_red);
            let p = exp_m1_poly_f64(r);
            let s = <$vec>::exp2_int(k);

            let mid = s.fmadd(p, s.sub(one));
            let hi = s.fmadd(p, s);
            let big = <$vec>::select(
                k.cmple(k_lo),
                neg_one,
                <$vec>::select(k.cmpge(k_hi), hi, mid),
            );

            <$vec>::select(x.cmpeq(zero), x, <$vec>::select(is_small, p, big))
        }

        $(#[$tf])?
        #[inline]
        fn ln_m_poly_f64(z: $vec) -> $vec {
            let z2 = z.mul(z);
            let z4 = z2.mul(z2);

            let p01 = z.fmadd(<$vec>::splat(1.0 / 5.0), <$vec>::splat(1.0 / 3.0));
            let p23 = z.fmadd(<$vec>::splat(1.0 / 9.0), <$vec>::splat(1.0 / 7.0));
            let p45 = z.fmadd(<$vec>::splat(1.0 / 13.0), <$vec>::splat(1.0 / 11.0));
            let p67 = z.fmadd(<$vec>::splat(1.0 / 17.0), <$vec>::splat(1.0 / 15.0));
            let p89 = z.fmadd(<$vec>::splat(1.0 / 21.0), <$vec>::splat(1.0 / 19.0));

            let q0 = z2.fmadd(p23, p01);
            let q1 = z2.fmadd(p67, p45);

            <$vec>::splat(2.0)
                .mul(z)
                .mul(z4.fmadd(z4.fmadd(p89, q1), q0))
        }

        $(#[$tf])?
        #[inline]
        fn ln_core_f64(x: $vec) -> $vec {
            let (ef, m) = x.frexp_sqrt2();
            let f = m.sub(<$vec>::splat(1.0));
            let s = f.div(<$vec>::splat(2.0).add(f));
            let poly = ln_m_poly_f64(s.mul(s));
            let hfsq = <$vec>::splat(0.5).mul(f).mul(f);
            let corr = ef.fmadd(<$vec>::splat(LN2_LO_F64), s.mul(hfsq.add(poly)));

            ef.fmadd(<$vec>::splat(LN2_HI_F64), f.sub(hfsq.sub(corr)))
        }

        $(#[$tf])?
        #[inline]
        fn ln_1p_core_f64(x: $vec) -> $vec {
            let ax = x.abs();
            let is_small = ax.cmple(<$vec>::splat(0.29));
            let one = <$vec>::splat(1.0);
            let zero = <$vec>::splat(0.0);

            if <$vec>::mask_all_true(is_small) {
                let s = x.div(<$vec>::splat(2.0).add(x));
                let poly = ln_m_poly_f64(s.mul(s));
                let hfsq = <$vec>::splat(0.5).mul(x).mul(x);
                let corr = s.mul(hfsq.add(poly));
                let res = x.sub(hfsq.sub(corr));

                return <$vec>::select(x.cmpeq(zero), x, res);
            }

            let u_raw = one.add(x);
            let u = <$vec>::select(is_small, one, u_raw);
            let (ef_gen, m_gen) = u.frexp_sqrt2();
            let ef = <$vec>::select(is_small, zero, ef_gen);
            let f = <$vec>::select(is_small, x, m_gen.sub(one));

            let big = ax.cmpge(one);
            let c = <$vec>::select(big, x.sub(u_raw).add(one), one.sub(u_raw).add(x));
            let c_over_u = <$vec>::select(is_small, zero, c.div(u));

            let s = f.div(<$vec>::splat(2.0).add(f));
            let poly = ln_m_poly_f64(s.mul(s));
            let hfsq = <$vec>::splat(0.5).mul(f).mul(f);
            let corr = ef
                .fmadd(<$vec>::splat(LN2_LO_F64), s.mul(hfsq.add(poly)))
                .add(c_over_u);

            let res = ef.fmadd(<$vec>::splat(LN2_HI_F64), f.sub(hfsq.sub(corr)));

            <$vec>::select(x.cmpeq(zero), x, res)
        }

        $(#[$tf])?
        #[inline]
        fn sin_cos_core_f64(x: $vec) -> ($vec, $vec) {
            let zero = <$vec>::splat(0.0);
            let k = x.mul(<$vec>::splat(FRAC_2_PI_F64)).round_nearest();
            let nk = k.neg();
            let r_red = nk.fmadd(
                <$vec>::splat(PIO2_3_F64),
                nk.fmadd(
                    <$vec>::splat(PIO2_2_F64),
                    nk.fmadd(<$vec>::splat(PIO2_1_F64), x),
                ),
            );
            let r = <$vec>::select(k.cmpeq(zero), x, r_red);

            let r2 = r.mul(r);
            let r4 = r2.mul(r2);
            let r8 = r4.mul(r4);

            let s01 = r2.fmadd(<$vec>::splat(1.0 / 120.0), <$vec>::splat(-1.0 / 6.0));
            let s23 = r2.fmadd(
                <$vec>::splat(1.0 / 362_880.0),
                <$vec>::splat(-1.0 / 5_040.0),
            );
            let s45 = r2.fmadd(
                <$vec>::splat(1.0 / 6_227_020_800.0),
                <$vec>::splat(-1.0 / 39_916_800.0),
            );
            let s67 = r2.fmadd(
                <$vec>::splat(1.0 / 355_687_428_096_000.0),
                <$vec>::splat(-1.0 / 1_307_674_368_000.0),
            );
            let ps = r8.fmadd(r4.fmadd(s67, s45), r4.fmadd(s23, s01));
            let s = r.mul(r2).fmadd(ps, r);

            let c01 = r2.fmadd(<$vec>::splat(-1.0 / 720.0), <$vec>::splat(1.0 / 24.0));
            let c23 = r2.fmadd(
                <$vec>::splat(-1.0 / 3_628_800.0),
                <$vec>::splat(1.0 / 40_320.0),
            );
            let c45 = r2.fmadd(
                <$vec>::splat(-1.0 / 87_178_291_200.0),
                <$vec>::splat(1.0 / 479_001_600.0),
            );
            let c6 = <$vec>::splat(1.0 / 20_922_789_888_000.0);
            let pc = r8.fmadd(r4.fmadd(c6, c45), r4.fmadd(c23, c01));
            let c = r4.fmadd(pc, r2.fmadd(<$vec>::splat(-0.5), <$vec>::splat(1.0)));

            let (sin_raw, cos_v) = <$vec>::sin_cos_quadrant(k, s, c);
            let sin_v = <$vec>::select(x.cmpeq(zero), x, sin_raw);

            (sin_v, cos_v)
        }

        $(#[$tf])?
        #[inline]
        fn tanh_small_mag_f64(axs: $vec) -> $vec {
            let one = <$vec>::splat(1.0);
            let z = axs.mul(axs);
            let p = z.fmadd(
                z.fmadd(
                    z.fmadd(
                        <$vec>::splat(-4.933_338_266_671_6e-7),
                        <$vec>::splat(-0.000_293_040_293_040_293_04),
                    ),
                    <$vec>::splat(-0.022_222_222_222_222_223),
                ),
                <$vec>::splat(-1.0 / 3.0),
            );
            let q = z.fmadd(
                z.fmadd(
                    z.fmadd(
                        z.fmadd(
                            <$vec>::splat(4.933_338_266_671_6e-7),
                            <$vec>::splat(0.000_310_800_310_800_310_8),
                        ),
                        <$vec>::splat(0.025_641_025_641_025_64),
                    ),
                    <$vec>::splat(0.466_666_666_666_666_7),
                ),
                one,
            );

            axs.mul(z).fmadd(p.div(q), axs)
        }

        $(#[$tf])?
        #[inline]
        fn tanh_med_core_f64(x: $vec, ax: $vec) -> $vec {
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let two = <$vec>::splat(2.0);
            let sat_bound = <$vec>::splat(20.0);
            let is_sat = ax.cmpge(sat_bound);

            let u = <$vec>::select(is_sat, zero, two.mul(ax));
            let e = exp_core_f64(u);
            let med_mag = one.sub(two.div(e.add(one)));
            let mag = <$vec>::select(is_sat, one, med_mag);

            mag.copysign(x)
        }

        $(#[$tf])?
        #[inline]
        fn tanh_core_f64(x: $vec) -> $vec {
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let two = <$vec>::splat(2.0);
            let small_bound = <$vec>::splat(0.6);
            let sat_bound = <$vec>::splat(20.0);

            let ax = x.abs();
            let is_small = ax.cmple(small_bound);

            if <$vec>::mask_all_true(is_small) {
                return tanh_small_mag_f64(ax).copysign(x);
            }

            if <$vec>::mask_all_true(ax.cmpgt(small_bound)) {
                return tanh_med_core_f64(x, ax);
            }

            let is_sat = ax.cmpge(sat_bound);
            let axs = <$vec>::select(is_small, ax, zero);
            let small_mag = tanh_small_mag_f64(axs);

            let u = <$vec>::select(is_sat, zero, two.mul(ax));
            let e = exp_core_f64(u);
            let med_mag = one.sub(two.div(e.add(one)));

            let mag = <$vec>::select(is_small, small_mag, <$vec>::select(is_sat, one, med_mag));
            let signed = mag.copysign(x);

            <$vec>::select(x.cmpeq(x), signed, x)
        }

        $(#[$tf])?
        #[inline]
        fn recip_sqrt_core_f64(x: $vec) -> $vec {
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let neg_half = <$vec>::splat(-0.5);
            let hi = <$vec>::splat(1.0e300);

            let s = x.sqrt();
            let r = one.div(s);
            let ns = s.neg();
            let err_div = ns.fmadd(r, one);
            let err_sq = ns.fmadd(s, x);
            let corr = neg_half.mul(r).fmadd(err_sq.mul(r), err_div);
            let refined = r.fmadd(corr, r);
            let refinable = <$vec>::mask_and(x.cmpgt(zero), x.cmplt(hi));

            <$vec>::select(refinable, refined, r)
        }

        $(#[$tf])?
        #[inline]
        fn limexp_mixed_f64(x: $vec, v_xmax: $vec, v_em_hi: $vec, v_em_lo: $vec) -> $vec {
            let zero = <$vec>::splat(0.0);
            let half = <$vec>::splat(0.5);
            let one = <$vec>::splat(1.0);

            let in_exp = x.cmple(v_xmax);

            if <$vec>::mask_all_true(in_exp) {
                return exp_core_f64(x);
            }

            let x_exp = <$vec>::select(in_exp, x, zero);
            let exp_val = exp_core_f64(x_exp);
            let d = <$vec>::select(in_exp, zero, x.sub(v_xmax));
            let frac = d.div(one.add(d));
            let poly_tail = half.mul(d).fmadd(frac, one.add(d));
            let tail = v_em_hi.fmadd(poly_tail, v_em_lo.mul(poly_tail));

            <$vec>::select(in_exp, exp_val, tail)
        }

        $(#[$tf])?
        #[inline]
        fn softplus_core_f64(x: $vec, ax: $vec) -> $vec {
            let zero = <$vec>::splat(0.0);
            let e = exp_core_f64(ax.neg());
            let ln_term = ln_1p_core_f64(e);
            let max_x_0 = <$vec>::select(x.cmpgt(zero), x, zero);

            max_x_0.add(ln_term)
        }

        #[cold]
        #[inline(never)]
        fn exp_edge_slice_f64(src: &[f64], dst: &mut [f64]) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::exp_edge_f64(s);
            }
        }

        #[cold]
        #[inline(never)]
        fn expm1_edge_slice_f64(src: &[f64], dst: &mut [f64]) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::expm1_edge_f64(s);
            }
        }

        #[cold]
        #[inline(never)]
        fn ln_edge_slice_f64(src: &[f64], dst: &mut [f64]) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::ln_edge_f64(s);
            }
        }

        #[cold]
        #[inline(never)]
        fn ln_1p_edge_slice_f64(src: &[f64], dst: &mut [f64]) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::ln_1p_edge_f64(s);
            }
        }

        #[cold]
        #[inline(never)]
        fn sin_cos_edge_slice_f64(src: &[f64], sin_dst: &mut [f64], cos_dst: &mut [f64]) {
            for ((&s, sd), cd) in src.iter().zip(sin_dst).zip(cos_dst) {
                let (sv, cv) = crate::elem::scalar::sin_cos_edge_f64(s);
                *sd = sv;
                *cd = cv;
            }
        }

        #[cold]
        #[inline(never)]
        fn limexp_edge_slice_f64(src: &[f64], dst: &mut [f64], x_max: f64) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::limexp_edge_f64(s, x_max);
            }
        }

        #[cold]
        #[inline(never)]
        fn softplus_edge_slice_f64(src: &[f64], dst: &mut [f64]) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::softplus_edge_f64(s);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn exp_f64(src: &[f64], dst: &mut [f64]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F64);

            let (src_tail, dst_tail) = if UNROLL_4_F64 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let f01 = <$vec>::mask_and(x0.abs().cmple(limit), x1.abs().cmple(limit));
                        let f23 = <$vec>::mask_and(x2.abs().cmple(limit), x3.abs().cmple(limit));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(f01, f23)) {
                            break;
                        }

                        let dc4 = &mut dst4[idx];
                        exp_core_f64(x0).store_chunk(&mut dc4[0]);
                        exp_core_f64(x1).store_chunk(&mut dc4[1]);
                        exp_core_f64(x2).store_chunk(&mut dc4[2]);
                        exp_core_f64(x3).store_chunk(&mut dc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        exp_edge_slice_f64(src4[idx].as_flattened(), dst4[idx].as_flattened_mut());
                        idx += 1;
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);

                    if !<$vec>::mask_all_true(x.abs().cmple(limit)) {
                        break;
                    }

                    exp_core_f64(x).store_chunk(&mut dst_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    exp_edge_slice_f64(&src_tail[t_idx], &mut dst_tail[t_idx]);
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                exp_edge_slice_f64(src_rem, dst_rem);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn expm1_f64(src: &[f64], dst: &mut [f64]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F64);

            let (src_tail, dst_tail) = if UNROLL_4_F64 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let ax0 = x0.abs();
                        let ax1 = x1.abs();
                        let ax2 = x2.abs();
                        let ax3 = x3.abs();

                        let f01 = <$vec>::mask_and(ax0.cmple(limit), ax1.cmple(limit));
                        let f23 = <$vec>::mask_and(ax2.cmple(limit), ax3.cmple(limit));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(f01, f23)) {
                            break;
                        }

                        let dc4 = &mut dst4[idx];
                        expm1_core_f64(x0, ax0).store_chunk(&mut dc4[0]);
                        expm1_core_f64(x1, ax1).store_chunk(&mut dc4[1]);
                        expm1_core_f64(x2, ax2).store_chunk(&mut dc4[2]);
                        expm1_core_f64(x3, ax3).store_chunk(&mut dc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        expm1_edge_slice_f64(
                            src4[idx].as_flattened(),
                            dst4[idx].as_flattened_mut(),
                        );
                        idx += 1;
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);
                    let ax = x.abs();

                    if !<$vec>::mask_all_true(ax.cmple(limit)) {
                        break;
                    }

                    expm1_core_f64(x, ax).store_chunk(&mut dst_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    expm1_edge_slice_f64(&src_tail[t_idx], &mut dst_tail[t_idx]);
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                expm1_edge_slice_f64(src_rem, dst_rem);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn ln_f64(src: &[f64], dst: &mut [f64]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let lo = <$vec>::splat(f64::MIN_POSITIVE);
            let hi = <$vec>::splat(f64::MAX);

            let (src_tail, dst_tail) = if UNROLL_4_F64 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let f0 = <$vec>::mask_and(x0.cmpge(lo), x0.cmple(hi));
                        let f1 = <$vec>::mask_and(x1.cmpge(lo), x1.cmple(hi));
                        let f2 = <$vec>::mask_and(x2.cmpge(lo), x2.cmple(hi));
                        let f3 = <$vec>::mask_and(x3.cmpge(lo), x3.cmple(hi));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(
                            <$vec>::mask_and(f0, f1),
                            <$vec>::mask_and(f2, f3),
                        )) {
                            break;
                        }

                        let dc4 = &mut dst4[idx];
                        ln_core_f64(x0).store_chunk(&mut dc4[0]);
                        ln_core_f64(x1).store_chunk(&mut dc4[1]);
                        ln_core_f64(x2).store_chunk(&mut dc4[2]);
                        ln_core_f64(x3).store_chunk(&mut dc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        ln_edge_slice_f64(src4[idx].as_flattened(), dst4[idx].as_flattened_mut());
                        idx += 1;
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);
                    let fast = <$vec>::mask_and(x.cmpge(lo), x.cmple(hi));

                    if !<$vec>::mask_all_true(fast) {
                        break;
                    }

                    ln_core_f64(x).store_chunk(&mut dst_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    ln_edge_slice_f64(&src_tail[t_idx], &mut dst_tail[t_idx]);
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                ln_edge_slice_f64(src_rem, dst_rem);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn ln_1p_f64(src: &[f64], dst: &mut [f64]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let lo = <$vec>::splat(-1.0);
            let hi = <$vec>::splat(1.0e300);

            let (src_tail, dst_tail) = if UNROLL_4_F64 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let f0 = <$vec>::mask_and(x0.cmpgt(lo), x0.cmple(hi));
                        let f1 = <$vec>::mask_and(x1.cmpgt(lo), x1.cmple(hi));
                        let f2 = <$vec>::mask_and(x2.cmpgt(lo), x2.cmple(hi));
                        let f3 = <$vec>::mask_and(x3.cmpgt(lo), x3.cmple(hi));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(
                            <$vec>::mask_and(f0, f1),
                            <$vec>::mask_and(f2, f3),
                        )) {
                            break;
                        }

                        let dc4 = &mut dst4[idx];
                        ln_1p_core_f64(x0).store_chunk(&mut dc4[0]);
                        ln_1p_core_f64(x1).store_chunk(&mut dc4[1]);
                        ln_1p_core_f64(x2).store_chunk(&mut dc4[2]);
                        ln_1p_core_f64(x3).store_chunk(&mut dc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        ln_1p_edge_slice_f64(
                            src4[idx].as_flattened(),
                            dst4[idx].as_flattened_mut(),
                        );
                        idx += 1;
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);
                    let fast = <$vec>::mask_and(x.cmpgt(lo), x.cmple(hi));

                    if !<$vec>::mask_all_true(fast) {
                        break;
                    }

                    ln_1p_core_f64(x).store_chunk(&mut dst_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    ln_1p_edge_slice_f64(&src_tail[t_idx], &mut dst_tail[t_idx]);
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                ln_1p_edge_slice_f64(src_rem, dst_rem);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn sin_cos_f64(src: &[f64], sin_dst: &mut [f64], cos_dst: &mut [f64]) {
            assert_eq!(src.len(), sin_dst.len());
            assert_eq!(src.len(), cos_dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (sin_chunks, sin_rem) = sin_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let (cos_chunks, cos_rem) = cos_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(TRIG_LIMIT_F64);

            let (src_tail, sin_tail, cos_tail) = if UNROLL_4_F64 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (sin4, sint) = sin_chunks.as_chunks_mut::<4>();
                let (cos4, cost) = cos_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let f01 = <$vec>::mask_and(x0.abs().cmple(limit), x1.abs().cmple(limit));
                        let f23 = <$vec>::mask_and(x2.abs().cmple(limit), x3.abs().cmple(limit));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(f01, f23)) {
                            break;
                        }

                        let sdc4 = &mut sin4[idx];
                        let cdc4 = &mut cos4[idx];

                        let (s0, c0) = sin_cos_core_f64(x0);
                        s0.store_chunk(&mut sdc4[0]);
                        c0.store_chunk(&mut cdc4[0]);

                        let (s1, c1) = sin_cos_core_f64(x1);
                        s1.store_chunk(&mut sdc4[1]);
                        c1.store_chunk(&mut cdc4[1]);

                        let (s2, c2) = sin_cos_core_f64(x2);
                        s2.store_chunk(&mut sdc4[2]);
                        c2.store_chunk(&mut cdc4[2]);

                        let (s3, c3) = sin_cos_core_f64(x3);
                        s3.store_chunk(&mut sdc4[3]);
                        c3.store_chunk(&mut cdc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        sin_cos_edge_slice_f64(
                            src4[idx].as_flattened(),
                            sin4[idx].as_flattened_mut(),
                            cos4[idx].as_flattened_mut(),
                        );
                        idx += 1;
                    }
                }

                (st, sint, cost)
            } else {
                (src_chunks, sin_chunks, cos_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);

                    if !<$vec>::mask_all_true(x.abs().cmple(limit)) {
                        break;
                    }

                    let (sin_v, cos_v) = sin_cos_core_f64(x);
                    sin_v.store_chunk(&mut sin_tail[t_idx]);
                    cos_v.store_chunk(&mut cos_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    sin_cos_edge_slice_f64(
                        &src_tail[t_idx],
                        &mut sin_tail[t_idx],
                        &mut cos_tail[t_idx],
                    );
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                sin_cos_edge_slice_f64(src_rem, sin_rem, cos_rem);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn tanh_f64(src: &[f64], dst: &mut [f64]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let small_bound = <$vec>::splat(0.6);

            let (src_tail, dst_tail) = if UNROLL_4_F64 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();

                for (sc4, dc4) in src4.iter().zip(dst4) {
                    let x0 = <$vec>::load_chunk(&sc4[0]);
                    let x1 = <$vec>::load_chunk(&sc4[1]);
                    let x2 = <$vec>::load_chunk(&sc4[2]);
                    let x3 = <$vec>::load_chunk(&sc4[3]);

                    let ax0 = x0.abs();
                    let ax1 = x1.abs();
                    let ax2 = x2.abs();
                    let ax3 = x3.abs();

                    let s01 = <$vec>::mask_and(ax0.cmple(small_bound), ax1.cmple(small_bound));
                    let s23 = <$vec>::mask_and(ax2.cmple(small_bound), ax3.cmple(small_bound));

                    if <$vec>::mask_all_true(<$vec>::mask_and(s01, s23)) {
                        tanh_small_mag_f64(ax0).copysign(x0).store_chunk(&mut dc4[0]);
                        tanh_small_mag_f64(ax1).copysign(x1).store_chunk(&mut dc4[1]);
                        tanh_small_mag_f64(ax2).copysign(x2).store_chunk(&mut dc4[2]);
                        tanh_small_mag_f64(ax3).copysign(x3).store_chunk(&mut dc4[3]);
                    } else {
                        let m01 = <$vec>::mask_and(ax0.cmpgt(small_bound), ax1.cmpgt(small_bound));
                        let m23 = <$vec>::mask_and(ax2.cmpgt(small_bound), ax3.cmpgt(small_bound));

                        if <$vec>::mask_all_true(<$vec>::mask_and(m01, m23)) {
                            tanh_med_core_f64(x0, ax0).store_chunk(&mut dc4[0]);
                            tanh_med_core_f64(x1, ax1).store_chunk(&mut dc4[1]);
                            tanh_med_core_f64(x2, ax2).store_chunk(&mut dc4[2]);
                            tanh_med_core_f64(x3, ax3).store_chunk(&mut dc4[3]);
                        } else {
                            tanh_core_f64(x0).store_chunk(&mut dc4[0]);
                            tanh_core_f64(x1).store_chunk(&mut dc4[1]);
                            tanh_core_f64(x2).store_chunk(&mut dc4[2]);
                            tanh_core_f64(x3).store_chunk(&mut dc4[3]);
                        }
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            for (sc, dc) in src_tail.iter().zip(dst_tail) {
                tanh_core_f64(<$vec>::load_chunk(sc)).store_chunk(dc);
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::tanh_edge_f64(s);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn sqrt_f64(src: &[f64], dst: &mut [f64]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();

            let (src_tail, dst_tail) = if UNROLL_4_F64 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();

                for (sc4, dc4) in src4.iter().zip(dst4) {
                    <$vec>::load_chunk(&sc4[0]).sqrt().store_chunk(&mut dc4[0]);
                    <$vec>::load_chunk(&sc4[1]).sqrt().store_chunk(&mut dc4[1]);
                    <$vec>::load_chunk(&sc4[2]).sqrt().store_chunk(&mut dc4[2]);
                    <$vec>::load_chunk(&sc4[3]).sqrt().store_chunk(&mut dc4[3]);
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            for (sc, dc) in src_tail.iter().zip(dst_tail) {
                <$vec>::load_chunk(sc).sqrt().store_chunk(dc);
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = broomstick_core::Elementary::sqrt(s);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn recip_sqrt_f64(src: &[f64], dst: &mut [f64]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();

            let (src_tail, dst_tail) = if UNROLL_4_F64 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();

                for (sc4, dc4) in src4.iter().zip(dst4) {
                    recip_sqrt_core_f64(<$vec>::load_chunk(&sc4[0])).store_chunk(&mut dc4[0]);
                    recip_sqrt_core_f64(<$vec>::load_chunk(&sc4[1])).store_chunk(&mut dc4[1]);
                    recip_sqrt_core_f64(<$vec>::load_chunk(&sc4[2])).store_chunk(&mut dc4[2]);
                    recip_sqrt_core_f64(<$vec>::load_chunk(&sc4[3])).store_chunk(&mut dc4[3]);
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            for (sc, dc) in src_tail.iter().zip(dst_tail) {
                recip_sqrt_core_f64(<$vec>::load_chunk(sc)).store_chunk(dc);
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                let sq = broomstick_core::Elementary::sqrt(s);
                let r = 1.0 / sq;

                *d = if s > 0.0 && s < 1.0e300 {
                    let err_div = broomstick_core::Arithmetic::mul_add(-sq, r, 1.0);
                    let err_sq = broomstick_core::Arithmetic::mul_add(-sq, sq, s);
                    let corr = broomstick_core::Arithmetic::mul_add(-0.5 * r, err_sq * r, err_div);
                    broomstick_core::Arithmetic::mul_add(r, corr, r)
                } else {
                    r
                };
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn limexp_f64(src: &[f64], dst: &mut [f64], x_max: f64) {
            assert_eq!(src.len(), dst.len());

            if !x_max.is_finite() || x_max.abs() > EXP_LIMIT_F64 {
                limexp_edge_slice_f64(src, dst, x_max);
                return;
            }

            let em_dd = broomstick_core::compensated::DoubleDouble::from(x_max).exp();
            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let v_xmax = <$vec>::splat(x_max);
            let v_em_hi = <$vec>::splat(em_dd.rounded());
            let v_em_lo = <$vec>::splat(em_dd.lo());
            let lo = <$vec>::splat(-EXP_LIMIT_F64);
            let hi = <$vec>::splat(f64::MAX);

            let (src_tail, dst_tail) = if UNROLL_4_F64 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let e0 = <$vec>::mask_and(x0.cmpge(lo), x0.cmple(v_xmax));
                        let e1 = <$vec>::mask_and(x1.cmpge(lo), x1.cmple(v_xmax));
                        let e2 = <$vec>::mask_and(x2.cmpge(lo), x2.cmple(v_xmax));
                        let e3 = <$vec>::mask_and(x3.cmpge(lo), x3.cmple(v_xmax));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(
                            <$vec>::mask_and(e0, e1),
                            <$vec>::mask_and(e2, e3),
                        )) {
                            break;
                        }

                        let dc4 = &mut dst4[idx];
                        exp_core_f64(x0).store_chunk(&mut dc4[0]);
                        exp_core_f64(x1).store_chunk(&mut dc4[1]);
                        exp_core_f64(x2).store_chunk(&mut dc4[2]);
                        exp_core_f64(x3).store_chunk(&mut dc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        let sc4 = &src4[idx];
                        let dc4 = &mut dst4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let f0 = <$vec>::mask_and(x0.cmpge(lo), x0.cmple(hi));
                        let f1 = <$vec>::mask_and(x1.cmpge(lo), x1.cmple(hi));
                        let f2 = <$vec>::mask_and(x2.cmpge(lo), x2.cmple(hi));
                        let f3 = <$vec>::mask_and(x3.cmpge(lo), x3.cmple(hi));

                        if <$vec>::mask_all_true(<$vec>::mask_and(
                            <$vec>::mask_and(f0, f1),
                            <$vec>::mask_and(f2, f3),
                        )) {
                            limexp_mixed_f64(x0, v_xmax, v_em_hi, v_em_lo)
                                .store_chunk(&mut dc4[0]);
                            limexp_mixed_f64(x1, v_xmax, v_em_hi, v_em_lo)
                                .store_chunk(&mut dc4[1]);
                            limexp_mixed_f64(x2, v_xmax, v_em_hi, v_em_lo)
                                .store_chunk(&mut dc4[2]);
                            limexp_mixed_f64(x3, v_xmax, v_em_hi, v_em_lo)
                                .store_chunk(&mut dc4[3]);
                        } else {
                            limexp_edge_slice_f64(
                                sc4.as_flattened(),
                                dc4.as_flattened_mut(),
                                x_max,
                            );
                        }

                        idx += 1;
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);
                    let fast = <$vec>::mask_and(x.cmpge(lo), x.cmple(hi));

                    if !<$vec>::mask_all_true(fast) {
                        break;
                    }

                    limexp_mixed_f64(x, v_xmax, v_em_hi, v_em_lo).store_chunk(&mut dst_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    limexp_edge_slice_f64(&src_tail[t_idx], &mut dst_tail[t_idx], x_max);
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                limexp_edge_slice_f64(src_rem, dst_rem, x_max);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn softplus_f64(src: &[f64], dst: &mut [f64]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F64);

            let (src_tail, dst_tail) = if UNROLL_4_F64 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let ax0 = x0.abs();
                        let ax1 = x1.abs();
                        let ax2 = x2.abs();
                        let ax3 = x3.abs();

                        let f01 = <$vec>::mask_and(ax0.cmple(limit), ax1.cmple(limit));
                        let f23 = <$vec>::mask_and(ax2.cmple(limit), ax3.cmple(limit));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(f01, f23)) {
                            break;
                        }

                        let dc4 = &mut dst4[idx];
                        softplus_core_f64(x0, ax0).store_chunk(&mut dc4[0]);
                        softplus_core_f64(x1, ax1).store_chunk(&mut dc4[1]);
                        softplus_core_f64(x2, ax2).store_chunk(&mut dc4[2]);
                        softplus_core_f64(x3, ax3).store_chunk(&mut dc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        softplus_edge_slice_f64(
                            src4[idx].as_flattened(),
                            dst4[idx].as_flattened_mut(),
                        );
                        idx += 1;
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);
                    let ax = x.abs();

                    if !<$vec>::mask_all_true(ax.cmple(limit)) {
                        break;
                    }

                    softplus_core_f64(x, ax).store_chunk(&mut dst_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    softplus_edge_slice_f64(&src_tail[t_idx], &mut dst_tail[t_idx]);
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                softplus_edge_slice_f64(src_rem, dst_rem);
            }
        }
    };
}

macro_rules! impl_elem_f32_kernels {
    ($vec:ty, $vis:vis $(, #[$tf:meta])?) => {
        const EXP_LIMIT_F32: f32 = 87.0;
        const LN2_HI_F32: f32 = f32::from_bits(0x3f31_7200);
        const LN2_LO_F32: f32 = f32::from_bits(0x35bf_be8e);
        const LN2_LO2_F32: f32 = f32::from_bits(0x2977_9abd);
        const LOG2_E_F32: f32 = core::f32::consts::LOG2_E;
        const PIO2_1_F32: f32 = f32::from_bits(0x3fc9_0800);
        const PIO2_2_F32: f32 = f32::from_bits(0x397b_5000);
        const PIO2_3_F32: f32 = f32::from_bits(0x3288_85a3);
        const FRAC_2_PI_F32: f32 = core::f32::consts::FRAC_2_PI;
        const TRIG_LIMIT_F32: f32 = 2_048.0;
        const UNROLL_4_F32: bool = <$vec>::LANES <= 4;

        $(#[$tf])?
        #[inline]
        fn exp_m1_poly_f32(r: $vec) -> $vec {
            let r2 = r.mul(r);
            let r4 = r2.mul(r2);

            let p01 = r.fmadd(<$vec>::splat(1.0 / 6.0), <$vec>::splat(0.5));
            let p23 = r.fmadd(<$vec>::splat(1.0 / 120.0), <$vec>::splat(1.0 / 24.0));
            let p45 = r.fmadd(<$vec>::splat(1.0 / 5_040.0), <$vec>::splat(1.0 / 720.0));
            let p67 = r.fmadd(<$vec>::splat(1.0 / 362_880.0), <$vec>::splat(1.0 / 40_320.0));

            let q = r4.fmadd(r2.fmadd(p67, p45), r2.fmadd(p23, p01));

            r2.fmadd(q, r)
        }

        $(#[$tf])?
        #[inline]
        fn exp_core_f32(x: $vec) -> $vec {
            let k = x.mul(<$vec>::splat(LOG2_E_F32)).round_nearest();
            let nk = k.neg();
            let r = nk.fmadd(
                <$vec>::splat(LN2_LO2_F32),
                nk.fmadd(
                    <$vec>::splat(LN2_LO_F32),
                    nk.fmadd(<$vec>::splat(LN2_HI_F32), x),
                ),
            );
            let poly = <$vec>::splat(1.0).add(exp_m1_poly_f32(r));

            poly.mul(<$vec>::exp2_int(k))
        }

        $(#[$tf])?
        #[inline]
        fn expm1_core_f32(x: $vec, ax: $vec) -> $vec {
            let small_bound = <$vec>::splat(0.55);
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let neg_one = <$vec>::splat(-1.0);
            let k_lo = <$vec>::splat(-25.0);
            let k_hi = <$vec>::splat(25.0);

            let is_small = ax.cmple(small_bound);
            let k_raw = x.mul(<$vec>::splat(LOG2_E_F32)).round_nearest();
            let k = <$vec>::select(is_small, zero, k_raw);
            let nk = k.neg();
            let r_red = nk.fmadd(
                <$vec>::splat(LN2_LO2_F32),
                nk.fmadd(
                    <$vec>::splat(LN2_LO_F32),
                    nk.fmadd(<$vec>::splat(LN2_HI_F32), x),
                ),
            );
            let r = <$vec>::select(is_small, x, r_red);
            let p = exp_m1_poly_f32(r);
            let s = <$vec>::exp2_int(k);

            let mid = s.fmadd(p, s.sub(one));
            let hi = s.fmadd(p, s);
            let big = <$vec>::select(
                k.cmple(k_lo),
                neg_one,
                <$vec>::select(k.cmpge(k_hi), hi, mid),
            );

            <$vec>::select(x.cmpeq(zero), x, <$vec>::select(is_small, p, big))
        }

        $(#[$tf])?
        #[inline]
        fn ln_m_poly_f32(z: $vec) -> $vec {
            let z2 = z.mul(z);
            let p01 = z.fmadd(<$vec>::splat(1.0 / 5.0), <$vec>::splat(1.0 / 3.0));
            let p23 = z.fmadd(<$vec>::splat(1.0 / 9.0), <$vec>::splat(1.0 / 7.0));

            <$vec>::splat(2.0).mul(z).mul(z2.fmadd(p23, p01))
        }

        $(#[$tf])?
        #[inline]
        fn ln_core_f32(x: $vec) -> $vec {
            let (ef, m) = x.frexp_sqrt2();
            let f = m.sub(<$vec>::splat(1.0));
            let s = f.div(<$vec>::splat(2.0).add(f));
            let poly = ln_m_poly_f32(s.mul(s));
            let hfsq = <$vec>::splat(0.5).mul(f).mul(f);
            let corr = ef.fmadd(<$vec>::splat(LN2_LO_F32), s.mul(hfsq.add(poly)));

            ef.fmadd(<$vec>::splat(LN2_HI_F32), f.sub(hfsq.sub(corr)))
        }

        $(#[$tf])?
        #[inline]
        fn ln_1p_core_f32(x: $vec) -> $vec {
            let ax = x.abs();
            let is_small = ax.cmple(<$vec>::splat(0.29));
            let one = <$vec>::splat(1.0);
            let zero = <$vec>::splat(0.0);

            if <$vec>::mask_all_true(is_small) {
                let s = x.div(<$vec>::splat(2.0).add(x));
                let poly = ln_m_poly_f32(s.mul(s));
                let hfsq = <$vec>::splat(0.5).mul(x).mul(x);
                let corr = s.mul(hfsq.add(poly));
                let res = x.sub(hfsq.sub(corr));

                return <$vec>::select(x.cmpeq(zero), x, res);
            }

            let u_raw = one.add(x);
            let u = <$vec>::select(is_small, one, u_raw);
            let (ef_gen, m_gen) = u.frexp_sqrt2();
            let ef = <$vec>::select(is_small, zero, ef_gen);
            let f = <$vec>::select(is_small, x, m_gen.sub(one));

            let big = ax.cmpge(one);
            let c = <$vec>::select(big, x.sub(u_raw).add(one), one.sub(u_raw).add(x));
            let c_over_u = <$vec>::select(is_small, zero, c.div(u));

            let s = f.div(<$vec>::splat(2.0).add(f));
            let poly = ln_m_poly_f32(s.mul(s));
            let hfsq = <$vec>::splat(0.5).mul(f).mul(f);
            let corr = ef
                .fmadd(<$vec>::splat(LN2_LO_F32), s.mul(hfsq.add(poly)))
                .add(c_over_u);

            let res = ef.fmadd(<$vec>::splat(LN2_HI_F32), f.sub(hfsq.sub(corr)));

            <$vec>::select(x.cmpeq(zero), x, res)
        }

        $(#[$tf])?
        #[inline]
        fn sin_cos_core_f32(x: $vec) -> ($vec, $vec) {
            let zero = <$vec>::splat(0.0);
            let k = x.mul(<$vec>::splat(FRAC_2_PI_F32)).round_nearest();
            let nk = k.neg();
            let r_red = nk.fmadd(
                <$vec>::splat(PIO2_3_F32),
                nk.fmadd(
                    <$vec>::splat(PIO2_2_F32),
                    nk.fmadd(<$vec>::splat(PIO2_1_F32), x),
                ),
            );
            let r = <$vec>::select(k.cmpeq(zero), x, r_red);

            let r2 = r.mul(r);
            let r4 = r2.mul(r2);

            let s01 = r2.fmadd(<$vec>::splat(1.0 / 120.0), <$vec>::splat(-1.0 / 6.0));
            let s23 = r2.fmadd(
                <$vec>::splat(1.0 / 362_880.0),
                <$vec>::splat(-1.0 / 5_040.0),
            );
            let s = r.mul(r2).fmadd(r4.fmadd(s23, s01), r);

            let c01 = r2.fmadd(<$vec>::splat(-1.0 / 720.0), <$vec>::splat(1.0 / 24.0));
            let c2 = <$vec>::splat(1.0 / 40_320.0);
            let c = r4.fmadd(
                r4.fmadd(c2, c01),
                r2.fmadd(<$vec>::splat(-0.5), <$vec>::splat(1.0)),
            );

            let (sin_raw, cos_v) = <$vec>::sin_cos_quadrant(k, s, c);
            let sin_v = <$vec>::select(x.cmpeq(zero), x, sin_raw);

            (sin_v, cos_v)
        }

        $(#[$tf])?
        #[inline]
        fn tanh_small_mag_f32(axs: $vec) -> $vec {
            let one = <$vec>::splat(1.0);
            let z = axs.mul(axs);
            let p = z.fmadd(<$vec>::splat(-2.0 / 135.0), <$vec>::splat(-1.0 / 3.0));
            let q = z.fmadd(
                z.fmadd(<$vec>::splat(1.0 / 63.0), <$vec>::splat(4.0 / 9.0)),
                one,
            );

            axs.mul(z).fmadd(p.div(q), axs)
        }

        $(#[$tf])?
        #[inline]
        fn tanh_med_core_f32(x: $vec, ax: $vec) -> $vec {
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let two = <$vec>::splat(2.0);
            let sat_bound = <$vec>::splat(10.0);
            let is_sat = ax.cmpge(sat_bound);

            let u = <$vec>::select(is_sat, zero, two.mul(ax));
            let e = exp_core_f32(u);
            let med_mag = one.sub(two.div(e.add(one)));
            let mag = <$vec>::select(is_sat, one, med_mag);

            mag.copysign(x)
        }

        $(#[$tf])?
        #[inline]
        fn tanh_core_f32(x: $vec) -> $vec {
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let two = <$vec>::splat(2.0);
            let small_bound = <$vec>::splat(0.6);
            let sat_bound = <$vec>::splat(10.0);

            let ax = x.abs();
            let is_small = ax.cmple(small_bound);

            if <$vec>::mask_all_true(is_small) {
                return tanh_small_mag_f32(ax).copysign(x);
            }

            if <$vec>::mask_all_true(ax.cmpgt(small_bound)) {
                return tanh_med_core_f32(x, ax);
            }

            let is_sat = ax.cmpge(sat_bound);
            let axs = <$vec>::select(is_small, ax, zero);
            let small_mag = tanh_small_mag_f32(axs);

            let u = <$vec>::select(is_sat, zero, two.mul(ax));
            let e = exp_core_f32(u);
            let med_mag = one.sub(two.div(e.add(one)));

            let mag = <$vec>::select(is_small, small_mag, <$vec>::select(is_sat, one, med_mag));
            let signed = mag.copysign(x);

            <$vec>::select(x.cmpeq(x), signed, x)
        }

        $(#[$tf])?
        #[inline]
        fn recip_sqrt_core_f32(x: $vec) -> $vec {
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let neg_half = <$vec>::splat(-0.5);
            let hi = <$vec>::splat(1.0e37);

            let s = x.sqrt();
            let r = one.div(s);
            let ns = s.neg();
            let err_div = ns.fmadd(r, one);
            let err_sq = ns.fmadd(s, x);
            let corr = neg_half.mul(r).fmadd(err_sq.mul(r), err_div);
            let refined = r.fmadd(corr, r);
            let refinable = <$vec>::mask_and(x.cmpgt(zero), x.cmplt(hi));

            <$vec>::select(refinable, refined, r)
        }

        $(#[$tf])?
        #[inline]
        fn limexp_mixed_f32(x: $vec, v_xmax: $vec, v_em: $vec) -> $vec {
            let zero = <$vec>::splat(0.0);
            let half = <$vec>::splat(0.5);
            let one = <$vec>::splat(1.0);

            let in_exp = x.cmple(v_xmax);

            if <$vec>::mask_all_true(in_exp) {
                return exp_core_f32(x);
            }

            let x_exp = <$vec>::select(in_exp, x, zero);
            let exp_val = exp_core_f32(x_exp);
            let d = <$vec>::select(in_exp, zero, x.sub(v_xmax));
            let frac = d.div(one.add(d));
            let tail = v_em.mul(half.mul(d).fmadd(frac, one.add(d)));

            <$vec>::select(in_exp, exp_val, tail)
        }

        $(#[$tf])?
        #[inline]
        fn softplus_core_f32(x: $vec, ax: $vec) -> $vec {
            let zero = <$vec>::splat(0.0);
            let e = exp_core_f32(ax.neg());
            let ln_term = ln_1p_core_f32(e);
            let max_x_0 = <$vec>::select(x.cmpgt(zero), x, zero);

            max_x_0.add(ln_term)
        }

        #[cold]
        #[inline(never)]
        fn exp_edge_slice_f32(src: &[f32], dst: &mut [f32]) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::exp_edge_f32(s);
            }
        }

        #[cold]
        #[inline(never)]
        fn expm1_edge_slice_f32(src: &[f32], dst: &mut [f32]) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::expm1_edge_f32(s);
            }
        }

        #[cold]
        #[inline(never)]
        fn ln_edge_slice_f32(src: &[f32], dst: &mut [f32]) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::ln_edge_f32(s);
            }
        }

        #[cold]
        #[inline(never)]
        fn ln_1p_edge_slice_f32(src: &[f32], dst: &mut [f32]) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::ln_1p_edge_f32(s);
            }
        }

        #[cold]
        #[inline(never)]
        fn sin_cos_edge_slice_f32(src: &[f32], sin_dst: &mut [f32], cos_dst: &mut [f32]) {
            for ((&s, sd), cd) in src.iter().zip(sin_dst).zip(cos_dst) {
                let (sv, cv) = crate::elem::scalar::sin_cos_edge_f32(s);
                *sd = sv;
                *cd = cv;
            }
        }

        #[cold]
        #[inline(never)]
        fn limexp_edge_slice_f32(src: &[f32], dst: &mut [f32], x_max: f32) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::limexp_edge_f32(s, x_max);
            }
        }

        #[cold]
        #[inline(never)]
        fn softplus_edge_slice_f32(src: &[f32], dst: &mut [f32]) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::softplus_edge_f32(s);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn exp_f32(src: &[f32], dst: &mut [f32]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F32);

            let (src_tail, dst_tail) = if UNROLL_4_F32 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let f01 = <$vec>::mask_and(x0.abs().cmple(limit), x1.abs().cmple(limit));
                        let f23 = <$vec>::mask_and(x2.abs().cmple(limit), x3.abs().cmple(limit));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(f01, f23)) {
                            break;
                        }

                        let dc4 = &mut dst4[idx];
                        exp_core_f32(x0).store_chunk(&mut dc4[0]);
                        exp_core_f32(x1).store_chunk(&mut dc4[1]);
                        exp_core_f32(x2).store_chunk(&mut dc4[2]);
                        exp_core_f32(x3).store_chunk(&mut dc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        exp_edge_slice_f32(src4[idx].as_flattened(), dst4[idx].as_flattened_mut());
                        idx += 1;
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);

                    if !<$vec>::mask_all_true(x.abs().cmple(limit)) {
                        break;
                    }

                    exp_core_f32(x).store_chunk(&mut dst_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    exp_edge_slice_f32(&src_tail[t_idx], &mut dst_tail[t_idx]);
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                exp_edge_slice_f32(src_rem, dst_rem);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn expm1_f32(src: &[f32], dst: &mut [f32]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F32);

            let (src_tail, dst_tail) = if UNROLL_4_F32 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let ax0 = x0.abs();
                        let ax1 = x1.abs();
                        let ax2 = x2.abs();
                        let ax3 = x3.abs();

                        let f01 = <$vec>::mask_and(ax0.cmple(limit), ax1.cmple(limit));
                        let f23 = <$vec>::mask_and(ax2.cmple(limit), ax3.cmple(limit));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(f01, f23)) {
                            break;
                        }

                        let dc4 = &mut dst4[idx];
                        expm1_core_f32(x0, ax0).store_chunk(&mut dc4[0]);
                        expm1_core_f32(x1, ax1).store_chunk(&mut dc4[1]);
                        expm1_core_f32(x2, ax2).store_chunk(&mut dc4[2]);
                        expm1_core_f32(x3, ax3).store_chunk(&mut dc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        expm1_edge_slice_f32(
                            src4[idx].as_flattened(),
                            dst4[idx].as_flattened_mut(),
                        );
                        idx += 1;
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);
                    let ax = x.abs();

                    if !<$vec>::mask_all_true(ax.cmple(limit)) {
                        break;
                    }

                    expm1_core_f32(x, ax).store_chunk(&mut dst_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    expm1_edge_slice_f32(&src_tail[t_idx], &mut dst_tail[t_idx]);
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                expm1_edge_slice_f32(src_rem, dst_rem);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn ln_f32(src: &[f32], dst: &mut [f32]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let lo = <$vec>::splat(f32::MIN_POSITIVE);
            let hi = <$vec>::splat(f32::MAX);

            let (src_tail, dst_tail) = if UNROLL_4_F32 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let f0 = <$vec>::mask_and(x0.cmpge(lo), x0.cmple(hi));
                        let f1 = <$vec>::mask_and(x1.cmpge(lo), x1.cmple(hi));
                        let f2 = <$vec>::mask_and(x2.cmpge(lo), x2.cmple(hi));
                        let f3 = <$vec>::mask_and(x3.cmpge(lo), x3.cmple(hi));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(
                            <$vec>::mask_and(f0, f1),
                            <$vec>::mask_and(f2, f3),
                        )) {
                            break;
                        }

                        let dc4 = &mut dst4[idx];
                        ln_core_f32(x0).store_chunk(&mut dc4[0]);
                        ln_core_f32(x1).store_chunk(&mut dc4[1]);
                        ln_core_f32(x2).store_chunk(&mut dc4[2]);
                        ln_core_f32(x3).store_chunk(&mut dc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        ln_edge_slice_f32(src4[idx].as_flattened(), dst4[idx].as_flattened_mut());
                        idx += 1;
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);
                    let fast = <$vec>::mask_and(x.cmpge(lo), x.cmple(hi));

                    if !<$vec>::mask_all_true(fast) {
                        break;
                    }

                    ln_core_f32(x).store_chunk(&mut dst_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    ln_edge_slice_f32(&src_tail[t_idx], &mut dst_tail[t_idx]);
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                ln_edge_slice_f32(src_rem, dst_rem);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn ln_1p_f32(src: &[f32], dst: &mut [f32]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let lo = <$vec>::splat(-1.0);
            let hi = <$vec>::splat(1.0e37);

            let (src_tail, dst_tail) = if UNROLL_4_F32 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let f0 = <$vec>::mask_and(x0.cmpgt(lo), x0.cmple(hi));
                        let f1 = <$vec>::mask_and(x1.cmpgt(lo), x1.cmple(hi));
                        let f2 = <$vec>::mask_and(x2.cmpgt(lo), x2.cmple(hi));
                        let f3 = <$vec>::mask_and(x3.cmpgt(lo), x3.cmple(hi));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(
                            <$vec>::mask_and(f0, f1),
                            <$vec>::mask_and(f2, f3),
                        )) {
                            break;
                        }

                        let dc4 = &mut dst4[idx];
                        ln_1p_core_f32(x0).store_chunk(&mut dc4[0]);
                        ln_1p_core_f32(x1).store_chunk(&mut dc4[1]);
                        ln_1p_core_f32(x2).store_chunk(&mut dc4[2]);
                        ln_1p_core_f32(x3).store_chunk(&mut dc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        ln_1p_edge_slice_f32(
                            src4[idx].as_flattened(),
                            dst4[idx].as_flattened_mut(),
                        );
                        idx += 1;
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);
                    let fast = <$vec>::mask_and(x.cmpgt(lo), x.cmple(hi));

                    if !<$vec>::mask_all_true(fast) {
                        break;
                    }

                    ln_1p_core_f32(x).store_chunk(&mut dst_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    ln_1p_edge_slice_f32(&src_tail[t_idx], &mut dst_tail[t_idx]);
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                ln_1p_edge_slice_f32(src_rem, dst_rem);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn sin_cos_f32(src: &[f32], sin_dst: &mut [f32], cos_dst: &mut [f32]) {
            assert_eq!(src.len(), sin_dst.len());
            assert_eq!(src.len(), cos_dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (sin_chunks, sin_rem) = sin_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let (cos_chunks, cos_rem) = cos_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(TRIG_LIMIT_F32);

            let (src_tail, sin_tail, cos_tail) = if UNROLL_4_F32 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (sin4, sint) = sin_chunks.as_chunks_mut::<4>();
                let (cos4, cost) = cos_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let f01 = <$vec>::mask_and(x0.abs().cmple(limit), x1.abs().cmple(limit));
                        let f23 = <$vec>::mask_and(x2.abs().cmple(limit), x3.abs().cmple(limit));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(f01, f23)) {
                            break;
                        }

                        let sdc4 = &mut sin4[idx];
                        let cdc4 = &mut cos4[idx];

                        let (s0, c0) = sin_cos_core_f32(x0);
                        s0.store_chunk(&mut sdc4[0]);
                        c0.store_chunk(&mut cdc4[0]);

                        let (s1, c1) = sin_cos_core_f32(x1);
                        s1.store_chunk(&mut sdc4[1]);
                        c1.store_chunk(&mut cdc4[1]);

                        let (s2, c2) = sin_cos_core_f32(x2);
                        s2.store_chunk(&mut sdc4[2]);
                        c2.store_chunk(&mut cdc4[2]);

                        let (s3, c3) = sin_cos_core_f32(x3);
                        s3.store_chunk(&mut sdc4[3]);
                        c3.store_chunk(&mut cdc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        sin_cos_edge_slice_f32(
                            src4[idx].as_flattened(),
                            sin4[idx].as_flattened_mut(),
                            cos4[idx].as_flattened_mut(),
                        );
                        idx += 1;
                    }
                }

                (st, sint, cost)
            } else {
                (src_chunks, sin_chunks, cos_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);

                    if !<$vec>::mask_all_true(x.abs().cmple(limit)) {
                        break;
                    }

                    let (sin_v, cos_v) = sin_cos_core_f32(x);
                    sin_v.store_chunk(&mut sin_tail[t_idx]);
                    cos_v.store_chunk(&mut cos_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    sin_cos_edge_slice_f32(
                        &src_tail[t_idx],
                        &mut sin_tail[t_idx],
                        &mut cos_tail[t_idx],
                    );
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                sin_cos_edge_slice_f32(src_rem, sin_rem, cos_rem);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn tanh_f32(src: &[f32], dst: &mut [f32]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let small_bound = <$vec>::splat(0.6);

            let (src_tail, dst_tail) = if UNROLL_4_F32 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();

                for (sc4, dc4) in src4.iter().zip(dst4) {
                    let x0 = <$vec>::load_chunk(&sc4[0]);
                    let x1 = <$vec>::load_chunk(&sc4[1]);
                    let x2 = <$vec>::load_chunk(&sc4[2]);
                    let x3 = <$vec>::load_chunk(&sc4[3]);

                    let ax0 = x0.abs();
                    let ax1 = x1.abs();
                    let ax2 = x2.abs();
                    let ax3 = x3.abs();

                    let s01 = <$vec>::mask_and(ax0.cmple(small_bound), ax1.cmple(small_bound));
                    let s23 = <$vec>::mask_and(ax2.cmple(small_bound), ax3.cmple(small_bound));

                    if <$vec>::mask_all_true(<$vec>::mask_and(s01, s23)) {
                        tanh_small_mag_f32(ax0).copysign(x0).store_chunk(&mut dc4[0]);
                        tanh_small_mag_f32(ax1).copysign(x1).store_chunk(&mut dc4[1]);
                        tanh_small_mag_f32(ax2).copysign(x2).store_chunk(&mut dc4[2]);
                        tanh_small_mag_f32(ax3).copysign(x3).store_chunk(&mut dc4[3]);
                    } else {
                        let m01 = <$vec>::mask_and(ax0.cmpgt(small_bound), ax1.cmpgt(small_bound));
                        let m23 = <$vec>::mask_and(ax2.cmpgt(small_bound), ax3.cmpgt(small_bound));

                        if <$vec>::mask_all_true(<$vec>::mask_and(m01, m23)) {
                            tanh_med_core_f32(x0, ax0).store_chunk(&mut dc4[0]);
                            tanh_med_core_f32(x1, ax1).store_chunk(&mut dc4[1]);
                            tanh_med_core_f32(x2, ax2).store_chunk(&mut dc4[2]);
                            tanh_med_core_f32(x3, ax3).store_chunk(&mut dc4[3]);
                        } else {
                            tanh_core_f32(x0).store_chunk(&mut dc4[0]);
                            tanh_core_f32(x1).store_chunk(&mut dc4[1]);
                            tanh_core_f32(x2).store_chunk(&mut dc4[2]);
                            tanh_core_f32(x3).store_chunk(&mut dc4[3]);
                        }
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            for (sc, dc) in src_tail.iter().zip(dst_tail) {
                tanh_core_f32(<$vec>::load_chunk(sc)).store_chunk(dc);
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::tanh_edge_f32(s);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn sqrt_f32(src: &[f32], dst: &mut [f32]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();

            let (src_tail, dst_tail) = if UNROLL_4_F32 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();

                for (sc4, dc4) in src4.iter().zip(dst4) {
                    <$vec>::load_chunk(&sc4[0]).sqrt().store_chunk(&mut dc4[0]);
                    <$vec>::load_chunk(&sc4[1]).sqrt().store_chunk(&mut dc4[1]);
                    <$vec>::load_chunk(&sc4[2]).sqrt().store_chunk(&mut dc4[2]);
                    <$vec>::load_chunk(&sc4[3]).sqrt().store_chunk(&mut dc4[3]);
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            for (sc, dc) in src_tail.iter().zip(dst_tail) {
                <$vec>::load_chunk(sc).sqrt().store_chunk(dc);
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = broomstick_core::Elementary::sqrt(s);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn recip_sqrt_f32(src: &[f32], dst: &mut [f32]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();

            let (src_tail, dst_tail) = if UNROLL_4_F32 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();

                for (sc4, dc4) in src4.iter().zip(dst4) {
                    recip_sqrt_core_f32(<$vec>::load_chunk(&sc4[0])).store_chunk(&mut dc4[0]);
                    recip_sqrt_core_f32(<$vec>::load_chunk(&sc4[1])).store_chunk(&mut dc4[1]);
                    recip_sqrt_core_f32(<$vec>::load_chunk(&sc4[2])).store_chunk(&mut dc4[2]);
                    recip_sqrt_core_f32(<$vec>::load_chunk(&sc4[3])).store_chunk(&mut dc4[3]);
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            for (sc, dc) in src_tail.iter().zip(dst_tail) {
                recip_sqrt_core_f32(<$vec>::load_chunk(sc)).store_chunk(dc);
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                let sq = broomstick_core::Elementary::sqrt(s);
                let r = 1.0 / sq;

                *d = if s > 0.0 && s < 1.0e37 {
                    let err_div = broomstick_core::Arithmetic::mul_add(-sq, r, 1.0);
                    let err_sq = broomstick_core::Arithmetic::mul_add(-sq, sq, s);
                    let corr = broomstick_core::Arithmetic::mul_add(-0.5 * r, err_sq * r, err_div);
                    broomstick_core::Arithmetic::mul_add(r, corr, r)
                } else {
                    r
                };
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn limexp_f32(src: &[f32], dst: &mut [f32], x_max: f32) {
            assert_eq!(src.len(), dst.len());

            if !x_max.is_finite() || x_max.abs() > EXP_LIMIT_F32 {
                limexp_edge_slice_f32(src, dst, x_max);
                return;
            }

            let exp_xmax = crate::elem::scalar::exp_edge_f32(x_max);
            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let v_xmax = <$vec>::splat(x_max);
            let v_em = <$vec>::splat(exp_xmax);
            let lo = <$vec>::splat(-EXP_LIMIT_F32);
            let hi = <$vec>::splat(f32::MAX);

            let (src_tail, dst_tail) = if UNROLL_4_F32 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let e0 = <$vec>::mask_and(x0.cmpge(lo), x0.cmple(v_xmax));
                        let e1 = <$vec>::mask_and(x1.cmpge(lo), x1.cmple(v_xmax));
                        let e2 = <$vec>::mask_and(x2.cmpge(lo), x2.cmple(v_xmax));
                        let e3 = <$vec>::mask_and(x3.cmpge(lo), x3.cmple(v_xmax));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(
                            <$vec>::mask_and(e0, e1),
                            <$vec>::mask_and(e2, e3),
                        )) {
                            break;
                        }

                        let dc4 = &mut dst4[idx];
                        exp_core_f32(x0).store_chunk(&mut dc4[0]);
                        exp_core_f32(x1).store_chunk(&mut dc4[1]);
                        exp_core_f32(x2).store_chunk(&mut dc4[2]);
                        exp_core_f32(x3).store_chunk(&mut dc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        let sc4 = &src4[idx];
                        let dc4 = &mut dst4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let f0 = <$vec>::mask_and(x0.cmpge(lo), x0.cmple(hi));
                        let f1 = <$vec>::mask_and(x1.cmpge(lo), x1.cmple(hi));
                        let f2 = <$vec>::mask_and(x2.cmpge(lo), x2.cmple(hi));
                        let f3 = <$vec>::mask_and(x3.cmpge(lo), x3.cmple(hi));

                        if <$vec>::mask_all_true(<$vec>::mask_and(
                            <$vec>::mask_and(f0, f1),
                            <$vec>::mask_and(f2, f3),
                        )) {
                            limexp_mixed_f32(x0, v_xmax, v_em).store_chunk(&mut dc4[0]);
                            limexp_mixed_f32(x1, v_xmax, v_em).store_chunk(&mut dc4[1]);
                            limexp_mixed_f32(x2, v_xmax, v_em).store_chunk(&mut dc4[2]);
                            limexp_mixed_f32(x3, v_xmax, v_em).store_chunk(&mut dc4[3]);
                        } else {
                            limexp_edge_slice_f32(
                                sc4.as_flattened(),
                                dc4.as_flattened_mut(),
                                x_max,
                            );
                        }

                        idx += 1;
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);
                    let fast = <$vec>::mask_and(x.cmpge(lo), x.cmple(hi));

                    if !<$vec>::mask_all_true(fast) {
                        break;
                    }

                    limexp_mixed_f32(x, v_xmax, v_em).store_chunk(&mut dst_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    limexp_edge_slice_f32(&src_tail[t_idx], &mut dst_tail[t_idx], x_max);
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                limexp_edge_slice_f32(src_rem, dst_rem, x_max);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn softplus_f32(src: &[f32], dst: &mut [f32]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F32);

            let (src_tail, dst_tail) = if UNROLL_4_F32 {
                let (src4, st) = src_chunks.as_chunks::<4>();
                let (dst4, dt) = dst_chunks.as_chunks_mut::<4>();
                let mut idx = 0;

                while idx < src4.len() {
                    while idx < src4.len() {
                        let sc4 = &src4[idx];
                        let x0 = <$vec>::load_chunk(&sc4[0]);
                        let x1 = <$vec>::load_chunk(&sc4[1]);
                        let x2 = <$vec>::load_chunk(&sc4[2]);
                        let x3 = <$vec>::load_chunk(&sc4[3]);

                        let ax0 = x0.abs();
                        let ax1 = x1.abs();
                        let ax2 = x2.abs();
                        let ax3 = x3.abs();

                        let f01 = <$vec>::mask_and(ax0.cmple(limit), ax1.cmple(limit));
                        let f23 = <$vec>::mask_and(ax2.cmple(limit), ax3.cmple(limit));

                        if !<$vec>::mask_all_true(<$vec>::mask_and(f01, f23)) {
                            break;
                        }

                        let dc4 = &mut dst4[idx];
                        softplus_core_f32(x0, ax0).store_chunk(&mut dc4[0]);
                        softplus_core_f32(x1, ax1).store_chunk(&mut dc4[1]);
                        softplus_core_f32(x2, ax2).store_chunk(&mut dc4[2]);
                        softplus_core_f32(x3, ax3).store_chunk(&mut dc4[3]);
                        idx += 1;
                    }

                    if idx < src4.len() {
                        softplus_edge_slice_f32(
                            src4[idx].as_flattened(),
                            dst4[idx].as_flattened_mut(),
                        );
                        idx += 1;
                    }
                }

                (st, dt)
            } else {
                (src_chunks, dst_chunks)
            };

            let mut t_idx = 0;

            while t_idx < src_tail.len() {
                while t_idx < src_tail.len() {
                    let x = <$vec>::load_chunk(&src_tail[t_idx]);
                    let ax = x.abs();

                    if !<$vec>::mask_all_true(ax.cmple(limit)) {
                        break;
                    }

                    softplus_core_f32(x, ax).store_chunk(&mut dst_tail[t_idx]);
                    t_idx += 1;
                }

                if t_idx < src_tail.len() {
                    softplus_edge_slice_f32(&src_tail[t_idx], &mut dst_tail[t_idx]);
                    t_idx += 1;
                }
            }

            if !src_rem.is_empty() {
                softplus_edge_slice_f32(src_rem, dst_rem);
            }
        }
    };
}
