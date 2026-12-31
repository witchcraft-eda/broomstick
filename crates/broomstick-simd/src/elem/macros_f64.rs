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

        // ====================================================================
        // BS29 Register-Fused Transcendentals & Vectorized Special Kernels
        // ====================================================================

        $(#[$tf])?
        #[inline]
        fn exp_expm1_core_f64(x: $vec, ax: $vec) -> ($vec, $vec) {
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

            let exp_val = one.add(p).mul(s);
            let mid = s.fmadd(p, s.sub(one));
            let hi = s.fmadd(p, s);
            let big = <$vec>::select(
                k.cmple(k_lo),
                neg_one,
                <$vec>::select(k.cmpge(k_hi), hi, mid),
            );
            let expm1_val = <$vec>::select(x.cmpeq(zero), x, <$vec>::select(is_small, p, big));

            (exp_val, expm1_val)
        }

        $(#[$tf])?
        #[inline]
        fn softplus_sigmoid_core_f64(x: $vec, ax: $vec) -> ($vec, $vec) {
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);

            let neg_ax = ax.neg();
            let k = neg_ax.mul(<$vec>::splat(LOG2_E_F64)).round_nearest();
            let nk = k.neg();
            let r = nk.fmadd(
                <$vec>::splat(LN2_LO_F64),
                nk.fmadd(<$vec>::splat(LN2_HI_F64), neg_ax),
            );
            let p = exp_m1_poly_f64(r);
            let poly = one.add(p);
            let poly_err = one.sub(poly).add(p);
            let scale = <$vec>::exp2_int(k);
            let e_hi = poly.mul(scale);
            let e_lo = poly_err.mul(scale);

            let ln_term = ln_1p_core_f64(e_hi);
            let pos = x.cmpge(zero);
            let sp = <$vec>::select(pos, x, zero).add(ln_term);

            let d_hi = one.add(e_hi);
            let d_lo = one.sub(d_hi).add(e_hi).add(e_lo);
            let num_hi = <$vec>::select(pos, one, e_hi);
            let num_lo = <$vec>::select(pos, zero, e_lo);
            let q = num_hi.div(d_hi);
            let nq = q.neg();
            let rem = nq.fmadd(d_hi, num_hi).add(nq.fmadd(d_lo, num_lo));
            let sig = q.add(rem.div(d_hi));

            (sp, sig)
        }

        $(#[$tf])?
        #[inline]
        fn tanh_sech2_core_f64(x: $vec, ax: $vec) -> ($vec, $vec) {
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let two = <$vec>::splat(2.0);
            let four = <$vec>::splat(4.0);
            let small_bound = <$vec>::splat(0.6);
            let small_mask = ax.cmple(small_bound);

            if <$vec>::mask_all_true(small_mask) {
                let t = tanh_small_mag_f64(ax).copysign(x);
                let s2 = t.neg().fmadd(t, one);

                return (t, s2);
            }

            let u = <$vec>::select(small_mask, zero, two.mul(ax).neg());
            let k = u.mul(<$vec>::splat(LOG2_E_F64)).round_nearest();
            let nk = k.neg();
            let r = nk.fmadd(
                <$vec>::splat(LN2_LO_F64),
                nk.fmadd(<$vec>::splat(LN2_HI_F64), u),
            );
            let p = exp_m1_poly_f64(r);
            let poly = one.add(p);
            let poly_err = one.sub(poly).add(p);
            let scale = <$vec>::exp2_int(k);
            let e_hi = poly.mul(scale);
            let e_lo = poly_err.mul(scale);

            let d_hi = one.add(e_hi);
            let d_lo = one.sub(d_hi).add(e_hi).add(e_lo);

            let n_hi = one.sub(e_hi);
            let n_lo = one.sub(n_hi).sub(e_hi).sub(e_lo);
            let qt = n_hi.div(d_hi);
            let nqt = qt.neg();
            let rem_t = nqt.fmadd(d_hi, n_hi).add(nqt.fmadd(d_lo, n_lo));
            let t_big = qt.add(rem_t.div(d_hi)).copysign(x);

            let d2_hi = d_hi.mul(d_hi);
            let d2_lo = d_hi.fmadd(d_hi, d2_hi.neg()).add(two.mul(d_hi).mul(d_lo));
            let num_hi = four.mul(e_hi);
            let num_lo = four.mul(e_lo);
            let qs = num_hi.div(d2_hi);
            let nqs = qs.neg();
            let rem_s = nqs.fmadd(d2_hi, num_hi).add(nqs.fmadd(d2_lo, num_lo));
            let s2_big = qs.add(rem_s.div(d2_hi));

            if <$vec>::mask_all_true(ax.cmpgt(small_bound)) {
                return (t_big, s2_big);
            }

            let axs = <$vec>::select(small_mask, ax, zero);
            let t_small = tanh_small_mag_f64(axs).copysign(x);
            let s2_small = t_small.neg().fmadd(t_small, one);

            (
                <$vec>::select(small_mask, t_small, t_big),
                <$vec>::select(small_mask, s2_small, s2_big),
            )
        }

        $(#[$tf])?
        #[inline]
        $vis fn exp_expm1_f64(src: &[f64], exp_dst: &mut [f64], expm1_dst: &mut [f64]) {
            assert_eq!(src.len(), exp_dst.len());
            assert_eq!(src.len(), expm1_dst.len());

            let (sc, sr) = src.as_chunks::<{ <$vec>::LANES }>();
            let (ec, er) = exp_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let (mc, mr) = expm1_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F64);

            for ((s_chunk, e_chunk), m_chunk) in sc.iter().zip(ec).zip(mc) {
                let x = <$vec>::load_chunk(s_chunk);
                let ax = x.abs();

                if <$vec>::mask_all_true(ax.cmple(limit)) {
                    let (ev, mv) = exp_expm1_core_f64(x, ax);
                    ev.store_chunk(e_chunk);
                    mv.store_chunk(m_chunk);
                } else {
                    for i in 0..<$vec>::LANES {
                        let (ev, mv) = crate::elem::scalar::exp_expm1_edge_f64(s_chunk[i]);
                        e_chunk[i] = ev;
                        m_chunk[i] = mv;
                    }
                }
            }

            for ((&s, e), m) in sr.iter().zip(er).zip(mr) {
                let (ev, mv) = crate::elem::scalar::exp_expm1_edge_f64(s);
                *e = ev;
                *m = mv;
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn softplus_sigmoid_f64(
            src: &[f64],
            softplus_dst: &mut [f64],
            sigmoid_dst: &mut [f64],
        ) {
            assert_eq!(src.len(), softplus_dst.len());
            assert_eq!(src.len(), sigmoid_dst.len());

            let (sc, sr) = src.as_chunks::<{ <$vec>::LANES }>();
            let (pc, pr) = softplus_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let (gc, gr) = sigmoid_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F64);

            for ((s_chunk, p_chunk), g_chunk) in sc.iter().zip(pc).zip(gc) {
                let x = <$vec>::load_chunk(s_chunk);
                let ax = x.abs();

                if <$vec>::mask_all_true(ax.cmple(limit)) {
                    let (pv, gv) = softplus_sigmoid_core_f64(x, ax);
                    pv.store_chunk(p_chunk);
                    gv.store_chunk(g_chunk);
                } else {
                    for i in 0..<$vec>::LANES {
                        p_chunk[i] = crate::elem::scalar::softplus_edge_f64(s_chunk[i]);
                        g_chunk[i] = crate::elem::scalar::sigmoid_edge_f64(s_chunk[i]);
                    }
                }
            }

            for ((&s, p), g) in sr.iter().zip(pr).zip(gr) {
                *p = crate::elem::scalar::softplus_edge_f64(s);
                *g = crate::elem::scalar::sigmoid_edge_f64(s);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn tanh_sech2_f64(src: &[f64], tanh_dst: &mut [f64], sech2_dst: &mut [f64]) {
            assert_eq!(src.len(), tanh_dst.len());
            assert_eq!(src.len(), sech2_dst.len());

            let (sc, sr) = src.as_chunks::<{ <$vec>::LANES }>();
            let (tc, tr) = tanh_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let (dc, dr) = sech2_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(350.0);

            for ((s_chunk, t_chunk), d_chunk) in sc.iter().zip(tc).zip(dc) {
                let x = <$vec>::load_chunk(s_chunk);
                let ax = x.abs();

                if <$vec>::mask_all_true(ax.cmple(limit)) {
                    let (tv, dv) = tanh_sech2_core_f64(x, ax);
                    tv.store_chunk(t_chunk);
                    dv.store_chunk(d_chunk);
                } else {
                    for i in 0..<$vec>::LANES {
                        let (tv, dv) = crate::elem::scalar::tanh_sech2_edge_f64(s_chunk[i]);
                        t_chunk[i] = tv;
                        d_chunk[i] = dv;
                    }
                }
            }

            for ((&s, t), d) in sr.iter().zip(tr).zip(dr) {
                let (tv, dv) = crate::elem::scalar::tanh_sech2_edge_f64(s);
                *t = tv;
                *d = dv;
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn hypot_f64(x: &[f64], y: &[f64], dst: &mut [f64]) {
            assert_eq!(x.len(), y.len());
            assert_eq!(x.len(), dst.len());

            let (xc, xr) = x.as_chunks::<{ <$vec>::LANES }>();
            let (yc, yr) = y.as_chunks::<{ <$vec>::LANES }>();
            let (dc, dr) = dst.as_chunks_mut::<{ <$vec>::LANES }>();

            let lo_lim = <$vec>::splat(f64::from_bits((1023 - 450) << 52));
            let hi_lim = <$vec>::splat(f64::from_bits((1023 + 450) << 52));

            for ((x_chunk, y_chunk), d_chunk) in xc.iter().zip(yc).zip(dc) {
                let vx = <$vec>::load_chunk(x_chunk);
                let vy = <$vec>::load_chunk(y_chunk);
                let ax = vx.abs();
                let ay = vy.abs();
                let ge = ax.cmpge(ay);
                let hi = <$vec>::select(ge, ax, ay);
                let lo = <$vec>::select(ge, ay, ax);
                let safe = <$vec>::mask_and(
                    <$vec>::mask_and(hi.cmpge(lo_lim), hi.cmple(hi_lim)),
                    <$vec>::mask_and(lo.cmple(hi_lim), lo.cmpeq(lo)),
                );

                if <$vec>::mask_all_true(safe) {
                    // FMA-compensated sqrt(hi^2 + lo^2) achieves <= 0.501 ULP without division by hi.
                    let h2 = hi.mul(hi);
                    let h2_err = hi.fmadd(hi, h2.neg());
                    let l2 = lo.mul(lo);
                    let l2_err = lo.fmadd(lo, l2.neg());
                    let sum = h2.add(l2);
                    let sum_err = h2.sub(sum).add(l2).add(h2_err.add(l2_err));
                    let s = sum.sqrt();
                    let rem = s.neg().fmadd(s, sum).add(sum_err);
                    let res = s.add(rem.div(s.add(s)));

                    res.store_chunk(d_chunk);
                } else {
                    for i in 0..<$vec>::LANES {
                        d_chunk[i] = crate::elem::scalar::hypot_edge_f64(x_chunk[i], y_chunk[i]);
                    }
                }
            }

            for ((&xv, &yv), dv) in xr.iter().zip(yr).zip(dr) {
                *dv = crate::elem::scalar::hypot_edge_f64(xv, yv);
            }
        }

        $(#[$tf])?
        #[inline]
        fn atan_poly_f64(z: $vec) -> $vec {
            // Exact alternating Taylor polynomial on |z| <= tan(pi/12) ≈ 0.26795 (z^2 <= 0.0718):
            // 15 terms -> residual < 0.26795^31 / 31 ≈ 6.5e-20 << f64::EPSILON / 2.
            let z2 = z.mul(z);
            let z4 = z2.mul(z2);
            let z8 = z4.mul(z4);

            let p01 = z2.fmadd(<$vec>::splat(1.0 / 5.0), <$vec>::splat(-1.0 / 3.0));
            let p23 = z2.fmadd(<$vec>::splat(1.0 / 9.0), <$vec>::splat(-1.0 / 7.0));
            let p45 = z2.fmadd(<$vec>::splat(1.0 / 13.0), <$vec>::splat(-1.0 / 11.0));
            let p67 = z2.fmadd(<$vec>::splat(1.0 / 17.0), <$vec>::splat(-1.0 / 15.0));
            let p89 = z2.fmadd(<$vec>::splat(1.0 / 21.0), <$vec>::splat(-1.0 / 19.0));
            let pab = z2.fmadd(<$vec>::splat(1.0 / 25.0), <$vec>::splat(-1.0 / 23.0));
            let pcd = z2.fmadd(<$vec>::splat(1.0 / 29.0), <$vec>::splat(-1.0 / 27.0));

            let q0 = z4.fmadd(p23, p01);
            let q1 = z4.fmadd(p67, p45);
            let q2 = z4.fmadd(pab, p89);
            let z16 = z8.mul(z8);
            let q = z16.fmadd(z8.fmadd(pcd, q2), z8.fmadd(q1, q0));

            z.mul(z2).fmadd(q, z)
        }

        $(#[$tf])?
        #[inline]
        $vis fn atan2_f64(y: &[f64], x: &[f64], dst: &mut [f64]) {
            assert_eq!(y.len(), x.len());
            assert_eq!(y.len(), dst.len());

            let (yc, yr) = y.as_chunks::<{ <$vec>::LANES }>();
            let (xc, xr) = x.as_chunks::<{ <$vec>::LANES }>();
            let (dc, dr) = dst.as_chunks_mut::<{ <$vec>::LANES }>();

            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let lo_lim = <$vec>::splat(f64::from_bits((1023 - 450) << 52));
            let hi_lim = <$vec>::splat(f64::from_bits((1023 + 450) << 52));
            let tan_pi_12 = <$vec>::splat(0.267_949_192_431_122_7);
            let inv_sqrt3 = <$vec>::splat(0.577_350_269_189_625_7);
            let pi_6_hi = <$vec>::splat(0.523_598_775_598_298_8);
            let pi_6_lo = <$vec>::splat(1.020_538_999_289_461_1e-17);
            let pi_2 = <$vec>::splat(core::f64::consts::FRAC_PI_2);
            let pi_v = <$vec>::splat(core::f64::consts::PI);

            for ((y_chunk, x_chunk), d_chunk) in yc.iter().zip(xc).zip(dc) {
                let vy = <$vec>::load_chunk(y_chunk);
                let vx = <$vec>::load_chunk(x_chunk);
                let ay = vy.abs();
                let ax = vx.abs();
                let max_xy = <$vec>::select(ax.cmpge(ay), ax, ay);
                let min_xy = <$vec>::select(ax.cmpge(ay), ay, ax);
                let safe = <$vec>::mask_and(
                    <$vec>::mask_and(max_xy.cmpge(lo_lim), max_xy.cmple(hi_lim)),
                    <$vec>::mask_and(min_xy.cmple(hi_lim), min_xy.cmpeq(min_xy)),
                );

                if <$vec>::mask_all_true(safe) {
                    let swap = ay.cmpgt(ax);
                    let t = min_xy.div(max_xy);
                    let hi_band = t.cmpgt(tan_pi_12);
                    let z_shifted = t.sub(inv_sqrt3).div(inv_sqrt3.fmadd(t, one));
                    let z = <$vec>::select(hi_band, z_shifted, t);
                    let poly = atan_poly_f64(z);
                    let ang = <$vec>::select(hi_band, pi_6_hi.add(poly.add(pi_6_lo)), poly);
                    let oct = <$vec>::select(swap, pi_2.sub(ang), ang);
                    let quad = <$vec>::select(vx.cmplt(zero), pi_v.sub(oct), oct);
                    let res = quad.copysign(vy);

                    res.store_chunk(d_chunk);
                } else {
                    for i in 0..<$vec>::LANES {
                        d_chunk[i] = crate::elem::scalar::atan2_edge_f64(y_chunk[i], x_chunk[i]);
                    }
                }
            }

            for ((&yv, &xv), dv) in yr.iter().zip(xr).zip(dr) {
                *dv = crate::elem::scalar::atan2_edge_f64(yv, xv);
            }
        }

        $(#[$tf])?
        #[inline]
        fn cheb_clenshaw_f64(coeffs: &[f64], s: $vec) -> $vec {
            let two_s = s.add(s);
            let mut b1 = <$vec>::splat(0.0);
            let mut b2 = <$vec>::splat(0.0);

            for &c in coeffs[1..].iter().rev() {
                let b0 = two_s.fmadd(b1, <$vec>::splat(c).sub(b2));
                b2 = b1;
                b1 = b0;
            }

            s.fmadd(b1, <$vec>::splat(coeffs[0]).sub(b2))
        }

        $(#[$tf])?
        #[inline]
        fn erfcx_pos_vec_f64(x: $vec) -> $vec {
            const C14: [f64; 20] = [
                0.276_936_628_192_484_1,
                0.145_623_308_405_309_52,
                0.005_369_377_902_851_285,
                -0.000_333_811_667_126_654_37,
                -1.442_871_255_122_863e-5,
                2.578_645_134_599_053_3e-6,
                -6.251_457_060_728_377e-8,
                -1.607_144_048_012_090_3e-8,
                2.038_765_765_221_305e-9,
                -4.905_271_399_782_260_6e-11,
                -1.641_483_608_413_774_7e-11,
                2.563_106_695_177_936_6e-12,
                -1.341_404_164_444_152_5e-13,
                -1.418_995_399_553_429_7e-14,
                3.829_708_057_395_939_4e-15,
                -3.807_855_280_330_825_6e-16,
                4.835_331_454_455_204e-18,
                4.831_507_371_356_017_4e-18,
                -8.799_181_176_644_121e-19,
                7.709_399_462_909_23e-20,
            ];
            const C412: [f64; 18] = [
                0.985_291_218_590_980_3,
                -0.012_682_645_460_201_826,
                -0.001_360_509_251_558_953,
                5.161_125_378_634_681e-5,
                1.385_724_654_227_656e-6,
                -2.007_185_808_577_110_4e-7,
                4.282_288_756_214_035e-9,
                5.895_111_974_080_313e-10,
                -5.346_485_282_655_91e-11,
                3.619_134_515_323_431_4e-13,
                2.744_245_397_526_136_5e-13,
                -2.232_034_790_193_911_8e-14,
                -4.603_002_093_499_329e-17,
                1.590_982_841_112_235_7e-16,
                -1.351_399_916_605_128_4e-17,
                -4.256_579_676_539_582e-21,
                1.107_938_931_252_270_8e-19,
                -1.103_432_954_413_646_4e-20,
            ];

            let le4 = x.cmple(<$vec>::splat(4.0));
            let s14 = <$vec>::splat(13.0)
                .sub(<$vec>::splat(7.0).mul(x))
                .div(<$vec>::splat(3.0).mul(x.add(<$vec>::splat(1.0))));
            let r14 = cheb_clenshaw_f64(&C14, s14);

            if <$vec>::mask_all_true(le4) {
                return r14;
            }

            let s412 = <$vec>::splat(12.0).sub(<$vec>::splat(2.0).mul(x)).div(x);
            let r412 = cheb_clenshaw_f64(&C412, s412)
                .div(x.mul(<$vec>::splat(1.772_453_850_905_516)));

            <$vec>::select(le4, r14, r412)
        }

        $(#[$tf])?
        #[inline]
        $vis fn erf_f64(src: &[f64], dst: &mut [f64]) {
            const C01: [f64; 16] = [
                0.975_476_939_382_654_1,
                -0.142_261_205_103_713_65,
                0.010_035_582_187_599_796,
                -0.000_576_876_469_976_748_5,
                2.741_993_125_219_606e-5,
                -1.104_317_550_734_450_7e-6,
                3.848_875_542_034_503_6e-8,
                -1.180_858_253_387_546_6e-9,
                3.233_421_582_605_090_7e-11,
                -7.991_015_947_004_549e-13,
                1.799_072_511_396_145_6e-14,
                -3.718_635_487_818_693e-16,
                7.103_599_003_714_241e-18,
                -1.261_245_511_904_733_6e-19,
                2.091_640_607_626_814_7e-21,
                -3.253_313_301_723_579e-23,
            ];

            assert_eq!(src.len(), dst.len());

            let (sc, sr) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dc, dr) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let one = <$vec>::splat(1.0);
            let two = <$vec>::splat(2.0);
            let sat = <$vec>::splat(6.0);

            for (s_chunk, d_chunk) in sc.iter().zip(dc) {
                let x = <$vec>::load_chunk(s_chunk);
                let ax = x.abs();

                if !<$vec>::mask_all_true(x.cmpeq(x)) {
                    for i in 0..<$vec>::LANES {
                        d_chunk[i] = crate::elem::scalar::erf_edge_f64(s_chunk[i]);
                    }
                    continue;
                }

                let le1 = ax.cmple(one);

                if <$vec>::mask_all_true(le1) {
                    let s = two.fmadd(ax.mul(ax), one.neg());
                    x.mul(cheb_clenshaw_f64(&C01, s)).store_chunk(d_chunk);
                    continue;
                }

                let le6 = ax.cmple(sat);
                let ax_clamped = <$vec>::select(le6, <$vec>::select(le1, one, ax), sat);
                let ex = erfcx_pos_vec_f64(ax_clamped);
                let x2_hi = ax_clamped.mul(ax_clamped);
                let x2_lo = ax_clamped.fmadd(ax_clamped, x2_hi.neg());
                let e = exp_core_f64(x2_hi.neg());
                let tail = e.mul(one.sub(x2_lo)).mul(ex);
                let res_mid = one.sub(tail).copysign(x);
                let res_hi = <$vec>::select(le6, res_mid, one.copysign(x));

                if <$vec>::mask_all_true(ax.cmpgt(one)) {
                    res_hi.store_chunk(d_chunk);
                } else {
                    let s = two.fmadd(ax.mul(ax), one.neg());
                    let res_lo = x.mul(cheb_clenshaw_f64(&C01, s));
                    <$vec>::select(le1, res_lo, res_hi).store_chunk(d_chunk);
                }
            }

            for (&s, d) in sr.iter().zip(dr) {
                *d = crate::elem::scalar::erf_edge_f64(s);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn normal_cdf_f64(src: &[f64], dst: &mut [f64]) {
            const C01: [f64; 16] = [
                0.975_476_939_382_654_1,
                -0.142_261_205_103_713_65,
                0.010_035_582_187_599_796,
                -0.000_576_876_469_976_748_5,
                2.741_993_125_219_606e-5,
                -1.104_317_550_734_450_7e-6,
                3.848_875_542_034_503_6e-8,
                -1.180_858_253_387_546_6e-9,
                3.233_421_582_605_090_7e-11,
                -7.991_015_947_004_549e-13,
                1.799_072_511_396_145_6e-14,
                -3.718_635_487_818_693e-16,
                7.103_599_003_714_241e-18,
                -1.261_245_511_904_733_6e-19,
                2.091_640_607_626_814_7e-21,
                -3.253_313_301_723_579e-23,
            ];

            assert_eq!(src.len(), dst.len());

            let (sc, sr) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dc, dr) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let zero = <$vec>::splat(0.0);
            let half = <$vec>::splat(0.5);
            let one = <$vec>::splat(1.0);
            let sqrt2 = <$vec>::splat(core::f64::consts::SQRT_2);
            let inv_sqrt2 = <$vec>::splat(core::f64::consts::FRAC_1_SQRT_2);
            let neg_16 = <$vec>::splat(-16.0);
            let pos_16 = <$vec>::splat(16.0);

            for (s_chunk, d_chunk) in sc.iter().zip(dc) {
                let x = <$vec>::load_chunk(s_chunk);
                let in_band = <$vec>::mask_and(x.cmpge(neg_16), x.cmple(pos_16));

                if !<$vec>::mask_all_true(in_band) {
                    for i in 0..<$vec>::LANES {
                        d_chunk[i] = crate::elem::scalar::normal_cdf_edge_f64(s_chunk[i]);
                    }
                    continue;
                }

                let ax = x.abs();
                let le_s2 = ax.cmple(sqrt2);

                if <$vec>::mask_all_true(le_s2) {
                    let s = ax.fmadd(ax, one.neg());
                    let erf_z = x.mul(inv_sqrt2).mul(cheb_clenshaw_f64(&C01, s));
                    half.fmadd(erf_z, half).store_chunk(d_chunk);
                    continue;
                }

                let ax_c = <$vec>::select(le_s2, sqrt2, ax);
                let z = ax_c.mul(inv_sqrt2);
                let ex = erfcx_pos_vec_f64(z);
                let x2_hi = ax_c.mul(ax_c);
                let x2_lo = ax_c.fmadd(ax_c, x2_hi.neg());
                let e_q = exp_core_f64(<$vec>::splat(-0.25).mul(x2_hi));
                let e_lo = one.sub(half.mul(x2_lo));
                let tail = half.mul(e_q).mul(ex.mul(e_lo)).mul(e_q);
                let res_tail = <$vec>::select(x.cmplt(zero), tail, one.sub(tail));

                if <$vec>::mask_all_true(ax.cmpgt(sqrt2)) {
                    res_tail.store_chunk(d_chunk);
                } else {
                    let s = ax.fmadd(ax, one.neg());
                    let erf_z = x.mul(inv_sqrt2).mul(cheb_clenshaw_f64(&C01, s));
                    let res_mid = half.fmadd(erf_z, half);
                    <$vec>::select(le_s2, res_mid, res_tail).store_chunk(d_chunk);
                }
            }

            for (&s, d) in sr.iter().zip(dr) {
                *d = crate::elem::scalar::normal_cdf_edge_f64(s);
            }
        }

        $(#[$tf])?
        #[inline]
        fn eval_poly_f64(coeffs: &[f64; 8], r: $vec) -> $vec {
            let mut acc = <$vec>::splat(coeffs[7]);

            for &c in coeffs[..7].iter().rev() {
                acc = acc.fmadd(r, <$vec>::splat(c));
            }

            acc
        }

        $(#[$tf])?
        #[inline]
        $vis fn normal_inv_cdf_f64(src: &[f64], dst: &mut [f64]) {
            // Wichura AS241 (PPND16) rational minimax coefficients (~16 digits across (0, 1)).
            const A: [f64; 8] = [
                3.387_132_872_796_366_6,
                1.331_416_678_917_843_8e2,
                1.971_590_950_306_551_4e3,
                1.373_169_376_550_946e4,
                4.592_195_393_154_987e4,
                6.726_577_092_700_87e4,
                3.343_057_558_358_813e4,
                2.509_080_928_730_122_7e3,
            ];
            const B: [f64; 8] = [
                1.0,
                4.231_333_070_160_091e1,
                6.871_870_074_920_579e2,
                5.394_196_021_424_751e3,
                2.121_379_430_158_659_6e4,
                3.930_789_580_009_271e4,
                2.872_908_573_572_194_3e4,
                5.226_495_278_852_855e3,
            ];
            const C: [f64; 8] = [
                1.423_437_110_749_683_6,
                4.630_337_846_156_545,
                5.769_497_221_460_691,
                3.647_848_324_763_204_6,
                1.270_458_252_452_368_4,
                2.417_807_251_774_506e-1,
                2.272_384_498_926_918_5e-2,
                7.745_450_142_783_414e-4,
            ];
            const D: [f64; 8] = [
                1.0,
                2.053_191_626_637_759,
                1.676_384_830_183_803_8,
                6.897_673_349_851e-1,
                1.481_039_764_274_800_7e-1,
                1.519_866_656_361_645_7e-2,
                5.475_938_084_995_345e-4,
                1.050_750_071_644_416_8e-9,
            ];
            const E: [f64; 8] = [
                6.657_904_643_501_104,
                5.463_784_911_164_114,
                1.784_826_539_917_291_3,
                2.965_605_718_285_049e-1,
                2.653_218_952_657_612_3e-2,
                1.242_660_947_388_078_4e-3,
                2.711_555_568_743_487_6e-5,
                2.010_334_399_292_288e-7,
            ];
            const F: [f64; 8] = [
                1.0,
                5.998_322_065_558_879e-1,
                1.369_298_809_227_358e-1,
                1.487_536_129_085_061_5e-2,
                7.868_691_311_456_133e-4,
                1.846_318_317_510_054_6e-5,
                1.421_511_758_316_446e-7,
                2.044_263_103_389_939_8e-15,
            ];

            assert_eq!(src.len(), dst.len());

            let (sc, sr) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dc, dr) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let zero = <$vec>::splat(0.0);
            let half = <$vec>::splat(0.5);
            let one = <$vec>::splat(1.0);
            let min_p = <$vec>::splat(f64::MIN_POSITIVE);
            let max_p = <$vec>::splat(1.0 - f64::EPSILON);

            for (s_chunk, d_chunk) in sc.iter().zip(dc) {
                let p = <$vec>::load_chunk(s_chunk);
                let in_open = <$vec>::mask_and(p.cmpge(min_p), p.cmple(max_p));

                if !<$vec>::mask_all_true(in_open) {
                    for i in 0..<$vec>::LANES {
                        d_chunk[i] = crate::elem::scalar::normal_inv_cdf_edge_f64(s_chunk[i]);
                    }
                    continue;
                }

                let q = p.sub(half);
                let aq = q.abs();
                let is_central = aq.cmple(<$vec>::splat(0.425));

                if <$vec>::mask_all_true(is_central) {
                    let r = q.neg().fmadd(q, <$vec>::splat(0.180_625));
                    let res = q.mul(eval_poly_f64(&A, r)).div(eval_poly_f64(&B, r));
                    res.store_chunk(d_chunk);
                    continue;
                }

                let tail_p = <$vec>::select(q.cmplt(zero), p, one.sub(p));
                let r = ln_core_f64(tail_p).neg().sqrt();
                let mid_tail = r.cmple(<$vec>::splat(5.0));
                let r_mid = r.sub(<$vec>::splat(1.6));
                let r_far = r.sub(<$vec>::splat(5.0));

                let val_mid = eval_poly_f64(&C, r_mid).div(eval_poly_f64(&D, r_mid));
                let val_far = eval_poly_f64(&E, r_far).div(eval_poly_f64(&F, r_far));
                let mag_tail = <$vec>::select(mid_tail, val_mid, val_far);
                let res_tail = mag_tail.copysign(q);

                if <$vec>::mask_all_true(aq.cmpgt(<$vec>::splat(0.425))) {
                    res_tail.store_chunk(d_chunk);
                } else {
                    let rc = q.neg().fmadd(q, <$vec>::splat(0.180_625));
                    let res_c = q.mul(eval_poly_f64(&A, rc)).div(eval_poly_f64(&B, rc));
                    <$vec>::select(is_central, res_c, res_tail).store_chunk(d_chunk);
                }
            }

            for (&s, d) in sr.iter().zip(dr) {
                *d = crate::elem::scalar::normal_inv_cdf_edge_f64(s);
            }
        }
    };
}
