//! Single-source-of-truth macro generators for `f64` and `f32` vectorized
//! elementary math kernels.
//!
//! Each architecture backend (`portable`, `neon`, `wasm`, `avx2`, `avx512`)
//! implements a small register wrapper (`VecF64` / `VecF32`) and invokes
//! [`impl_elem_f64_kernels!`] and [`impl_elem_f32_kernels!`] with its optional
//! `#[target_feature(...)]` attribute so LLVM inlines every register primitive
//! directly into the hot loop with zero function-call overhead.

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
        $vis fn exp_f64(src: &[f64], dst: &mut [f64]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F64);

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let fast = x.abs().cmple(limit);

                if <$vec>::mask_all_true(fast) {
                    exp_core_f64(x).store_chunk(dc);
                } else {
                    for i in 0..<$vec>::LANES {
                        dc[i] = crate::elem::scalar::exp_edge_f64(sc[i]);
                    }
                }
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::exp_edge_f64(s);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn expm1_f64(src: &[f64], dst: &mut [f64]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F64);
            let small_bound = <$vec>::splat(0.55);
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let neg_one = <$vec>::splat(-1.0);
            let k_lo = <$vec>::splat(-54.0);
            let k_hi = <$vec>::splat(54.0);

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let ax = x.abs();
                let fast = ax.cmple(limit);

                if <$vec>::mask_all_true(fast) {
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
                    let res = <$vec>::select(x.cmpeq(zero), x, <$vec>::select(is_small, p, big));

                    res.store_chunk(dc);
                } else {
                    for i in 0..<$vec>::LANES {
                        dc[i] = crate::elem::scalar::expm1_edge_f64(sc[i]);
                    }
                }
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::expm1_edge_f64(s);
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

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let fast = <$vec>::mask_and(x.cmpge(lo), x.cmple(hi));

                if <$vec>::mask_all_true(fast) {
                    ln_core_f64(x).store_chunk(dc);
                } else {
                    for i in 0..<$vec>::LANES {
                        dc[i] = crate::elem::scalar::ln_edge_f64(sc[i]);
                    }
                }
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::ln_edge_f64(s);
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

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let fast = <$vec>::mask_and(x.cmpgt(lo), x.cmple(hi));

                if <$vec>::mask_all_true(fast) {
                    ln_1p_core_f64(x).store_chunk(dc);
                } else {
                    for i in 0..<$vec>::LANES {
                        dc[i] = crate::elem::scalar::ln_1p_edge_f64(sc[i]);
                    }
                }
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::ln_1p_edge_f64(s);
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
            let zero = <$vec>::splat(0.0);

            for ((sc, sdc), cdc) in src_chunks.iter().zip(sin_chunks).zip(cos_chunks) {
                let x = <$vec>::load_chunk(sc);
                let fast = x.abs().cmple(limit);

                if <$vec>::mask_all_true(fast) {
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
                    sin_v.store_chunk(sdc);
                    cos_v.store_chunk(cdc);
                } else {
                    for i in 0..<$vec>::LANES {
                        let (sv, cv) = crate::elem::scalar::sin_cos_edge_f64(sc[i]);
                        sdc[i] = sv;
                        cdc[i] = cv;
                    }
                }
            }

            for ((&s, sd), cd) in src_rem.iter().zip(sin_rem).zip(cos_rem) {
                let (sv, cv) = crate::elem::scalar::sin_cos_edge_f64(s);
                *sd = sv;
                *cd = cv;
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn tanh_f64(src: &[f64], dst: &mut [f64]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let two = <$vec>::splat(2.0);
            let small_bound = <$vec>::splat(0.6);
            let sat_bound = <$vec>::splat(20.0);

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let ax = x.abs();
                let is_small = ax.cmple(small_bound);
                let is_sat = ax.cmpge(sat_bound);

                // Small Padé [7/8] branch on |x| <= 0.6.
                let axs = <$vec>::select(is_small, ax, zero);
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
                let small_mag = axs.mul(z).fmadd(p.div(q), axs);

                // Medium branch: 1 - 2 / (exp(2*|x|) + 1) on 0.6 < |x| < 20.
                let u = <$vec>::select(is_sat, zero, two.mul(ax));
                let e = exp_core_f64(u);
                let med_mag = one.sub(two.div(e.add(one)));

                let mag = <$vec>::select(is_small, small_mag, <$vec>::select(is_sat, one, med_mag));
                let signed = mag.copysign(x);
                let res = <$vec>::select(x.cmpeq(x), signed, x);

                res.store_chunk(dc);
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

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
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
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let neg_half = <$vec>::splat(-0.5);
            let hi = <$vec>::splat(1.0e300);

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let s = x.sqrt();
                let r = one.div(s);
                let ns = s.neg();
                let err_div = ns.fmadd(r, one);
                let err_sq = ns.fmadd(s, x);
                let corr = neg_half.mul(r).fmadd(err_sq.mul(r), err_div);
                let refined = r.fmadd(corr, r);
                let refinable = <$vec>::mask_and(x.cmpgt(zero), x.cmplt(hi));

                <$vec>::select(refinable, refined, r).store_chunk(dc);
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
                for (&s, d) in src.iter().zip(dst) {
                    *d = crate::elem::scalar::limexp_edge_f64(s, x_max);
                }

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
            let zero = <$vec>::splat(0.0);
            let half = <$vec>::splat(0.5);
            let one = <$vec>::splat(1.0);

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let fast = <$vec>::mask_and(x.cmpge(lo), x.cmple(hi));

                if <$vec>::mask_all_true(fast) {
                    let in_exp = x.cmple(v_xmax);
                    let x_exp = <$vec>::select(in_exp, x, zero);
                    let exp_val = exp_core_f64(x_exp);
                    let d = <$vec>::select(in_exp, zero, x.sub(v_xmax));
                    let frac = d.div(one.add(d));
                    let poly_tail = half.mul(d).fmadd(frac, one.add(d));
                    let tail = v_em_hi.fmadd(poly_tail, v_em_lo.mul(poly_tail));

                    <$vec>::select(in_exp, exp_val, tail).store_chunk(dc);
                } else {
                    for i in 0..<$vec>::LANES {
                        dc[i] = crate::elem::scalar::limexp_edge_f64(sc[i], x_max);
                    }
                }
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::limexp_edge_f64(s, x_max);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn softplus_f64(src: &[f64], dst: &mut [f64]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F64);
            let zero = <$vec>::splat(0.0);

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let ax = x.abs();
                let fast = ax.cmple(limit);

                if <$vec>::mask_all_true(fast) {
                    let e = exp_core_f64(ax.neg());
                    let ln_term = ln_1p_core_f64(e);
                    let max_x_0 = <$vec>::select(x.cmpgt(zero), x, zero);

                    max_x_0.add(ln_term).store_chunk(dc);
                } else {
                    for i in 0..<$vec>::LANES {
                        dc[i] = crate::elem::scalar::softplus_edge_f64(sc[i]);
                    }
                }
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::softplus_edge_f64(s);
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
        $vis fn exp_f32(src: &[f32], dst: &mut [f32]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F32);

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let fast = x.abs().cmple(limit);

                if <$vec>::mask_all_true(fast) {
                    exp_core_f32(x).store_chunk(dc);
                } else {
                    for i in 0..<$vec>::LANES {
                        dc[i] = crate::elem::scalar::exp_edge_f32(sc[i]);
                    }
                }
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::exp_edge_f32(s);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn expm1_f32(src: &[f32], dst: &mut [f32]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F32);
            let small_bound = <$vec>::splat(0.55);
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let neg_one = <$vec>::splat(-1.0);
            let k_lo = <$vec>::splat(-25.0);
            let k_hi = <$vec>::splat(25.0);

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let ax = x.abs();
                let fast = ax.cmple(limit);

                if <$vec>::mask_all_true(fast) {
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
                    let res = <$vec>::select(x.cmpeq(zero), x, <$vec>::select(is_small, p, big));

                    res.store_chunk(dc);
                } else {
                    for i in 0..<$vec>::LANES {
                        dc[i] = crate::elem::scalar::expm1_edge_f32(sc[i]);
                    }
                }
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::expm1_edge_f32(s);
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

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let fast = <$vec>::mask_and(x.cmpge(lo), x.cmple(hi));

                if <$vec>::mask_all_true(fast) {
                    ln_core_f32(x).store_chunk(dc);
                } else {
                    for i in 0..<$vec>::LANES {
                        dc[i] = crate::elem::scalar::ln_edge_f32(sc[i]);
                    }
                }
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::ln_edge_f32(s);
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

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let fast = <$vec>::mask_and(x.cmpgt(lo), x.cmple(hi));

                if <$vec>::mask_all_true(fast) {
                    ln_1p_core_f32(x).store_chunk(dc);
                } else {
                    for i in 0..<$vec>::LANES {
                        dc[i] = crate::elem::scalar::ln_1p_edge_f32(sc[i]);
                    }
                }
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::ln_1p_edge_f32(s);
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
            let zero = <$vec>::splat(0.0);

            for ((sc, sdc), cdc) in src_chunks.iter().zip(sin_chunks).zip(cos_chunks) {
                let x = <$vec>::load_chunk(sc);
                let fast = x.abs().cmple(limit);

                if <$vec>::mask_all_true(fast) {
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
                    let c = r4.fmadd(r4.fmadd(c2, c01), r2.fmadd(<$vec>::splat(-0.5), <$vec>::splat(1.0)));

                    let (sin_raw, cos_v) = <$vec>::sin_cos_quadrant(k, s, c);
                    let sin_v = <$vec>::select(x.cmpeq(zero), x, sin_raw);
                    sin_v.store_chunk(sdc);
                    cos_v.store_chunk(cdc);
                } else {
                    for i in 0..<$vec>::LANES {
                        let (sv, cv) = crate::elem::scalar::sin_cos_edge_f32(sc[i]);
                        sdc[i] = sv;
                        cdc[i] = cv;
                    }
                }
            }

            for ((&s, sd), cd) in src_rem.iter().zip(sin_rem).zip(cos_rem) {
                let (sv, cv) = crate::elem::scalar::sin_cos_edge_f32(s);
                *sd = sv;
                *cd = cv;
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn tanh_f32(src: &[f32], dst: &mut [f32]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let two = <$vec>::splat(2.0);
            let small_bound = <$vec>::splat(0.6);
            let sat_bound = <$vec>::splat(10.0);

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let ax = x.abs();
                let is_small = ax.cmple(small_bound);
                let is_sat = ax.cmpge(sat_bound);

                // Small Padé [3/4] branch on |x| <= 0.6.
                let axs = <$vec>::select(is_small, ax, zero);
                let z = axs.mul(axs);
                let p = z.fmadd(<$vec>::splat(-2.0 / 135.0), <$vec>::splat(-1.0 / 3.0));
                let q = z.fmadd(
                    z.fmadd(<$vec>::splat(1.0 / 63.0), <$vec>::splat(4.0 / 9.0)),
                    one,
                );
                let small_mag = axs.mul(z).fmadd(p.div(q), axs);

                // Medium branch: 1 - 2 / (exp(2*|x|) + 1) on 0.6 < |x| < 10.
                let u = <$vec>::select(is_sat, zero, two.mul(ax));
                let e = exp_core_f32(u);
                let med_mag = one.sub(two.div(e.add(one)));

                let mag = <$vec>::select(is_small, small_mag, <$vec>::select(is_sat, one, med_mag));
                let signed = mag.copysign(x);
                let res = <$vec>::select(x.cmpeq(x), signed, x);

                res.store_chunk(dc);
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

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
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
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let neg_half = <$vec>::splat(-0.5);
            let hi = <$vec>::splat(1.0e37);

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let s = x.sqrt();
                let r = one.div(s);
                let ns = s.neg();
                let err_div = ns.fmadd(r, one);
                let err_sq = ns.fmadd(s, x);
                let corr = neg_half.mul(r).fmadd(err_sq.mul(r), err_div);
                let refined = r.fmadd(corr, r);
                let refinable = <$vec>::mask_and(x.cmpgt(zero), x.cmplt(hi));

                <$vec>::select(refinable, refined, r).store_chunk(dc);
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
                for (&s, d) in src.iter().zip(dst) {
                    *d = crate::elem::scalar::limexp_edge_f32(s, x_max);
                }

                return;
            }

            let exp_xmax = crate::elem::scalar::exp_edge_f32(x_max);
            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let v_xmax = <$vec>::splat(x_max);
            let v_em = <$vec>::splat(exp_xmax);
            let lo = <$vec>::splat(-EXP_LIMIT_F32);
            let hi = <$vec>::splat(f32::MAX);
            let zero = <$vec>::splat(0.0);
            let half = <$vec>::splat(0.5);
            let one = <$vec>::splat(1.0);

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let fast = <$vec>::mask_and(x.cmpge(lo), x.cmple(hi));

                if <$vec>::mask_all_true(fast) {
                    let in_exp = x.cmple(v_xmax);
                    let x_exp = <$vec>::select(in_exp, x, zero);
                    let exp_val = exp_core_f32(x_exp);
                    let d = <$vec>::select(in_exp, zero, x.sub(v_xmax));
                    let frac = d.div(one.add(d));
                    let tail = v_em.mul(half.mul(d).fmadd(frac, one.add(d)));

                    <$vec>::select(in_exp, exp_val, tail).store_chunk(dc);
                } else {
                    for i in 0..<$vec>::LANES {
                        dc[i] = crate::elem::scalar::limexp_edge_f32(sc[i], x_max);
                    }
                }
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::limexp_edge_f32(s, x_max);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn softplus_f32(src: &[f32], dst: &mut [f32]) {
            assert_eq!(src.len(), dst.len());

            let (src_chunks, src_rem) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F32);
            let zero = <$vec>::splat(0.0);

            for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
                let x = <$vec>::load_chunk(sc);
                let ax = x.abs();
                let fast = ax.cmple(limit);

                if <$vec>::mask_all_true(fast) {
                    let e = exp_core_f32(ax.neg());
                    let ln_term = ln_1p_core_f32(e);
                    let max_x_0 = <$vec>::select(x.cmpgt(zero), x, zero);

                    max_x_0.add(ln_term).store_chunk(dc);
                } else {
                    for i in 0..<$vec>::LANES {
                        dc[i] = crate::elem::scalar::softplus_edge_f32(sc[i]);
                    }
                }
            }

            for (&s, d) in src_rem.iter().zip(dst_rem) {
                *d = crate::elem::scalar::softplus_edge_f32(s);
            }
        }
    };
}
