//! Single-source-of-truth macro generator for `f32` vectorized elementary math kernels.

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

        // ====================================================================
        // BS29 Register-Fused Transcendentals & Vectorized Special Kernels (f32)
        // ====================================================================

        $(#[$tf])?
        #[inline]
        fn exp_expm1_core_f32(x: $vec, ax: $vec) -> ($vec, $vec) {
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
        fn softplus_sigmoid_core_f32(x: $vec, ax: $vec) -> ($vec, $vec) {
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);

            let neg_ax = ax.neg();
            let k = neg_ax.mul(<$vec>::splat(LOG2_E_F32)).round_nearest();
            let nk = k.neg();
            let r = nk.fmadd(
                <$vec>::splat(LN2_LO2_F32),
                nk.fmadd(
                    <$vec>::splat(LN2_LO_F32),
                    nk.fmadd(<$vec>::splat(LN2_HI_F32), neg_ax),
                ),
            );
            let p = exp_m1_poly_f32(r);
            let poly = one.add(p);
            let poly_err = one.sub(poly).add(p);
            let scale = <$vec>::exp2_int(k);
            let e_hi = poly.mul(scale);
            let e_lo = poly_err.mul(scale);

            let ln_term = ln_1p_core_f32(e_hi);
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
        fn tanh_sech2_core_f32(x: $vec, ax: $vec) -> ($vec, $vec) {
            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let two = <$vec>::splat(2.0);
            let four = <$vec>::splat(4.0);
            let small_bound = <$vec>::splat(0.6);
            let small_mask = ax.cmple(small_bound);

            if <$vec>::mask_all_true(small_mask) {
                let t = tanh_small_mag_f32(ax).copysign(x);
                let s2 = t.neg().fmadd(t, one);

                return (t, s2);
            }

            let u = <$vec>::select(small_mask, zero, two.mul(ax).neg());
            let k = u.mul(<$vec>::splat(LOG2_E_F32)).round_nearest();
            let nk = k.neg();
            let r = nk.fmadd(
                <$vec>::splat(LN2_LO2_F32),
                nk.fmadd(
                    <$vec>::splat(LN2_LO_F32),
                    nk.fmadd(<$vec>::splat(LN2_HI_F32), u),
                ),
            );
            let p = exp_m1_poly_f32(r);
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
            let t_small = tanh_small_mag_f32(axs).copysign(x);
            let s2_small = t_small.neg().fmadd(t_small, one);

            (
                <$vec>::select(small_mask, t_small, t_big),
                <$vec>::select(small_mask, s2_small, s2_big),
            )
        }

        $(#[$tf])?
        #[inline]
        $vis fn exp_expm1_f32(src: &[f32], exp_dst: &mut [f32], expm1_dst: &mut [f32]) {
            assert_eq!(src.len(), exp_dst.len());
            assert_eq!(src.len(), expm1_dst.len());

            let (sc, sr) = src.as_chunks::<{ <$vec>::LANES }>();
            let (ec, er) = exp_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let (mc, mr) = expm1_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F32);

            for ((s_chunk, e_chunk), m_chunk) in sc.iter().zip(ec).zip(mc) {
                let x = <$vec>::load_chunk(s_chunk);
                let ax = x.abs();

                if <$vec>::mask_all_true(ax.cmple(limit)) {
                    let (ev, mv) = exp_expm1_core_f32(x, ax);
                    ev.store_chunk(e_chunk);
                    mv.store_chunk(m_chunk);
                } else {
                    for i in 0..<$vec>::LANES {
                        let (ev, mv) = crate::elem::scalar::exp_expm1_edge_f32(s_chunk[i]);
                        e_chunk[i] = ev;
                        m_chunk[i] = mv;
                    }
                }
            }

            for ((&s, e), m) in sr.iter().zip(er).zip(mr) {
                let (ev, mv) = crate::elem::scalar::exp_expm1_edge_f32(s);
                *e = ev;
                *m = mv;
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn softplus_sigmoid_f32(
            src: &[f32],
            softplus_dst: &mut [f32],
            sigmoid_dst: &mut [f32],
        ) {
            assert_eq!(src.len(), softplus_dst.len());
            assert_eq!(src.len(), sigmoid_dst.len());

            let (sc, sr) = src.as_chunks::<{ <$vec>::LANES }>();
            let (pc, pr) = softplus_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let (gc, gr) = sigmoid_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(EXP_LIMIT_F32);

            for ((s_chunk, p_chunk), g_chunk) in sc.iter().zip(pc).zip(gc) {
                let x = <$vec>::load_chunk(s_chunk);
                let ax = x.abs();

                if <$vec>::mask_all_true(ax.cmple(limit)) {
                    let (pv, gv) = softplus_sigmoid_core_f32(x, ax);
                    pv.store_chunk(p_chunk);
                    gv.store_chunk(g_chunk);
                } else {
                    for i in 0..<$vec>::LANES {
                        p_chunk[i] = crate::elem::scalar::softplus_edge_f32(s_chunk[i]);
                        g_chunk[i] = crate::elem::scalar::sigmoid_edge_f32(s_chunk[i]);
                    }
                }
            }

            for ((&s, p), g) in sr.iter().zip(pr).zip(gr) {
                *p = crate::elem::scalar::softplus_edge_f32(s);
                *g = crate::elem::scalar::sigmoid_edge_f32(s);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn tanh_sech2_f32(src: &[f32], tanh_dst: &mut [f32], sech2_dst: &mut [f32]) {
            assert_eq!(src.len(), tanh_dst.len());
            assert_eq!(src.len(), sech2_dst.len());

            let (sc, sr) = src.as_chunks::<{ <$vec>::LANES }>();
            let (tc, tr) = tanh_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let (dc, dr) = sech2_dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let limit = <$vec>::splat(43.0);

            for ((s_chunk, t_chunk), d_chunk) in sc.iter().zip(tc).zip(dc) {
                let x = <$vec>::load_chunk(s_chunk);
                let ax = x.abs();

                if <$vec>::mask_all_true(ax.cmple(limit)) {
                    let (tv, dv) = tanh_sech2_core_f32(x, ax);
                    tv.store_chunk(t_chunk);
                    dv.store_chunk(d_chunk);
                } else {
                    for i in 0..<$vec>::LANES {
                        let (tv, dv) = crate::elem::scalar::tanh_sech2_edge_f32(s_chunk[i]);
                        t_chunk[i] = tv;
                        d_chunk[i] = dv;
                    }
                }
            }

            for ((&s, t), d) in sr.iter().zip(tr).zip(dr) {
                let (tv, dv) = crate::elem::scalar::tanh_sech2_edge_f32(s);
                *t = tv;
                *d = dv;
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn hypot_f32(x: &[f32], y: &[f32], dst: &mut [f32]) {
            assert_eq!(x.len(), y.len());
            assert_eq!(x.len(), dst.len());

            let (xc, xr) = x.as_chunks::<{ <$vec>::LANES }>();
            let (yc, yr) = y.as_chunks::<{ <$vec>::LANES }>();
            let (dc, dr) = dst.as_chunks_mut::<{ <$vec>::LANES }>();

            let lo_lim = <$vec>::splat(f32::from_bits((127 - 50) << 23));
            let hi_lim = <$vec>::splat(f32::from_bits((127 + 50) << 23));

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
                        d_chunk[i] = crate::elem::scalar::hypot_edge_f32(x_chunk[i], y_chunk[i]);
                    }
                }
            }

            for ((&xv, &yv), dv) in xr.iter().zip(yr).zip(dr) {
                *dv = crate::elem::scalar::hypot_edge_f32(xv, yv);
            }
        }

        $(#[$tf])?
        #[inline]
        fn atan_poly_f32(z: $vec) -> $vec {
            let z2 = z.mul(z);
            let z4 = z2.mul(z2);
            let z8 = z4.mul(z4);
            let p01 = z2.fmadd(<$vec>::splat(1.0 / 5.0), <$vec>::splat(-1.0 / 3.0));
            let p23 = z2.fmadd(<$vec>::splat(1.0 / 9.0), <$vec>::splat(-1.0 / 7.0));
            let p45 = z2.fmadd(<$vec>::splat(1.0 / 13.0), <$vec>::splat(-1.0 / 11.0));
            let q = z8.fmadd(p45, z4.fmadd(p23, p01));

            z.mul(z2).fmadd(q, z)
        }

        $(#[$tf])?
        #[inline]
        $vis fn atan2_f32(y: &[f32], x: &[f32], dst: &mut [f32]) {
            assert_eq!(y.len(), x.len());
            assert_eq!(y.len(), dst.len());

            let (yc, yr) = y.as_chunks::<{ <$vec>::LANES }>();
            let (xc, xr) = x.as_chunks::<{ <$vec>::LANES }>();
            let (dc, dr) = dst.as_chunks_mut::<{ <$vec>::LANES }>();

            let zero = <$vec>::splat(0.0);
            let one = <$vec>::splat(1.0);
            let lo_lim = <$vec>::splat(f32::from_bits((127 - 50) << 23));
            let hi_lim = <$vec>::splat(f32::from_bits((127 + 50) << 23));
            let tan_pi_12 = <$vec>::splat(0.267_949_2_f32);
            let inv_sqrt3 = <$vec>::splat(0.577_350_26_f32);
            let pi_6 = <$vec>::splat(core::f32::consts::FRAC_PI_6);
            let pi_2 = <$vec>::splat(core::f32::consts::FRAC_PI_2);
            let pi_v = <$vec>::splat(core::f32::consts::PI);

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
                    let poly = atan_poly_f32(z);
                    let ang = <$vec>::select(hi_band, pi_6.add(poly), poly);
                    let oct = <$vec>::select(swap, pi_2.sub(ang), ang);
                    let quad = <$vec>::select(vx.cmplt(zero), pi_v.sub(oct), oct);
                    let res = quad.copysign(vy);

                    res.store_chunk(d_chunk);
                } else {
                    for i in 0..<$vec>::LANES {
                        d_chunk[i] = crate::elem::scalar::atan2_edge_f32(y_chunk[i], x_chunk[i]);
                    }
                }
            }

            for ((&yv, &xv), dv) in yr.iter().zip(xr).zip(dr) {
                *dv = crate::elem::scalar::atan2_edge_f32(yv, xv);
            }
        }

        $(#[$tf])?
        #[inline]
        fn cheb_clenshaw_f32(coeffs: &[f32], s: $vec) -> $vec {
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
        fn erfcx_pos_vec_f32(x: $vec) -> $vec {
            const C14: [f32; 10] = [
                0.276_936_63,
                0.145_623_31,
                0.005_369_378,
                -0.000_333_811_66,
                -1.442_871_2e-5,
                2.578_645_2e-6,
                -6.251_457e-8,
                -1.607_144e-8,
                2.038_765_8e-9,
                -4.905_271_4e-11,
            ];
            const C412: [f32; 8] = [
                0.985_291_24,
                -0.012_682_645,
                -0.001_360_509_3,
                5.161_125_4e-5,
                1.385_724_7e-6,
                -2.007_185_8e-7,
                4.282_288_7e-9,
                5.895_112e-10,
            ];

            let le4 = x.cmple(<$vec>::splat(4.0));
            let s14 = <$vec>::splat(13.0)
                .sub(<$vec>::splat(7.0).mul(x))
                .div(<$vec>::splat(3.0).mul(x.add(<$vec>::splat(1.0))));
            let r14 = cheb_clenshaw_f32(&C14, s14);

            if <$vec>::mask_all_true(le4) {
                return r14;
            }

            let s412 = <$vec>::splat(12.0).sub(<$vec>::splat(2.0).mul(x)).div(x);
            let r412 = cheb_clenshaw_f32(&C412, s412)
                .div(x.mul(<$vec>::splat(1.772_453_9_f32)));

            <$vec>::select(le4, r14, r412)
        }

        $(#[$tf])?
        #[inline]
        $vis fn erf_f32(src: &[f32], dst: &mut [f32]) {
            const C01: [f32; 9] = [
                0.975_476_9,
                -0.142_261_2,
                0.010_035_582,
                -0.000_576_876_5,
                2.741_993e-5,
                -1.104_317_6e-6,
                3.848_875_5e-8,
                -1.180_858_3e-9,
                3.233_421_6e-11,
            ];

            assert_eq!(src.len(), dst.len());

            let (sc, sr) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dc, dr) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let one = <$vec>::splat(1.0);
            let two = <$vec>::splat(2.0);
            let sat = <$vec>::splat(4.5);

            for (s_chunk, d_chunk) in sc.iter().zip(dc) {
                let x = <$vec>::load_chunk(s_chunk);
                let ax = x.abs();

                if !<$vec>::mask_all_true(x.cmpeq(x)) {
                    for i in 0..<$vec>::LANES {
                        d_chunk[i] = crate::elem::scalar::erf_edge_f32(s_chunk[i]);
                    }
                    continue;
                }

                let le1 = ax.cmple(one);

                if <$vec>::mask_all_true(le1) {
                    let s = two.fmadd(ax.mul(ax), one.neg());
                    x.mul(cheb_clenshaw_f32(&C01, s)).store_chunk(d_chunk);
                    continue;
                }

                let le45 = ax.cmple(sat);
                let ax_clamped = <$vec>::select(le45, <$vec>::select(le1, one, ax), sat);
                let ex = erfcx_pos_vec_f32(ax_clamped);
                let x2_hi = ax_clamped.mul(ax_clamped);
                let x2_lo = ax_clamped.fmadd(ax_clamped, x2_hi.neg());
                let e = exp_core_f32(x2_hi.neg());
                let tail = e.mul(one.sub(x2_lo)).mul(ex);
                let res_mid = one.sub(tail).copysign(x);
                let res_hi = <$vec>::select(le45, res_mid, one.copysign(x));

                if <$vec>::mask_all_true(ax.cmpgt(one)) {
                    res_hi.store_chunk(d_chunk);
                } else {
                    let s = two.fmadd(ax.mul(ax), one.neg());
                    let res_lo = x.mul(cheb_clenshaw_f32(&C01, s));
                    <$vec>::select(le1, res_lo, res_hi).store_chunk(d_chunk);
                }
            }

            for (&s, d) in sr.iter().zip(dr) {
                *d = crate::elem::scalar::erf_edge_f32(s);
            }
        }

        $(#[$tf])?
        #[inline]
        $vis fn normal_cdf_f32(src: &[f32], dst: &mut [f32]) {
            const C01: [f32; 9] = [
                0.975_476_9,
                -0.142_261_2,
                0.010_035_582,
                -0.000_576_876_5,
                2.741_993e-5,
                -1.104_317_6e-6,
                3.848_875_5e-8,
                -1.180_858_3e-9,
                3.233_421_6e-11,
            ];

            assert_eq!(src.len(), dst.len());

            let (sc, sr) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dc, dr) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let zero = <$vec>::splat(0.0);
            let half = <$vec>::splat(0.5);
            let one = <$vec>::splat(1.0);
            let sqrt2 = <$vec>::splat(core::f32::consts::SQRT_2);
            let inv_sqrt2 = <$vec>::splat(core::f32::consts::FRAC_1_SQRT_2);
            let neg_10 = <$vec>::splat(-10.0);
            let pos_10 = <$vec>::splat(10.0);

            for (s_chunk, d_chunk) in sc.iter().zip(dc) {
                let x = <$vec>::load_chunk(s_chunk);
                let in_band = <$vec>::mask_and(x.cmpge(neg_10), x.cmple(pos_10));

                if !<$vec>::mask_all_true(in_band) {
                    for i in 0..<$vec>::LANES {
                        d_chunk[i] = crate::elem::scalar::normal_cdf_edge_f32(s_chunk[i]);
                    }
                    continue;
                }

                let ax = x.abs();
                let le_s2 = ax.cmple(sqrt2);

                if <$vec>::mask_all_true(le_s2) {
                    let s = ax.fmadd(ax, one.neg());
                    let erf_z = x.mul(inv_sqrt2).mul(cheb_clenshaw_f32(&C01, s));
                    half.fmadd(erf_z, half).store_chunk(d_chunk);
                    continue;
                }

                let ax_c = <$vec>::select(le_s2, sqrt2, ax);
                let z = ax_c.mul(inv_sqrt2);
                let ex = erfcx_pos_vec_f32(z);
                let x2_hi = ax_c.mul(ax_c);
                let x2_lo = ax_c.fmadd(ax_c, x2_hi.neg());
                let e_q = exp_core_f32(<$vec>::splat(-0.25).mul(x2_hi));
                let e_lo = one.sub(half.mul(x2_lo));
                let tail = half.mul(e_q).mul(ex.mul(e_lo)).mul(e_q);
                let res_tail = <$vec>::select(x.cmplt(zero), tail, one.sub(tail));

                if <$vec>::mask_all_true(ax.cmpgt(sqrt2)) {
                    res_tail.store_chunk(d_chunk);
                } else {
                    let s = ax.fmadd(ax, one.neg());
                    let erf_z = x.mul(inv_sqrt2).mul(cheb_clenshaw_f32(&C01, s));
                    let res_mid = half.fmadd(erf_z, half);
                    <$vec>::select(le_s2, res_mid, res_tail).store_chunk(d_chunk);
                }
            }

            for (&s, d) in sr.iter().zip(dr) {
                *d = crate::elem::scalar::normal_cdf_edge_f32(s);
            }
        }

        $(#[$tf])?
        #[inline]
        fn eval_poly_f32(coeffs: &[f32; 8], r: $vec) -> $vec {
            let mut acc = <$vec>::splat(coeffs[7]);

            for &c in coeffs[..7].iter().rev() {
                acc = acc.fmadd(r, <$vec>::splat(c));
            }

            acc
        }

        $(#[$tf])?
        #[inline]
        $vis fn normal_inv_cdf_f32(src: &[f32], dst: &mut [f32]) {
            const A: [f32; 8] = [
                3.387_133,
                1.331_416_6e2,
                1.971_591e3,
                1.373_169_3e4,
                4.592_195_3e4,
                6.726_577e4,
                3.343_057_4e4,
                2.509_081e3,
            ];
            const B: [f32; 8] = [
                1.0,
                4.231_333e1,
                6.871_87e2,
                5.394_196e3,
                2.121_379_5e4,
                3.930_789_5e4,
                2.872_908_6e4,
                5.226_495e3,
            ];
            const C: [f32; 8] = [
                1.423_437_1,
                4.630_337_7,
                5.769_497_4,
                3.647_848_4,
                1.270_458_2,
                2.417_807_3e-1,
                2.272_384_5e-2,
                7.745_45e-4,
            ];
            const D: [f32; 8] = [
                1.0,
                2.053_191_7,
                1.676_384_8,
                6.897_673_6e-1,
                1.481_039_8e-1,
                1.519_866_7e-2,
                5.475_938e-4,
                1.050_750_1e-9,
            ];
            const E: [f32; 8] = [
                6.657_904_6,
                5.463_785,
                1.784_826_5,
                2.965_605_7e-1,
                2.653_219e-2,
                1.242_660_9e-3,
                2.711_555_6e-5,
                2.010_334_4e-7,
            ];
            const F: [f32; 8] = [
                1.0,
                5.998_322e-1,
                1.369_298_8e-1,
                1.487_536_1e-2,
                7.868_691_4e-4,
                1.846_318_4e-5,
                1.421_511_8e-7,
                2.044_263e-15,
            ];

            assert_eq!(src.len(), dst.len());

            let (sc, sr) = src.as_chunks::<{ <$vec>::LANES }>();
            let (dc, dr) = dst.as_chunks_mut::<{ <$vec>::LANES }>();
            let zero = <$vec>::splat(0.0);
            let half = <$vec>::splat(0.5);
            let one = <$vec>::splat(1.0);
            let min_p = <$vec>::splat(f32::MIN_POSITIVE);
            let max_p = <$vec>::splat(1.0 - f32::EPSILON);

            for (s_chunk, d_chunk) in sc.iter().zip(dc) {
                let p = <$vec>::load_chunk(s_chunk);
                let in_open = <$vec>::mask_and(p.cmpge(min_p), p.cmple(max_p));

                if !<$vec>::mask_all_true(in_open) {
                    for i in 0..<$vec>::LANES {
                        d_chunk[i] = crate::elem::scalar::normal_inv_cdf_edge_f32(s_chunk[i]);
                    }
                    continue;
                }

                let q = p.sub(half);
                let aq = q.abs();
                let is_central = aq.cmple(<$vec>::splat(0.425));

                if <$vec>::mask_all_true(is_central) {
                    let r = q.neg().fmadd(q, <$vec>::splat(0.180_625));
                    let res = q.mul(eval_poly_f32(&A, r)).div(eval_poly_f32(&B, r));
                    res.store_chunk(d_chunk);
                    continue;
                }

                let tail_p = <$vec>::select(q.cmplt(zero), p, one.sub(p));
                let r = ln_core_f32(tail_p).neg().sqrt();
                let mid_tail = r.cmple(<$vec>::splat(5.0));
                let r_mid = r.sub(<$vec>::splat(1.6));
                let r_far = r.sub(<$vec>::splat(5.0));

                let val_mid = eval_poly_f32(&C, r_mid).div(eval_poly_f32(&D, r_mid));
                let val_far = eval_poly_f32(&E, r_far).div(eval_poly_f32(&F, r_far));
                let mag_tail = <$vec>::select(mid_tail, val_mid, val_far);
                let res_tail = mag_tail.copysign(q);

                if <$vec>::mask_all_true(aq.cmpgt(<$vec>::splat(0.425))) {
                    res_tail.store_chunk(d_chunk);
                } else {
                    let rc = q.neg().fmadd(q, <$vec>::splat(0.180_625));
                    let res_c = q.mul(eval_poly_f32(&A, rc)).div(eval_poly_f32(&B, rc));
                    <$vec>::select(is_central, res_c, res_tail).store_chunk(d_chunk);
                }
            }

            for (&s, d) in sr.iter().zip(dr) {
                *d = crate::elem::scalar::normal_inv_cdf_edge_f32(s);
            }
        }
    };
}
