//! Single-source-of-truth in-register elementary and compact-model math macros
//! shared by all SIMD lane backends (`portable`, `neon`, `x86_64`, `wasm`).
//!
//! Every polynomial, range reduction, and constant matches [`broomstick_core::math`]
//! and [`crate::elem`] bit-for-bit (`<= 1 ULP`), with cold per-lane edge fallbacks
//! delegating to `<f64 as BranchlessReal>` / `<f32 as BranchlessReal>`.

/// Implement in-register `f64` elementary and compact-model ops for a lane vector type
/// providing primitive register helpers (`LANES`, `splat`, `from_array`, `to_array`,
/// `add`, `sub`, `mul`, `div`, `fmadd`, `sqrt`, `neg`, `abs`, `copysign`,
/// `round_nearest`, `exp2_int`, `frexp_sqrt2`, `sin_cos_quadrant`, `cmplt`, `cmple`,
/// `cmpgt`, `cmpge`, `cmpeq`, `mask_and`, `mask_all_true`, `select`).
#[allow(unused_macros)]
macro_rules! impl_lane_elem_f64 {
    ($vec:ty $(, #[$tf:meta])?) => {
        impl $vec {
            const EXP_LIMIT: f64 = 708.0;
            const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
            const LN2_LO: f64 = f64::from_bits(0x3d2e_f357_93c7_6730);
            const LOG2_E: f64 = core::f64::consts::LOG2_E;
            const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
            const PIO2_2: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
            const PIO2_3: f64 = f64::from_bits(0x3ba3_198a_2e03_7073);
            const FRAC_2_PI: f64 = core::f64::consts::FRAC_2_PI;
            const TRIG_LIMIT: f64 = 524_288.0;
            const HYPOT_LO: f64 = f64::from_bits((1023 - 450) << 52);
            const HYPOT_HI: f64 = f64::from_bits((1023 + 450) << 52);

            $(#[$tf])?
            #[inline]
            fn exp_m1_poly(r: Self) -> Self {
                let r2 = r.raw_mul(r);
                let r4 = r2.raw_mul(r2);
                let r8 = r4.raw_mul(r4);

                let p01 = r.raw_fmadd(Self::raw_splat(1.0 / 6.0), Self::raw_splat(0.5));
                let p23 = r.raw_fmadd(Self::raw_splat(1.0 / 120.0), Self::raw_splat(1.0 / 24.0));
                let p45 = r.raw_fmadd(Self::raw_splat(1.0 / 5_040.0), Self::raw_splat(1.0 / 720.0));
                let p67 = r.raw_fmadd(
                    Self::raw_splat(1.0 / 362_880.0),
                    Self::raw_splat(1.0 / 40_320.0),
                );
                let p89 = r.raw_fmadd(
                    Self::raw_splat(1.0 / 39_916_800.0),
                    Self::raw_splat(1.0 / 3_628_800.0),
                );
                let pab = r.raw_fmadd(
                    Self::raw_splat(1.0 / 6_227_020_800.0),
                    Self::raw_splat(1.0 / 479_001_600.0),
                );
                let pcd = r.raw_fmadd(
                    Self::raw_splat(1.0 / 1_307_674_368_000.0),
                    Self::raw_splat(1.0 / 87_178_291_200.0),
                );

                let q0 = r2.raw_fmadd(p23, p01);
                let q1 = r2.raw_fmadd(p67, p45);
                let q2 = r2.raw_fmadd(pab, p89);
                let q = r8.raw_fmadd(r4.raw_fmadd(pcd, q2), r4.raw_fmadd(q1, q0));

                r2.raw_fmadd(q, r)
            }

            $(#[$tf])?
            #[inline]
            fn exp_core(self) -> Self {
                let k = self
                    .raw_mul(Self::raw_splat(Self::LOG2_E))
                    .raw_round_nearest();
                let nk = k.raw_neg();
                let r = nk.raw_fmadd(
                    Self::raw_splat(Self::LN2_LO),
                    nk.raw_fmadd(Self::raw_splat(Self::LN2_HI), self),
                );
                let poly = Self::raw_splat(1.0).raw_add(Self::exp_m1_poly(r));

                poly.raw_mul(Self::raw_exp2_int(k))
            }

            $(#[$tf])?
            #[inline]
            fn expm1_core(self, ax: Self) -> Self {
                let small_bound = Self::raw_splat(0.55);
                let zero = Self::raw_splat(0.0);
                let one = Self::raw_splat(1.0);
                let neg_one = Self::raw_splat(-1.0);
                let k_lo = Self::raw_splat(-54.0);
                let k_hi = Self::raw_splat(54.0);

                let is_small = ax.raw_cmple(small_bound);
                let k_raw = self
                    .raw_mul(Self::raw_splat(Self::LOG2_E))
                    .raw_round_nearest();
                let k = Self::raw_select(is_small, zero, k_raw);
                let nk = k.raw_neg();
                let r_red = nk.raw_fmadd(
                    Self::raw_splat(Self::LN2_LO),
                    nk.raw_fmadd(Self::raw_splat(Self::LN2_HI), self),
                );
                let r = Self::raw_select(is_small, self, r_red);
                let p = Self::exp_m1_poly(r);
                let s = Self::raw_exp2_int(k);

                let mid = s.raw_fmadd(p, s.raw_sub(one));
                let hi = s.raw_fmadd(p, s);
                let big = Self::raw_select(
                    k.raw_cmple(k_lo),
                    neg_one,
                    Self::raw_select(k.raw_cmpge(k_hi), hi, mid),
                );

                Self::raw_select(self.raw_cmpeq(zero), self, Self::raw_select(is_small, p, big))
            }

            $(#[$tf])?
            #[inline]
            fn ln_m_poly(z: Self) -> Self {
                let z2 = z.raw_mul(z);
                let z4 = z2.raw_mul(z2);

                let p01 = z.raw_fmadd(Self::raw_splat(1.0 / 5.0), Self::raw_splat(1.0 / 3.0));
                let p23 = z.raw_fmadd(Self::raw_splat(1.0 / 9.0), Self::raw_splat(1.0 / 7.0));
                let p45 = z.raw_fmadd(Self::raw_splat(1.0 / 13.0), Self::raw_splat(1.0 / 11.0));
                let p67 = z.raw_fmadd(Self::raw_splat(1.0 / 17.0), Self::raw_splat(1.0 / 15.0));
                let p89 = z.raw_fmadd(Self::raw_splat(1.0 / 21.0), Self::raw_splat(1.0 / 19.0));

                let q0 = z2.raw_fmadd(p23, p01);
                let q1 = z2.raw_fmadd(p67, p45);

                Self::raw_splat(2.0)
                    .raw_mul(z)
                    .raw_mul(z4.raw_fmadd(z4.raw_fmadd(p89, q1), q0))
            }

            $(#[$tf])?
            #[inline]
            fn ln_core(self) -> Self {
                let (ef, m) = self.raw_frexp_sqrt2();
                let f = m.raw_sub(Self::raw_splat(1.0));
                let s = f.raw_div(Self::raw_splat(2.0).raw_add(f));
                let poly = Self::ln_m_poly(s.raw_mul(s));
                let hfsq = Self::raw_splat(0.5).raw_mul(f).raw_mul(f);
                let corr = ef.raw_fmadd(Self::raw_splat(Self::LN2_LO), s.raw_mul(hfsq.raw_add(poly)));

                ef.raw_fmadd(Self::raw_splat(Self::LN2_HI), f.raw_sub(hfsq.raw_sub(corr)))
            }

            $(#[$tf])?
            #[inline]
            fn ln_1p_core(self) -> Self {
                let ax = self.raw_abs();
                let is_small = ax.raw_cmple(Self::raw_splat(0.29));
                let one = Self::raw_splat(1.0);
                let zero = Self::raw_splat(0.0);

                if Self::raw_mask_all(is_small) {
                    let s = self.raw_div(Self::raw_splat(2.0).raw_add(self));
                    let poly = Self::ln_m_poly(s.raw_mul(s));
                    let hfsq = Self::raw_splat(0.5).raw_mul(self).raw_mul(self);
                    let corr = s.raw_mul(hfsq.raw_add(poly));
                    let res = self.raw_sub(hfsq.raw_sub(corr));

                    return Self::raw_select(self.raw_cmpeq(zero), self, res);
                }

                let u_raw = one.raw_add(self);
                let u = Self::raw_select(is_small, one, u_raw);
                let (ef_gen, m_gen) = u.raw_frexp_sqrt2();
                let ef = Self::raw_select(is_small, zero, ef_gen);
                let f = Self::raw_select(is_small, self, m_gen.raw_sub(one));

                let big = ax.raw_cmpge(one);
                let c = Self::raw_select(
                    big,
                    self.raw_sub(u_raw).raw_add(one),
                    one.raw_sub(u_raw).raw_add(self),
                );
                let c_over_u = Self::raw_select(is_small, zero, c.raw_div(u));

                let s = f.raw_div(Self::raw_splat(2.0).raw_add(f));
                let poly = Self::ln_m_poly(s.raw_mul(s));
                let hfsq = Self::raw_splat(0.5).raw_mul(f).raw_mul(f);
                let corr = ef
                    .raw_fmadd(Self::raw_splat(Self::LN2_LO), s.raw_mul(hfsq.raw_add(poly)))
                    .raw_add(c_over_u);

                let res = ef.raw_fmadd(Self::raw_splat(Self::LN2_HI), f.raw_sub(hfsq.raw_sub(corr)));

                Self::raw_select(self.raw_cmpeq(zero), self, res)
            }

            $(#[$tf])?
            #[inline]
            fn sin_cos_core(self) -> (Self, Self) {
                let zero = Self::raw_splat(0.0);
                let k = self
                    .raw_mul(Self::raw_splat(Self::FRAC_2_PI))
                    .raw_round_nearest();
                let nk = k.raw_neg();
                let r_red = nk.raw_fmadd(
                    Self::raw_splat(Self::PIO2_3),
                    nk.raw_fmadd(
                        Self::raw_splat(Self::PIO2_2),
                        nk.raw_fmadd(Self::raw_splat(Self::PIO2_1), self),
                    ),
                );
                let r = Self::raw_select(k.raw_cmpeq(zero), self, r_red);

                let r2 = r.raw_mul(r);
                let r4 = r2.raw_mul(r2);
                let r8 = r4.raw_mul(r4);

                let s01 = r2.raw_fmadd(Self::raw_splat(1.0 / 120.0), Self::raw_splat(-1.0 / 6.0));
                let s23 = r2.raw_fmadd(
                    Self::raw_splat(1.0 / 362_880.0),
                    Self::raw_splat(-1.0 / 5_040.0),
                );
                let s45 = r2.raw_fmadd(
                    Self::raw_splat(1.0 / 6_227_020_800.0),
                    Self::raw_splat(-1.0 / 39_916_800.0),
                );
                let s67 = r2.raw_fmadd(
                    Self::raw_splat(1.0 / 355_687_428_096_000.0),
                    Self::raw_splat(-1.0 / 1_307_674_368_000.0),
                );
                let ps = r8.raw_fmadd(r4.raw_fmadd(s67, s45), r4.raw_fmadd(s23, s01));
                let s = r.raw_mul(r2).raw_fmadd(ps, r);

                let c01 = r2.raw_fmadd(Self::raw_splat(-1.0 / 720.0), Self::raw_splat(1.0 / 24.0));
                let c23 = r2.raw_fmadd(
                    Self::raw_splat(-1.0 / 3_628_800.0),
                    Self::raw_splat(1.0 / 40_320.0),
                );
                let c45 = r2.raw_fmadd(
                    Self::raw_splat(-1.0 / 87_178_291_200.0),
                    Self::raw_splat(1.0 / 479_001_600.0),
                );
                let c6 = Self::raw_splat(1.0 / 20_922_789_888_000.0);
                let pc = r8.raw_fmadd(r4.raw_fmadd(c6, c45), r4.raw_fmadd(c23, c01));
                let c = r4.raw_fmadd(pc, r2.raw_fmadd(Self::raw_splat(-0.5), Self::raw_splat(1.0)));

                let (sin_raw, cos_v) = Self::raw_sin_cos_quadrant(k, s, c);
                let sin_v = Self::raw_select(self.raw_cmpeq(zero), self, sin_raw);

                (sin_v, cos_v)
            }

            $(#[$tf])?
            #[inline]
            fn tanh_small_mag(axs: Self) -> Self {
                let one = Self::raw_splat(1.0);
                let z = axs.raw_mul(axs);
                let p = z.raw_fmadd(
                    z.raw_fmadd(
                        z.raw_fmadd(
                            Self::raw_splat(-4.933_338_266_671_6e-7),
                            Self::raw_splat(-0.000_293_040_293_040_293_04),
                        ),
                        Self::raw_splat(-0.022_222_222_222_222_223),
                    ),
                    Self::raw_splat(-1.0 / 3.0),
                );
                let q = z.raw_fmadd(
                    z.raw_fmadd(
                        z.raw_fmadd(
                            z.raw_fmadd(
                                Self::raw_splat(4.933_338_266_671_6e-7),
                                Self::raw_splat(0.000_310_800_310_800_310_8),
                            ),
                            Self::raw_splat(0.025_641_025_641_025_64),
                        ),
                        Self::raw_splat(0.466_666_666_666_666_7),
                    ),
                    one,
                );

                axs.raw_mul(z).raw_fmadd(p.raw_div(q), axs)
            }

            $(#[$tf])?
            #[inline]
            fn lane_exp(self) -> Self {
                if Self::raw_mask_all(self.raw_abs().raw_cmple(Self::raw_splat(Self::EXP_LIMIT))) {
                    return self.exp_core();
                }

                let arr = self.raw_to_array();
                Self::raw_from_array(arr.map(broomstick_core::math::exp_f64))
            }

            $(#[$tf])?
            #[inline]
            fn lane_exp_m1(self) -> Self {
                let ax = self.raw_abs();

                if Self::raw_mask_all(ax.raw_cmple(Self::raw_splat(Self::EXP_LIMIT))) {
                    return self.expm1_core(ax);
                }

                let arr = self.raw_to_array();
                Self::raw_from_array(arr.map(broomstick_core::math::expm1_f64))
            }

            $(#[$tf])?
            #[inline]
            fn lane_exp_expm1(self) -> (Self, Self) {
                let ax = self.raw_abs();

                if Self::raw_mask_all(ax.raw_cmple(Self::raw_splat(Self::EXP_LIMIT))) {
                    let small_bound = Self::raw_splat(0.55);
                    let zero = Self::raw_splat(0.0);
                    let one = Self::raw_splat(1.0);
                    let neg_one = Self::raw_splat(-1.0);
                    let k_lo = Self::raw_splat(-54.0);
                    let k_hi = Self::raw_splat(54.0);

                    let is_small = ax.raw_cmple(small_bound);
                    let k_raw = self
                        .raw_mul(Self::raw_splat(Self::LOG2_E))
                        .raw_round_nearest();
                    let k = Self::raw_select(is_small, zero, k_raw);
                    let nk = k.raw_neg();
                    let r_red = nk.raw_fmadd(
                        Self::raw_splat(Self::LN2_LO),
                        nk.raw_fmadd(Self::raw_splat(Self::LN2_HI), self),
                    );
                    let r = Self::raw_select(is_small, self, r_red);
                    let p = Self::exp_m1_poly(r);
                    let s = Self::raw_exp2_int(k);

                    let exp_val = one.raw_add(p).raw_mul(s);
                    let mid = s.raw_fmadd(p, s.raw_sub(one));
                    let hi = s.raw_fmadd(p, s);
                    let big = Self::raw_select(
                        k.raw_cmple(k_lo),
                        neg_one,
                        Self::raw_select(k.raw_cmpge(k_hi), hi, mid),
                    );
                    let expm1_val = Self::raw_select(
                        self.raw_cmpeq(zero),
                        self,
                        Self::raw_select(is_small, p, big),
                    );

                    return (exp_val, expm1_val);
                }

                let arr = self.raw_to_array();
                let mut e = [0.0_f64; Self::RAW_LANES];
                let mut m = [0.0_f64; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    let (ei, mi) = <f64 as broomstick_core::BranchlessReal>::exp_expm1(arr[i]);
                    e[i] = ei;
                    m[i] = mi;
                }

                (Self::raw_from_array(e), Self::raw_from_array(m))
            }

            $(#[$tf])?
            #[inline]
            fn lane_ln(self) -> Self {
                let lo = Self::raw_splat(f64::MIN_POSITIVE);
                let hi = Self::raw_splat(f64::MAX);
                let fast = Self::raw_mask_and(self.raw_cmpge(lo), self.raw_cmple(hi));

                if Self::raw_mask_all(fast) {
                    return self.ln_core();
                }

                let arr = self.raw_to_array();
                Self::raw_from_array(arr.map(broomstick_core::math::ln_f64))
            }

            $(#[$tf])?
            #[inline]
            fn lane_ln_1p(self) -> Self {
                let lo = Self::raw_splat(-1.0);
                let hi = Self::raw_splat(1.0e300);
                let fast = Self::raw_mask_and(self.raw_cmpgt(lo), self.raw_cmple(hi));

                if Self::raw_mask_all(fast) {
                    return self.ln_1p_core();
                }

                let arr = self.raw_to_array();
                Self::raw_from_array(arr.map(broomstick_core::math::ln_1p_f64))
            }

            $(#[$tf])?
            #[inline]
            fn lane_tanh(self) -> Self {
                let zero = Self::raw_splat(0.0);
                let one = Self::raw_splat(1.0);
                let two = Self::raw_splat(2.0);
                let small_bound = Self::raw_splat(0.6);
                let sat_bound = Self::raw_splat(20.0);

                let ax = self.raw_abs();
                let is_small = ax.raw_cmple(small_bound);

                if Self::raw_mask_all(is_small) {
                    return Self::tanh_small_mag(ax).raw_copysign(self);
                }

                let is_sat = ax.raw_cmpge(sat_bound);

                if Self::raw_mask_all(ax.raw_cmpgt(small_bound)) {
                    let u = Self::raw_select(is_sat, zero, two.raw_mul(ax));
                    let e = u.exp_core();
                    let med_mag = one.raw_sub(two.raw_div(e.raw_add(one)));
                    let mag = Self::raw_select(is_sat, one, med_mag);

                    return mag.raw_copysign(self);
                }

                let axs = Self::raw_select(is_small, ax, zero);
                let small_mag = Self::tanh_small_mag(axs);
                let u = Self::raw_select(is_sat, zero, two.raw_mul(ax));
                let e = u.exp_core();
                let med_mag = one.raw_sub(two.raw_div(e.raw_add(one)));
                let mag = Self::raw_select(is_small, small_mag, Self::raw_select(is_sat, one, med_mag));
                let signed = mag.raw_copysign(self);

                Self::raw_select(self.raw_cmpeq(self), signed, self)
            }

            $(#[$tf])?
            #[inline]
            fn lane_tanh_sech2(self) -> (Self, Self) {
                let ax = self.raw_abs();

                if Self::raw_mask_all(ax.raw_cmple(Self::raw_splat(350.0))) {
                    let zero = Self::raw_splat(0.0);
                    let one = Self::raw_splat(1.0);
                    let two = Self::raw_splat(2.0);
                    let four = Self::raw_splat(4.0);
                    let small_bound = Self::raw_splat(0.6);
                    let is_small = ax.raw_cmple(small_bound);

                    if Self::raw_mask_all(is_small) {
                        let t = Self::tanh_small_mag(ax).raw_copysign(self);
                        let s2 = t.raw_neg().raw_fmadd(t, one);

                        return (t, s2);
                    }

                    let u = Self::raw_select(is_small, zero, two.raw_mul(ax).raw_neg());
                    let (e_hi, e_lo) = u.exp_core_hi_lo();

                    let d_hi = one.raw_add(e_hi);
                    let d_lo = one.raw_sub(d_hi).raw_add(e_hi).raw_add(e_lo);

                    let n_hi = one.raw_sub(e_hi);
                    let n_lo = one.raw_sub(n_hi).raw_sub(e_hi).raw_sub(e_lo);
                    let qt = n_hi.raw_div(d_hi);
                    let nqt = qt.raw_neg();
                    let rem_t = nqt.raw_fmadd(d_hi, n_hi).raw_add(nqt.raw_fmadd(d_lo, n_lo));
                    let t_big = qt.raw_add(rem_t.raw_div(d_hi)).raw_copysign(self);

                    let d2_hi = d_hi.raw_mul(d_hi);
                    let d2_lo = d_hi
                        .raw_fmadd(d_hi, d2_hi.raw_neg())
                        .raw_add(two.raw_mul(d_hi).raw_mul(d_lo));
                    let num_hi = four.raw_mul(e_hi);
                    let num_lo = four.raw_mul(e_lo);
                    let qs = num_hi.raw_div(d2_hi);
                    let nqs = qs.raw_neg();
                    let rem_s = nqs
                        .raw_fmadd(d2_hi, num_hi)
                        .raw_add(nqs.raw_fmadd(d2_lo, num_lo));
                    let s2_big = qs.raw_add(rem_s.raw_div(d2_hi));

                    if Self::raw_mask_all(ax.raw_cmpgt(small_bound)) {
                        return (t_big, s2_big);
                    }

                    let axs = Self::raw_select(is_small, ax, zero);
                    let t_small = Self::tanh_small_mag(axs).raw_copysign(self);
                    let s2_small = t_small.raw_neg().raw_fmadd(t_small, one);

                    return (
                        Self::raw_select(is_small, t_small, t_big),
                        Self::raw_select(is_small, s2_small, s2_big),
                    );
                }

                let arr = self.raw_to_array();
                let mut t = [0.0_f64; Self::RAW_LANES];
                let mut s2 = [0.0_f64; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    let (ti, s2i) = <f64 as broomstick_core::BranchlessReal>::tanh_sech2(arr[i]);
                    t[i] = ti;
                    s2[i] = s2i;
                }

                (Self::raw_from_array(t), Self::raw_from_array(s2))
            }

            $(#[$tf])?
            #[inline]
            fn lane_sin_cos(self) -> (Self, Self) {
                if Self::raw_mask_all(self.raw_abs().raw_cmple(Self::raw_splat(Self::TRIG_LIMIT))) {
                    return self.sin_cos_core();
                }

                let arr = self.raw_to_array();
                let mut s = [0.0_f64; Self::RAW_LANES];
                let mut c = [0.0_f64; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    let (sv, cv) = broomstick_core::math::sin_cos_f64(arr[i]);
                    s[i] = sv;
                    c[i] = cv;
                }

                (Self::raw_from_array(s), Self::raw_from_array(c))
            }

            $(#[$tf])?
            #[inline]
            fn lane_va_limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
                if x_max.is_finite() && x_max.abs() <= Self::EXP_LIMIT {
                    let lo = Self::raw_splat(-Self::EXP_LIMIT);
                    let hi = Self::raw_splat(1.0e299);
                    let fast = Self::raw_mask_and(self.raw_cmpge(lo), self.raw_cmple(hi));

                    if Self::raw_mask_all(fast) {
                        let v_xmax = Self::raw_splat(x_max);
                        let in_exp = self.raw_cmple(v_xmax);

                        if Self::raw_mask_all(in_exp) {
                            let e = self.exp_core();
                            return (e, e);
                        }

                        let em_dd = broomstick_core::DoubleDouble::from(x_max).exp();
                        let v_em_hi = Self::raw_splat(em_dd.rounded());
                        let v_em_lo = Self::raw_splat(em_dd.lo());
                        let zero = Self::raw_splat(0.0);
                        let two = Self::raw_splat(2.0);
                        let exp_lim = Self::raw_splat(Self::EXP_LIMIT);

                        let x_exp = Self::raw_select(in_exp, self, zero);
                        let exp_val = x_exp.exp_core();

                        let u = Self::raw_select(in_exp, zero, self.raw_sub(v_xmax));
                        let u_small = u.raw_cmple(exp_lim);
                        let u_exp = Self::raw_select(u_small, u, zero);
                        let (eu_hi_raw, eu_lo_raw) = u_exp.raw_neg().exp_core_hi_lo();
                        let eu_hi = Self::raw_select(u_small, eu_hi_raw, zero);
                        let eu_lo = Self::raw_select(u_small, eu_lo_raw, zero);

                        let two_u = two.raw_mul(u);
                        let pv_hi = two_u.raw_add(eu_hi);
                        let pv_lo = Self::raw_select(
                            two_u.raw_cmpge(eu_hi),
                            two_u.raw_sub(pv_hi).raw_add(eu_hi),
                            eu_hi.raw_sub(pv_hi).raw_add(two_u),
                        )
                        .raw_add(eu_lo);

                        let pd_hi = two.raw_sub(eu_hi);
                        let pd_lo = two.raw_sub(pd_hi).raw_sub(eu_hi).raw_sub(eu_lo);

                        let tail_val = v_em_hi.raw_fmadd(
                            pv_hi,
                            v_em_hi.raw_fmadd(pv_lo, v_em_lo.raw_mul(pv_hi)),
                        );
                        let tail_der = v_em_hi.raw_fmadd(
                            pd_hi,
                            v_em_hi.raw_fmadd(pd_lo, v_em_lo.raw_mul(pd_hi)),
                        );

                        return (
                            Self::raw_select(in_exp, exp_val, tail_val),
                            Self::raw_select(in_exp, exp_val, tail_der),
                        );
                    }
                }

                let arr = self.raw_to_array();
                let mut v = [0.0_f64; Self::RAW_LANES];
                let mut d = [0.0_f64; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    let (vi, di) =
                        <f64 as broomstick_core::BranchlessReal>::va_limexp_with_deriv(
                            arr[i], x_max,
                        );
                    v[i] = vi;
                    d[i] = di;
                }

                (Self::raw_from_array(v), Self::raw_from_array(d))
            }

            $(#[$tf])?
            #[inline]
            fn lane_limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
                if x_max.is_finite() && x_max.abs() <= Self::EXP_LIMIT {
                    let lo = Self::raw_splat(-Self::EXP_LIMIT);
                    let hi = Self::raw_splat(f64::MAX);
                    let fast = Self::raw_mask_and(self.raw_cmpge(lo), self.raw_cmple(hi));

                    if Self::raw_mask_all(fast) {
                        let v_xmax = Self::raw_splat(x_max);
                        let in_exp = self.raw_cmple(v_xmax);

                        if Self::raw_mask_all(in_exp) {
                            let e = self.exp_core();
                            return (e, e);
                        }

                        let em_dd = broomstick_core::DoubleDouble::from(x_max).exp();
                        let v_em_hi = Self::raw_splat(em_dd.rounded());
                        let v_em_lo = Self::raw_splat(em_dd.lo());
                        let zero = Self::raw_splat(0.0);
                        let half = Self::raw_splat(0.5);
                        let one = Self::raw_splat(1.0);
                        let three_halves = Self::raw_splat(1.5);

                        let x_exp = Self::raw_select(in_exp, self, zero);
                        let exp_val = x_exp.exp_core();
                        let d = Self::raw_select(in_exp, zero, self.raw_sub(v_xmax));
                        let p = one.raw_add(d);
                        let frac = d.raw_div(p);
                        let poly_val = half.raw_mul(d).raw_fmadd(frac, p);
                        let tail_val = v_em_hi.raw_fmadd(poly_val, v_em_lo.raw_mul(poly_val));

                        let inv_p = one.raw_div(p);
                        let poly_der = half.raw_neg().raw_fmadd(inv_p.raw_mul(inv_p), three_halves);
                        let tail_der = v_em_hi.raw_fmadd(poly_der, v_em_lo.raw_mul(poly_der));

                        return (
                            Self::raw_select(in_exp, exp_val, tail_val),
                            Self::raw_select(in_exp, exp_val, tail_der),
                        );
                    }
                }

                let arr = self.raw_to_array();
                let mut v = [0.0_f64; Self::RAW_LANES];
                let mut d = [0.0_f64; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    let (vi, di) = <f64 as broomstick_core::BranchlessReal>::limexp_with_deriv(
                        arr[i], x_max,
                    );
                    v[i] = vi;
                    d[i] = di;
                }

                (Self::raw_from_array(v), Self::raw_from_array(d))
            }

            $(#[$tf])?
            #[inline]
            fn exp_core_hi_lo(self) -> (Self, Self) {
                let one = Self::raw_splat(1.0);
                let k = self
                    .raw_mul(Self::raw_splat(Self::LOG2_E))
                    .raw_round_nearest();
                let nk = k.raw_neg();
                let r = nk.raw_fmadd(
                    Self::raw_splat(Self::LN2_LO),
                    nk.raw_fmadd(Self::raw_splat(Self::LN2_HI), self),
                );
                let p = Self::exp_m1_poly(r);
                let poly = one.raw_add(p);
                let poly_err = one.raw_sub(poly).raw_add(p);
                let scale = Self::raw_exp2_int(k);

                (poly.raw_mul(scale), poly_err.raw_mul(scale))
            }

            $(#[$tf])?
            #[inline]
            fn lane_softplus_sigmoid(self) -> (Self, Self) {
                let ax = self.raw_abs();

                if Self::raw_mask_all(ax.raw_cmple(Self::raw_splat(Self::EXP_LIMIT))) {
                    let zero = Self::raw_splat(0.0);
                    let one = Self::raw_splat(1.0);
                    let (e_hi, e_lo) = ax.raw_neg().exp_core_hi_lo();
                    let ln_term = e_hi.ln_1p_core();
                    let pos = self.raw_cmpge(zero);
                    let sp = Self::raw_select(pos, self, zero).raw_add(ln_term);

                    let d_hi = one.raw_add(e_hi);
                    let d_lo = one.raw_sub(d_hi).raw_add(e_hi).raw_add(e_lo);
                    let num_hi = Self::raw_select(pos, one, e_hi);
                    let num_lo = Self::raw_select(pos, zero, e_lo);
                    let q = num_hi.raw_div(d_hi);
                    let nq = q.raw_neg();
                    let rem = nq.raw_fmadd(d_hi, num_hi).raw_add(nq.raw_fmadd(d_lo, num_lo));
                    let sig = q.raw_add(rem.raw_div(d_hi));

                    return (sp, sig);
                }

                let arr = self.raw_to_array();
                let mut sp = [0.0_f64; Self::RAW_LANES];
                let mut sig = [0.0_f64; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    let (spi, sigi) = <f64 as broomstick_core::BranchlessReal>::softplus_sigmoid(arr[i]);
                    sp[i] = spi;
                    sig[i] = sigi;
                }

                (Self::raw_from_array(sp), Self::raw_from_array(sig))
            }

            $(#[$tf])?
            #[inline]
            fn lane_smooth_abs_vec(self, eps: Self) -> Self {
                let ax = self.raw_abs();
                let ae = eps.raw_abs();
                let ge = ax.raw_cmpge(ae);
                let hi = Self::raw_select(ge, ax, ae);
                let lo = Self::raw_select(ge, ae, ax);
                let lo_lim = Self::raw_splat(Self::HYPOT_LO);
                let hi_lim = Self::raw_splat(Self::HYPOT_HI);
                let safe = Self::raw_mask_and(
                    Self::raw_mask_and(hi.raw_cmpge(lo_lim), hi.raw_cmple(hi_lim)),
                    Self::raw_mask_and(lo.raw_cmple(hi_lim), lo.raw_cmpeq(lo)),
                );

                if Self::raw_mask_all(safe) {
                    let h2 = hi.raw_mul(hi);
                    let h2_err = hi.raw_fmadd(hi, h2.raw_neg());
                    let l2 = lo.raw_mul(lo);
                    let l2_err = lo.raw_fmadd(lo, l2.raw_neg());
                    let sum = h2.raw_add(l2);
                    let sum_err = h2.raw_sub(sum).raw_add(l2).raw_add(h2_err.raw_add(l2_err));
                    let s = sum.raw_sqrt();
                    let rem = s.raw_neg().raw_fmadd(s, sum).raw_add(sum_err);

                    return s.raw_add(rem.raw_div(s.raw_add(s)));
                }

                let arr = self.raw_to_array();
                let earr = eps.raw_to_array();
                let mut out = [0.0_f64; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    out[i] = <f64 as broomstick_core::BranchlessReal>::smooth_abs_vec(
                        arr[i], earr[i],
                    );
                }

                Self::raw_from_array(out)
            }

            $(#[$tf])?
            #[inline]
            fn lane_smooth_abs(self, eps: f64) -> Self {
                self.lane_smooth_abs_vec(Self::raw_splat(eps))
            }
        }
    };
}

/// Implement in-register `f32` elementary and compact-model ops for a lane vector type.
#[allow(unused_macros)]
macro_rules! impl_lane_elem_f32 {
    ($vec:ty $(, #[$tf:meta])?) => {
        impl $vec {
            const EXP_LIMIT: f32 = 87.0;
            const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
            const LN2_LO: f32 = f32::from_bits(0x35bf_be8e);
            const LN2_LO2: f32 = f32::from_bits(0x2977_9abd);
            const LOG2_E: f32 = core::f32::consts::LOG2_E;
            const PIO2_1: f32 = f32::from_bits(0x3fc9_0800);
            const PIO2_2: f32 = f32::from_bits(0x397b_5000);
            const PIO2_3: f32 = f32::from_bits(0x3288_85a3);
            const FRAC_2_PI: f32 = core::f32::consts::FRAC_2_PI;
            const TRIG_LIMIT: f32 = 2_048.0;
            const HYPOT_LO: f32 = f32::from_bits((127 - 50) << 23);
            const HYPOT_HI: f32 = f32::from_bits((127 + 50) << 23);

            $(#[$tf])?
            #[inline]
            fn exp_m1_poly(r: Self) -> Self {
                let r2 = r.raw_mul(r);
                let r4 = r2.raw_mul(r2);

                let p01 = r.raw_fmadd(Self::raw_splat(1.0 / 6.0), Self::raw_splat(0.5));
                let p23 = r.raw_fmadd(Self::raw_splat(1.0 / 120.0), Self::raw_splat(1.0 / 24.0));
                let p45 = r.raw_fmadd(Self::raw_splat(1.0 / 5_040.0), Self::raw_splat(1.0 / 720.0));
                let p67 = r.raw_fmadd(
                    Self::raw_splat(1.0 / 362_880.0),
                    Self::raw_splat(1.0 / 40_320.0),
                );

                let q = r4.raw_fmadd(r2.raw_fmadd(p67, p45), r2.raw_fmadd(p23, p01));

                r2.raw_fmadd(q, r)
            }

            $(#[$tf])?
            #[inline]
            fn exp_core(self) -> Self {
                let k = self
                    .raw_mul(Self::raw_splat(Self::LOG2_E))
                    .raw_round_nearest();
                let nk = k.raw_neg();
                let r = nk.raw_fmadd(
                    Self::raw_splat(Self::LN2_LO2),
                    nk.raw_fmadd(
                        Self::raw_splat(Self::LN2_LO),
                        nk.raw_fmadd(Self::raw_splat(Self::LN2_HI), self),
                    ),
                );
                let poly = Self::raw_splat(1.0).raw_add(Self::exp_m1_poly(r));

                poly.raw_mul(Self::raw_exp2_int(k))
            }

            $(#[$tf])?
            #[inline]
            fn expm1_core(self, ax: Self) -> Self {
                let small_bound = Self::raw_splat(0.55);
                let zero = Self::raw_splat(0.0);
                let one = Self::raw_splat(1.0);
                let neg_one = Self::raw_splat(-1.0);
                let k_lo = Self::raw_splat(-25.0);
                let k_hi = Self::raw_splat(25.0);

                let is_small = ax.raw_cmple(small_bound);
                let k_raw = self
                    .raw_mul(Self::raw_splat(Self::LOG2_E))
                    .raw_round_nearest();
                let k = Self::raw_select(is_small, zero, k_raw);
                let nk = k.raw_neg();
                let r_red = nk.raw_fmadd(
                    Self::raw_splat(Self::LN2_LO2),
                    nk.raw_fmadd(
                        Self::raw_splat(Self::LN2_LO),
                        nk.raw_fmadd(Self::raw_splat(Self::LN2_HI), self),
                    ),
                );
                let r = Self::raw_select(is_small, self, r_red);
                let p = Self::exp_m1_poly(r);
                let s = Self::raw_exp2_int(k);

                let mid = s.raw_fmadd(p, s.raw_sub(one));
                let hi = s.raw_fmadd(p, s);
                let big = Self::raw_select(
                    k.raw_cmple(k_lo),
                    neg_one,
                    Self::raw_select(k.raw_cmpge(k_hi), hi, mid),
                );

                Self::raw_select(self.raw_cmpeq(zero), self, Self::raw_select(is_small, p, big))
            }

            $(#[$tf])?
            #[inline]
            fn ln_m_poly(z: Self) -> Self {
                let z2 = z.raw_mul(z);
                let p01 = z.raw_fmadd(Self::raw_splat(1.0 / 5.0), Self::raw_splat(1.0 / 3.0));
                let p23 = z.raw_fmadd(Self::raw_splat(1.0 / 9.0), Self::raw_splat(1.0 / 7.0));

                Self::raw_splat(2.0).raw_mul(z).raw_mul(z2.raw_fmadd(p23, p01))
            }

            $(#[$tf])?
            #[inline]
            fn ln_core(self) -> Self {
                let (ef, m) = self.raw_frexp_sqrt2();
                let f = m.raw_sub(Self::raw_splat(1.0));
                let s = f.raw_div(Self::raw_splat(2.0).raw_add(f));
                let poly = Self::ln_m_poly(s.raw_mul(s));
                let hfsq = Self::raw_splat(0.5).raw_mul(f).raw_mul(f);
                let corr = ef.raw_fmadd(Self::raw_splat(Self::LN2_LO), s.raw_mul(hfsq.raw_add(poly)));

                ef.raw_fmadd(Self::raw_splat(Self::LN2_HI), f.raw_sub(hfsq.raw_sub(corr)))
            }

            $(#[$tf])?
            #[inline]
            fn ln_1p_core(self) -> Self {
                let ax = self.raw_abs();
                let is_small = ax.raw_cmple(Self::raw_splat(0.29));
                let one = Self::raw_splat(1.0);
                let zero = Self::raw_splat(0.0);

                if Self::raw_mask_all(is_small) {
                    let s = self.raw_div(Self::raw_splat(2.0).raw_add(self));
                    let poly = Self::ln_m_poly(s.raw_mul(s));
                    let hfsq = Self::raw_splat(0.5).raw_mul(self).raw_mul(self);
                    let corr = s.raw_mul(hfsq.raw_add(poly));
                    let res = self.raw_sub(hfsq.raw_sub(corr));

                    return Self::raw_select(self.raw_cmpeq(zero), self, res);
                }

                let u_raw = one.raw_add(self);
                let u = Self::raw_select(is_small, one, u_raw);
                let (ef_gen, m_gen) = u.raw_frexp_sqrt2();
                let ef = Self::raw_select(is_small, zero, ef_gen);
                let f = Self::raw_select(is_small, self, m_gen.raw_sub(one));

                let big = ax.raw_cmpge(one);
                let c = Self::raw_select(
                    big,
                    self.raw_sub(u_raw).raw_add(one),
                    one.raw_sub(u_raw).raw_add(self),
                );
                let c_over_u = Self::raw_select(is_small, zero, c.raw_div(u));

                let s = f.raw_div(Self::raw_splat(2.0).raw_add(f));
                let poly = Self::ln_m_poly(s.raw_mul(s));
                let hfsq = Self::raw_splat(0.5).raw_mul(f).raw_mul(f);
                let corr = ef
                    .raw_fmadd(Self::raw_splat(Self::LN2_LO), s.raw_mul(hfsq.raw_add(poly)))
                    .raw_add(c_over_u);

                let res = ef.raw_fmadd(Self::raw_splat(Self::LN2_HI), f.raw_sub(hfsq.raw_sub(corr)));

                Self::raw_select(self.raw_cmpeq(zero), self, res)
            }

            $(#[$tf])?
            #[inline]
            fn sin_cos_core(self) -> (Self, Self) {
                let zero = Self::raw_splat(0.0);
                let k = self
                    .raw_mul(Self::raw_splat(Self::FRAC_2_PI))
                    .raw_round_nearest();
                let nk = k.raw_neg();
                let r_red = nk.raw_fmadd(
                    Self::raw_splat(Self::PIO2_3),
                    nk.raw_fmadd(
                        Self::raw_splat(Self::PIO2_2),
                        nk.raw_fmadd(Self::raw_splat(Self::PIO2_1), self),
                    ),
                );
                let r = Self::raw_select(k.raw_cmpeq(zero), self, r_red);

                let r2 = r.raw_mul(r);
                let r4 = r2.raw_mul(r2);

                let s01 = r2.raw_fmadd(Self::raw_splat(1.0 / 120.0), Self::raw_splat(-1.0 / 6.0));
                let s23 = r2.raw_fmadd(
                    Self::raw_splat(1.0 / 362_880.0),
                    Self::raw_splat(-1.0 / 5_040.0),
                );
                let s = r.raw_mul(r2).raw_fmadd(r4.raw_fmadd(s23, s01), r);

                let c01 = r2.raw_fmadd(Self::raw_splat(-1.0 / 720.0), Self::raw_splat(1.0 / 24.0));
                let c2 = Self::raw_splat(1.0 / 40_320.0);
                let c = r4.raw_fmadd(
                    r4.raw_fmadd(c2, c01),
                    r2.raw_fmadd(Self::raw_splat(-0.5), Self::raw_splat(1.0)),
                );

                let (sin_raw, cos_v) = Self::raw_sin_cos_quadrant(k, s, c);
                let sin_v = Self::raw_select(self.raw_cmpeq(zero), self, sin_raw);

                (sin_v, cos_v)
            }

            $(#[$tf])?
            #[inline]
            fn tanh_small_mag(axs: Self) -> Self {
                let one = Self::raw_splat(1.0);
                let z = axs.raw_mul(axs);
                let p = z.raw_fmadd(Self::raw_splat(-2.0 / 135.0), Self::raw_splat(-1.0 / 3.0));
                let q = z.raw_fmadd(
                    z.raw_fmadd(Self::raw_splat(1.0 / 63.0), Self::raw_splat(4.0 / 9.0)),
                    one,
                );

                axs.raw_mul(z).raw_fmadd(p.raw_div(q), axs)
            }

            $(#[$tf])?
            #[inline]
            fn lane_exp(self) -> Self {
                if Self::raw_mask_all(self.raw_abs().raw_cmple(Self::raw_splat(Self::EXP_LIMIT))) {
                    return self.exp_core();
                }

                let arr = self.raw_to_array();
                Self::raw_from_array(arr.map(broomstick_core::math::exp_f32))
            }

            $(#[$tf])?
            #[inline]
            fn lane_exp_m1(self) -> Self {
                let ax = self.raw_abs();

                if Self::raw_mask_all(ax.raw_cmple(Self::raw_splat(Self::EXP_LIMIT))) {
                    return self.expm1_core(ax);
                }

                let arr = self.raw_to_array();
                Self::raw_from_array(arr.map(broomstick_core::math::expm1_f32))
            }

            $(#[$tf])?
            #[inline]
            fn lane_exp_expm1(self) -> (Self, Self) {
                let ax = self.raw_abs();

                if Self::raw_mask_all(ax.raw_cmple(Self::raw_splat(Self::EXP_LIMIT))) {
                    let small_bound = Self::raw_splat(0.55);
                    let zero = Self::raw_splat(0.0);
                    let one = Self::raw_splat(1.0);
                    let neg_one = Self::raw_splat(-1.0);
                    let k_lo = Self::raw_splat(-25.0);
                    let k_hi = Self::raw_splat(25.0);

                    let is_small = ax.raw_cmple(small_bound);
                    let k_raw = self
                        .raw_mul(Self::raw_splat(Self::LOG2_E))
                        .raw_round_nearest();
                    let k = Self::raw_select(is_small, zero, k_raw);
                    let nk = k.raw_neg();
                    let r_red = nk.raw_fmadd(
                        Self::raw_splat(Self::LN2_LO2),
                        nk.raw_fmadd(
                            Self::raw_splat(Self::LN2_LO),
                            nk.raw_fmadd(Self::raw_splat(Self::LN2_HI), self),
                        ),
                    );
                    let r = Self::raw_select(is_small, self, r_red);
                    let p = Self::exp_m1_poly(r);
                    let s = Self::raw_exp2_int(k);

                    let exp_val = one.raw_add(p).raw_mul(s);
                    let mid = s.raw_fmadd(p, s.raw_sub(one));
                    let hi = s.raw_fmadd(p, s);
                    let big = Self::raw_select(
                        k.raw_cmple(k_lo),
                        neg_one,
                        Self::raw_select(k.raw_cmpge(k_hi), hi, mid),
                    );
                    let expm1_val = Self::raw_select(
                        self.raw_cmpeq(zero),
                        self,
                        Self::raw_select(is_small, p, big),
                    );

                    return (exp_val, expm1_val);
                }

                let arr = self.raw_to_array();
                let mut e = [0.0_f32; Self::RAW_LANES];
                let mut m = [0.0_f32; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    let (ei, mi) = <f32 as broomstick_core::BranchlessReal>::exp_expm1(arr[i]);
                    e[i] = ei;
                    m[i] = mi;
                }

                (Self::raw_from_array(e), Self::raw_from_array(m))
            }

            $(#[$tf])?
            #[inline]
            fn lane_ln(self) -> Self {
                let lo = Self::raw_splat(f32::MIN_POSITIVE);
                let hi = Self::raw_splat(f32::MAX);
                let fast = Self::raw_mask_and(self.raw_cmpge(lo), self.raw_cmple(hi));

                if Self::raw_mask_all(fast) {
                    return self.ln_core();
                }

                let arr = self.raw_to_array();
                Self::raw_from_array(arr.map(broomstick_core::math::ln_f32))
            }

            $(#[$tf])?
            #[inline]
            fn lane_ln_1p(self) -> Self {
                let lo = Self::raw_splat(-1.0);
                let hi = Self::raw_splat(1.0e37);
                let fast = Self::raw_mask_and(self.raw_cmpgt(lo), self.raw_cmple(hi));

                if Self::raw_mask_all(fast) {
                    return self.ln_1p_core();
                }

                let arr = self.raw_to_array();
                Self::raw_from_array(arr.map(broomstick_core::math::ln_1p_f32))
            }

            $(#[$tf])?
            #[inline]
            fn lane_tanh(self) -> Self {
                let zero = Self::raw_splat(0.0);
                let one = Self::raw_splat(1.0);
                let two = Self::raw_splat(2.0);
                let small_bound = Self::raw_splat(0.6);
                let sat_bound = Self::raw_splat(10.0);

                let ax = self.raw_abs();
                let is_small = ax.raw_cmple(small_bound);

                if Self::raw_mask_all(is_small) {
                    return Self::tanh_small_mag(ax).raw_copysign(self);
                }

                let is_sat = ax.raw_cmpge(sat_bound);

                if Self::raw_mask_all(ax.raw_cmpgt(small_bound)) {
                    let u = Self::raw_select(is_sat, zero, two.raw_mul(ax));
                    let e = u.exp_core();
                    let med_mag = one.raw_sub(two.raw_div(e.raw_add(one)));
                    let mag = Self::raw_select(is_sat, one, med_mag);

                    return mag.raw_copysign(self);
                }

                let axs = Self::raw_select(is_small, ax, zero);
                let small_mag = Self::tanh_small_mag(axs);
                let u = Self::raw_select(is_sat, zero, two.raw_mul(ax));
                let e = u.exp_core();
                let med_mag = one.raw_sub(two.raw_div(e.raw_add(one)));
                let mag = Self::raw_select(is_small, small_mag, Self::raw_select(is_sat, one, med_mag));
                let signed = mag.raw_copysign(self);

                Self::raw_select(self.raw_cmpeq(self), signed, self)
            }

            $(#[$tf])?
            #[inline]
            fn lane_tanh_sech2(self) -> (Self, Self) {
                let ax = self.raw_abs();

                if Self::raw_mask_all(ax.raw_cmple(Self::raw_splat(43.0))) {
                    let zero = Self::raw_splat(0.0);
                    let one = Self::raw_splat(1.0);
                    let two = Self::raw_splat(2.0);
                    let four = Self::raw_splat(4.0);
                    let small_bound = Self::raw_splat(0.6);
                    let is_small = ax.raw_cmple(small_bound);

                    if Self::raw_mask_all(is_small) {
                        let t = Self::tanh_small_mag(ax).raw_copysign(self);
                        let s2 = t.raw_neg().raw_fmadd(t, one);

                        return (t, s2);
                    }

                    let u = Self::raw_select(is_small, zero, two.raw_mul(ax).raw_neg());
                    let (e_hi, e_lo) = u.exp_core_hi_lo();

                    let d_hi = one.raw_add(e_hi);
                    let d_lo = one.raw_sub(d_hi).raw_add(e_hi).raw_add(e_lo);

                    let n_hi = one.raw_sub(e_hi);
                    let n_lo = one.raw_sub(n_hi).raw_sub(e_hi).raw_sub(e_lo);
                    let qt = n_hi.raw_div(d_hi);
                    let nqt = qt.raw_neg();
                    let rem_t = nqt.raw_fmadd(d_hi, n_hi).raw_add(nqt.raw_fmadd(d_lo, n_lo));
                    let t_big = qt.raw_add(rem_t.raw_div(d_hi)).raw_copysign(self);

                    let d2_hi = d_hi.raw_mul(d_hi);
                    let d2_lo = d_hi
                        .raw_fmadd(d_hi, d2_hi.raw_neg())
                        .raw_add(two.raw_mul(d_hi).raw_mul(d_lo));
                    let num_hi = four.raw_mul(e_hi);
                    let num_lo = four.raw_mul(e_lo);
                    let qs = num_hi.raw_div(d2_hi);
                    let nqs = qs.raw_neg();
                    let rem_s = nqs
                        .raw_fmadd(d2_hi, num_hi)
                        .raw_add(nqs.raw_fmadd(d2_lo, num_lo));
                    let s2_big = qs.raw_add(rem_s.raw_div(d2_hi));

                    if Self::raw_mask_all(ax.raw_cmpgt(small_bound)) {
                        return (t_big, s2_big);
                    }

                    let axs = Self::raw_select(is_small, ax, zero);
                    let t_small = Self::tanh_small_mag(axs).raw_copysign(self);
                    let s2_small = t_small.raw_neg().raw_fmadd(t_small, one);

                    return (
                        Self::raw_select(is_small, t_small, t_big),
                        Self::raw_select(is_small, s2_small, s2_big),
                    );
                }

                let arr = self.raw_to_array();
                let mut t = [0.0_f32; Self::RAW_LANES];
                let mut s2 = [0.0_f32; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    let (ti, s2i) = <f32 as broomstick_core::BranchlessReal>::tanh_sech2(arr[i]);
                    t[i] = ti;
                    s2[i] = s2i;
                }

                (Self::raw_from_array(t), Self::raw_from_array(s2))
            }

            $(#[$tf])?
            #[inline]
            fn lane_sin_cos(self) -> (Self, Self) {
                if Self::raw_mask_all(self.raw_abs().raw_cmple(Self::raw_splat(Self::TRIG_LIMIT))) {
                    return self.sin_cos_core();
                }

                let arr = self.raw_to_array();
                let mut s = [0.0_f32; Self::RAW_LANES];
                let mut c = [0.0_f32; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    let (sv, cv) = broomstick_core::math::sin_cos_f32(arr[i]);
                    s[i] = sv;
                    c[i] = cv;
                }

                (Self::raw_from_array(s), Self::raw_from_array(c))
            }

            $(#[$tf])?
            #[inline]
            fn lane_va_limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
                let xm = x_max as f32;

                if xm.is_finite() && xm.abs() <= Self::EXP_LIMIT {
                    let lo = Self::raw_splat(-Self::EXP_LIMIT);
                    let hi = Self::raw_splat(1.0e36);
                    let fast = Self::raw_mask_and(self.raw_cmpge(lo), self.raw_cmple(hi));

                    if Self::raw_mask_all(fast) {
                        let v_xmax = Self::raw_splat(xm);
                        let in_exp = self.raw_cmple(v_xmax);

                        if Self::raw_mask_all(in_exp) {
                            let e = self.exp_core();
                            return (e, e);
                        }

                        let em64 = broomstick_core::math::exp_f64(f64::from(xm));
                        let em_hi_s = em64 as f32;
                        let em_lo_s = (em64 - f64::from(em_hi_s)) as f32;
                        let v_em_hi = Self::raw_splat(em_hi_s);
                        let v_em_lo = Self::raw_splat(em_lo_s);
                        let zero = Self::raw_splat(0.0);
                        let two = Self::raw_splat(2.0);
                        let exp_lim = Self::raw_splat(Self::EXP_LIMIT);

                        let x_exp = Self::raw_select(in_exp, self, zero);
                        let exp_val = x_exp.exp_core();

                        let u = Self::raw_select(in_exp, zero, self.raw_sub(v_xmax));
                        let u_small = u.raw_cmple(exp_lim);
                        let u_exp = Self::raw_select(u_small, u, zero);
                        let (eu_hi_raw, eu_lo_raw) = u_exp.raw_neg().exp_core_hi_lo();
                        let eu_hi = Self::raw_select(u_small, eu_hi_raw, zero);
                        let eu_lo = Self::raw_select(u_small, eu_lo_raw, zero);

                        let two_u = two.raw_mul(u);
                        let pv_hi = two_u.raw_add(eu_hi);
                        let pv_lo = Self::raw_select(
                            two_u.raw_cmpge(eu_hi),
                            two_u.raw_sub(pv_hi).raw_add(eu_hi),
                            eu_hi.raw_sub(pv_hi).raw_add(two_u),
                        )
                        .raw_add(eu_lo);

                        let pd_hi = two.raw_sub(eu_hi);
                        let pd_lo = two.raw_sub(pd_hi).raw_sub(eu_hi).raw_sub(eu_lo);

                        let tail_val = v_em_hi.raw_fmadd(
                            pv_hi,
                            v_em_hi.raw_fmadd(pv_lo, v_em_lo.raw_mul(pv_hi)),
                        );
                        let tail_der = v_em_hi.raw_fmadd(
                            pd_hi,
                            v_em_hi.raw_fmadd(pd_lo, v_em_lo.raw_mul(pd_hi)),
                        );

                        return (
                            Self::raw_select(in_exp, exp_val, tail_val),
                            Self::raw_select(in_exp, exp_val, tail_der),
                        );
                    }
                }

                let arr = self.raw_to_array();
                let mut v = [0.0_f32; Self::RAW_LANES];
                let mut d = [0.0_f32; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    let (vi, di) =
                        <f32 as broomstick_core::BranchlessReal>::va_limexp_with_deriv(
                            arr[i], x_max,
                        );
                    v[i] = vi;
                    d[i] = di;
                }

                (Self::raw_from_array(v), Self::raw_from_array(d))
            }

            $(#[$tf])?
            #[inline]
            fn lane_limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
                let xm = x_max as f32;

                if xm.is_finite() && xm.abs() <= Self::EXP_LIMIT {
                    let lo = Self::raw_splat(-Self::EXP_LIMIT);
                    let hi = Self::raw_splat(f32::MAX);
                    let fast = Self::raw_mask_and(self.raw_cmpge(lo), self.raw_cmple(hi));

                    if Self::raw_mask_all(fast) {
                        let v_xmax = Self::raw_splat(xm);
                        let in_exp = self.raw_cmple(v_xmax);

                        if Self::raw_mask_all(in_exp) {
                            let e = self.exp_core();
                            return (e, e);
                        }

                        let v_em = Self::raw_splat(broomstick_core::math::exp_f32(xm));
                        let zero = Self::raw_splat(0.0);
                        let half = Self::raw_splat(0.5);
                        let one = Self::raw_splat(1.0);
                        let three_halves = Self::raw_splat(1.5);

                        let x_exp = Self::raw_select(in_exp, self, zero);
                        let exp_val = x_exp.exp_core();
                        let d = Self::raw_select(in_exp, zero, self.raw_sub(v_xmax));
                        let p = one.raw_add(d);
                        let frac = d.raw_div(p);
                        let poly_val = half.raw_mul(d).raw_fmadd(frac, p);
                        let tail_val = v_em.raw_mul(poly_val);

                        let inv_p = one.raw_div(p);
                        let poly_der = half.raw_neg().raw_fmadd(inv_p.raw_mul(inv_p), three_halves);
                        let tail_der = v_em.raw_mul(poly_der);

                        return (
                            Self::raw_select(in_exp, exp_val, tail_val),
                            Self::raw_select(in_exp, exp_val, tail_der),
                        );
                    }
                }

                let arr = self.raw_to_array();
                let mut v = [0.0_f32; Self::RAW_LANES];
                let mut d = [0.0_f32; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    let (vi, di) = <f32 as broomstick_core::BranchlessReal>::limexp_with_deriv(
                        arr[i], x_max,
                    );
                    v[i] = vi;
                    d[i] = di;
                }

                (Self::raw_from_array(v), Self::raw_from_array(d))
            }

            $(#[$tf])?
            #[inline]
            fn exp_core_hi_lo(self) -> (Self, Self) {
                let one = Self::raw_splat(1.0);
                let k = self
                    .raw_mul(Self::raw_splat(Self::LOG2_E))
                    .raw_round_nearest();
                let nk = k.raw_neg();
                let r = nk.raw_fmadd(
                    Self::raw_splat(Self::LN2_LO2),
                    nk.raw_fmadd(
                        Self::raw_splat(Self::LN2_LO),
                        nk.raw_fmadd(Self::raw_splat(Self::LN2_HI), self),
                    ),
                );
                let p = Self::exp_m1_poly(r);
                let poly = one.raw_add(p);
                let poly_err = one.raw_sub(poly).raw_add(p);
                let scale = Self::raw_exp2_int(k);

                (poly.raw_mul(scale), poly_err.raw_mul(scale))
            }

            $(#[$tf])?
            #[inline]
            fn lane_softplus_sigmoid(self) -> (Self, Self) {
                let ax = self.raw_abs();

                if Self::raw_mask_all(ax.raw_cmple(Self::raw_splat(Self::EXP_LIMIT))) {
                    let zero = Self::raw_splat(0.0);
                    let one = Self::raw_splat(1.0);
                    let (e_hi, e_lo) = ax.raw_neg().exp_core_hi_lo();
                    let ln_term = e_hi.ln_1p_core();
                    let pos = self.raw_cmpge(zero);
                    let sp = Self::raw_select(pos, self, zero).raw_add(ln_term);

                    let d_hi = one.raw_add(e_hi);
                    let d_lo = one.raw_sub(d_hi).raw_add(e_hi).raw_add(e_lo);
                    let num_hi = Self::raw_select(pos, one, e_hi);
                    let num_lo = Self::raw_select(pos, zero, e_lo);
                    let q = num_hi.raw_div(d_hi);
                    let nq = q.raw_neg();
                    let rem = nq.raw_fmadd(d_hi, num_hi).raw_add(nq.raw_fmadd(d_lo, num_lo));
                    let sig = q.raw_add(rem.raw_div(d_hi));

                    return (sp, sig);
                }

                let arr = self.raw_to_array();
                let mut sp = [0.0_f32; Self::RAW_LANES];
                let mut sig = [0.0_f32; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    let (spi, sigi) = <f32 as broomstick_core::BranchlessReal>::softplus_sigmoid(arr[i]);
                    sp[i] = spi;
                    sig[i] = sigi;
                }

                (Self::raw_from_array(sp), Self::raw_from_array(sig))
            }

            $(#[$tf])?
            #[inline]
            fn lane_smooth_abs_vec(self, eps: Self) -> Self {
                let ax = self.raw_abs();
                let ae = eps.raw_abs();
                let ge = ax.raw_cmpge(ae);
                let hi = Self::raw_select(ge, ax, ae);
                let lo = Self::raw_select(ge, ae, ax);
                let lo_lim = Self::raw_splat(Self::HYPOT_LO);
                let hi_lim = Self::raw_splat(Self::HYPOT_HI);
                let safe = Self::raw_mask_and(
                    Self::raw_mask_and(hi.raw_cmpge(lo_lim), hi.raw_cmple(hi_lim)),
                    Self::raw_mask_and(lo.raw_cmple(hi_lim), lo.raw_cmpeq(lo)),
                );

                if Self::raw_mask_all(safe) {
                    let h2 = hi.raw_mul(hi);
                    let h2_err = hi.raw_fmadd(hi, h2.raw_neg());
                    let l2 = lo.raw_mul(lo);
                    let l2_err = lo.raw_fmadd(lo, l2.raw_neg());
                    let sum = h2.raw_add(l2);
                    let sum_err = h2.raw_sub(sum).raw_add(l2).raw_add(h2_err.raw_add(l2_err));
                    let s = sum.raw_sqrt();
                    let rem = s.raw_neg().raw_fmadd(s, sum).raw_add(sum_err);

                    return s.raw_add(rem.raw_div(s.raw_add(s)));
                }

                let arr = self.raw_to_array();
                let earr = eps.raw_to_array();
                let mut out = [0.0_f32; Self::RAW_LANES];

                for i in 0..Self::RAW_LANES {
                    out[i] = <f32 as broomstick_core::BranchlessReal>::smooth_abs_vec(
                        arr[i], earr[i],
                    );
                }

                Self::raw_from_array(out)
            }

            $(#[$tf])?
            #[inline]
            fn lane_smooth_abs(self, eps: f64) -> Self {
                self.lane_smooth_abs_vec(Self::raw_splat(eps as f32))
            }
        }
    };
}

/// Generate a composite 2× or 4× wider lane vector & mask from a base hardware vector.
#[allow(unused_macros)]
macro_rules! impl_composite_lanes {
    (@reduce_sum 2, $arr:expr) => {
        $arr[0].reduce_sum() + $arr[1].reduce_sum()
    };
    (@reduce_sum 4, $arr:expr) => {
        ($arr[0].reduce_sum() + $arr[1].reduce_sum())
            + ($arr[2].reduce_sum() + $arr[3].reduce_sum())
    };
    (
        vec = $vec:ident,
        mask = $mask:ident,
        base = $base:ty,
        base_mask = $bmask:ty,
        scalar = $scalar:ty,
        base_lanes = $bl:literal,
        parts = $parts:tt,
        total_lanes = $total:literal,
        doc_vec = $doc_vec:expr,
        doc_mask = $doc_mask:expr $(,)?
    ) => {
        #[doc = $doc_mask]
        #[derive(Clone, Copy)]
        pub struct $mask(pub(crate) [$bmask; $parts]);

        impl $mask {
            /// Construct a lane mask from a boolean array.
            #[inline]
            #[must_use]
            pub fn from_array(lanes: [bool; $total]) -> Self {
                Self(core::array::from_fn(|p| {
                    let mut chunk = [false; $bl];
                    let base = p * $bl;

                    for j in 0..$bl {
                        chunk[j] = lanes[base + j];
                    }

                    <$bmask>::from_array(chunk)
                }))
            }

            /// Extract lane booleans into a fixed-size array.
            #[inline]
            #[must_use]
            pub fn to_array(self) -> [bool; $total] {
                let mut out = [false; $total];

                for p in 0..$parts {
                    let chunk = self.0[p].to_array();
                    let base = p * $bl;

                    for j in 0..$bl {
                        out[base + j] = chunk[j];
                    }
                }

                out
            }
        }

        impl core::fmt::Debug for $mask {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_tuple(stringify!($mask))
                    .field(&self.to_array())
                    .finish()
            }
        }

        impl PartialEq for $mask {
            #[inline]
            fn eq(&self, other: &Self) -> bool {
                self.to_array() == other.to_array()
            }
        }

        impl Eq for $mask {}

        impl core::ops::BitAnd for $mask {
            type Output = Self;

            #[inline(always)]
            fn bitand(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] & rhs.0[i]))
            }
        }

        impl core::ops::BitOr for $mask {
            type Output = Self;

            #[inline(always)]
            fn bitor(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] | rhs.0[i]))
            }
        }

        impl core::ops::BitXor for $mask {
            type Output = Self;

            #[inline(always)]
            fn bitxor(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] ^ rhs.0[i]))
            }
        }

        impl core::ops::Not for $mask {
            type Output = Self;

            #[inline(always)]
            fn not(self) -> Self {
                Self(core::array::from_fn(|i| !self.0[i]))
            }
        }

        impl broomstick_core::BranchlessMask for $mask {
            #[inline(always)]
            fn all(self) -> bool {
                let mut acc = self.0[0];

                for i in 1..$parts {
                    acc = acc & self.0[i];
                }

                acc.all()
            }

            #[inline(always)]
            fn any(self) -> bool {
                let mut acc = self.0[0];

                for i in 1..$parts {
                    acc = acc | self.0[i];
                }

                acc.any()
            }
        }

        #[doc = $doc_vec]
        #[derive(Clone, Copy)]
        pub struct $vec(pub(crate) [$base; $parts]);

        impl $vec {
            /// Compile-time lane count.
            pub const LANES: usize = $total;

            /// Broadcast a single scalar across all lanes.
            #[inline(always)]
            #[must_use]
            pub fn splat(value: $scalar) -> Self {
                Self([<$base>::splat(value); $parts])
            }

            /// Construct a lane vector from a fixed-size array.
            #[inline(always)]
            #[must_use]
            pub fn from_array(array: [$scalar; $total]) -> Self {
                Self(core::array::from_fn(|p| {
                    let mut chunk = [0.0 as $scalar; $bl];
                    let base = p * $bl;

                    for j in 0..$bl {
                        chunk[j] = array[base + j];
                    }

                    <$base>::from_array(chunk)
                }))
            }

            /// Extract all lanes into a fixed-size array.
            #[inline(always)]
            #[must_use]
            pub fn to_array(self) -> [$scalar; $total] {
                let mut out = [0.0 as $scalar; $total];

                for p in 0..$parts {
                    let chunk = self.0[p].to_array();
                    let base = p * $bl;

                    for j in 0..$bl {
                        out[base + j] = chunk[j];
                    }
                }

                out
            }
        }

        impl Default for $vec {
            #[inline(always)]
            fn default() -> Self {
                Self::splat(0.0 as $scalar)
            }
        }

        impl core::fmt::Debug for $vec {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_tuple(stringify!($vec))
                    .field(&self.to_array())
                    .finish()
            }
        }

        impl PartialEq for $vec {
            #[inline]
            fn eq(&self, other: &Self) -> bool {
                self.to_array() == other.to_array()
            }
        }

        impl core::ops::Add for $vec {
            type Output = Self;

            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] + rhs.0[i]))
            }
        }

        impl core::ops::Sub for $vec {
            type Output = Self;

            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] - rhs.0[i]))
            }
        }

        impl core::ops::Mul for $vec {
            type Output = Self;

            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] * rhs.0[i]))
            }
        }

        impl core::ops::Div for $vec {
            type Output = Self;

            #[inline(always)]
            fn div(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] / rhs.0[i]))
            }
        }

        impl core::ops::Neg for $vec {
            type Output = Self;

            #[inline(always)]
            fn neg(self) -> Self {
                Self(core::array::from_fn(|i| -self.0[i]))
            }
        }

        impl broomstick_core::BranchlessReal for $vec {
            type Mask = $mask;

            #[inline(always)]
            fn constant_like(self, x: f64) -> Self {
                Self::splat(x as $scalar)
            }

            #[inline(always)]
            fn mul_add(self, a: Self, b: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].mul_add(a.0[i], b.0[i])))
            }

            #[inline(always)]
            fn lt(self, rhs: Self) -> $mask {
                $mask(core::array::from_fn(|i| self.0[i].lt(rhs.0[i])))
            }

            #[inline(always)]
            fn le(self, rhs: Self) -> $mask {
                $mask(core::array::from_fn(|i| self.0[i].le(rhs.0[i])))
            }

            #[inline(always)]
            fn gt(self, rhs: Self) -> $mask {
                $mask(core::array::from_fn(|i| self.0[i].gt(rhs.0[i])))
            }

            #[inline(always)]
            fn ge(self, rhs: Self) -> $mask {
                $mask(core::array::from_fn(|i| self.0[i].ge(rhs.0[i])))
            }

            #[inline(always)]
            fn select(mask: $mask, if_true: Self, if_false: Self) -> Self {
                Self(core::array::from_fn(|i| {
                    <$base as broomstick_core::BranchlessReal>::select(
                        mask.0[i],
                        if_true.0[i],
                        if_false.0[i],
                    )
                }))
            }

            #[inline(always)]
            fn abs(self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].abs()))
            }

            #[inline(always)]
            fn min(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].min(rhs.0[i])))
            }

            #[inline(always)]
            fn max(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].max(rhs.0[i])))
            }

            #[inline(always)]
            fn sqrt(self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].sqrt()))
            }

            #[inline(always)]
            fn recip(self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].recip()))
            }

            #[inline]
            fn exp(self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].exp()))
            }

            #[inline]
            fn exp_m1(self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].exp_m1()))
            }

            #[inline]
            fn exp_expm1(self) -> (Self, Self) {
                let pairs =
                    core::array::from_fn::<($base, $base), $parts, _>(|i| self.0[i].exp_expm1());
                let e = Self(core::array::from_fn(|i| pairs[i].0));
                let m = Self(core::array::from_fn(|i| pairs[i].1));

                (e, m)
            }

            #[inline]
            fn ln(self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].ln()))
            }

            #[inline]
            fn ln_1p(self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].ln_1p()))
            }

            #[inline]
            fn tanh(self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].tanh()))
            }

            #[inline]
            fn tanh_sech2(self) -> (Self, Self) {
                let pairs =
                    core::array::from_fn::<($base, $base), $parts, _>(|i| self.0[i].tanh_sech2());
                let t = Self(core::array::from_fn(|i| pairs[i].0));
                let s2 = Self(core::array::from_fn(|i| pairs[i].1));

                (t, s2)
            }

            #[inline]
            fn sin_cos(self) -> (Self, Self) {
                let pairs = core::array::from_fn::<($base, $base), $parts, _>(|i| self.0[i].sin_cos());
                let s = Self(core::array::from_fn(|i| pairs[i].0));
                let c = Self(core::array::from_fn(|i| pairs[i].1));

                (s, c)
            }

            #[inline]
            fn limexp(self, x_max: f64) -> Self {
                Self(core::array::from_fn(|i| self.0[i].limexp(x_max)))
            }

            #[inline]
            fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
                let pairs = core::array::from_fn::<($base, $base), $parts, _>(|i| {
                    self.0[i].limexp_with_deriv(x_max)
                });
                let v = Self(core::array::from_fn(|i| pairs[i].0));
                let d = Self(core::array::from_fn(|i| pairs[i].1));

                (v, d)
            }

            #[inline]
            fn va_limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
                let pairs = core::array::from_fn::<($base, $base), $parts, _>(|i| {
                    self.0[i].va_limexp_with_deriv(x_max)
                });
                let v = Self(core::array::from_fn(|i| pairs[i].0));
                let d = Self(core::array::from_fn(|i| pairs[i].1));

                (v, d)
            }

            #[inline]
            fn softplus(self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].softplus()))
            }

            #[inline]
            fn sigmoid(self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].sigmoid()))
            }

            #[inline]
            fn softplus_sigmoid(self) -> (Self, Self) {
                let pairs = core::array::from_fn::<($base, $base), $parts, _>(|i| {
                    self.0[i].softplus_sigmoid()
                });
                let sp = Self(core::array::from_fn(|i| pairs[i].0));
                let sig = Self(core::array::from_fn(|i| pairs[i].1));

                (sp, sig)
            }

            #[inline]
            fn smooth_abs(self, eps: f64) -> Self {
                Self(core::array::from_fn(|i| self.0[i].smooth_abs(eps)))
            }

            #[inline]
            fn smooth_abs_vec(self, eps: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].smooth_abs_vec(eps.0[i])))
            }
        }

        impl crate::lanes::FixedWidthSimd for $vec {
            const LANES: usize = $total;
            type Scalar = $scalar;
            type Array = [$scalar; $total];

            #[inline(always)]
            fn from_array(array: [$scalar; $total]) -> Self {
                Self::from_array(array)
            }

            #[inline(always)]
            fn to_array(self) -> [$scalar; $total] {
                Self::to_array(self)
            }
        }

        impl crate::lanes::SimdVector for $vec {
            type Scalar = $scalar;

            #[inline(always)]
            fn lanes() -> usize {
                $total
            }

            #[inline(always)]
            fn splat(value: $scalar) -> Self {
                Self::splat(value)
            }

            #[inline(always)]
            fn load_unaligned(src: &[$scalar]) -> Self {
                assert!(
                    src.len() >= $total,
                    "load_unaligned requires at least {} elements, got {}",
                    $total,
                    src.len()
                );

                Self(core::array::from_fn(|p| {
                    <$base as crate::lanes::SimdVector>::load_unaligned(&src[p * $bl..])
                }))
            }

            #[inline(always)]
            fn store_unaligned(self, dst: &mut [$scalar]) {
                assert!(
                    dst.len() >= $total,
                    "store_unaligned requires at least {} elements, got {}",
                    $total,
                    dst.len()
                );

                for p in 0..$parts {
                    <$base as crate::lanes::SimdVector>::store_unaligned(
                        self.0[p],
                        &mut dst[p * $bl..],
                    );
                }
            }

            #[inline]
            fn load_masked(src: &[$scalar], active_lanes: usize, fill: $scalar) -> Self {
                let n = active_lanes.min($total).min(src.len());
                let mut buf = [fill; $total];
                buf[..n].copy_from_slice(&src[..n]);

                Self::from_array(buf)
            }

            #[inline]
            fn store_masked(self, dst: &mut [$scalar], active_lanes: usize) {
                let n = active_lanes.min($total).min(dst.len());
                let arr = self.to_array();
                dst[..n].copy_from_slice(&arr[..n]);
            }

            #[inline]
            fn reduce_sum(self) -> $scalar {
                impl_composite_lanes!(@reduce_sum $parts, self.0)
            }

            #[inline]
            fn reduce_min(self) -> $scalar {
                let mut acc = self.0[0];

                for i in 1..$parts {
                    acc = broomstick_core::BranchlessReal::min(acc, self.0[i]);
                }

                acc.reduce_min()
            }

            #[inline]
            fn reduce_max(self) -> $scalar {
                let mut acc = self.0[0];

                for i in 1..$parts {
                    acc = broomstick_core::BranchlessReal::max(acc, self.0[i]);
                }

                acc.reduce_max()
            }
        }
    };
}
