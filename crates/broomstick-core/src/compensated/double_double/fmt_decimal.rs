use core::cmp::Ordering;
use core::fmt::{self, Display, LowerExp, UpperExp, Write as _};

use crate::{Elementary, Float, One, Scaled};

use super::DoubleDouble;

const MAX_DISPLAY_DIGITS: usize = 31;

fn pow10_scaled(mut exp: u32) -> Scaled<DoubleDouble> {
    let mut result = Scaled::from_dd(DoubleDouble::ONE);
    let mut base = Scaled::from_dd(DoubleDouble::from(10.0));

    while exp != 0 {
        if exp & 1 != 0 {
            result = result.wide_product(base);
        }

        exp >>= 1;

        if exp != 0 {
            base = base.wide_product(base);
        }
    }

    result
}

fn normalize_decimal(x: DoubleDouble) -> (DoubleDouble, i32) {
    let lead = if x.hi == 0.0 { x.lo } else { x.hi };
    let mut exp10 = Float::floor(Elementary::log10(lead)) as i32;
    let sx = Scaled::from_dd(x);

    let mut y = match exp10.cmp(&0) {
        Ordering::Greater => sx.wide_quotient(pow10_scaled(exp10 as u32)).to_dd(),
        Ordering::Less => sx.wide_product(pow10_scaled((-exp10) as u32)).to_dd(),
        Ordering::Equal => x,
    };

    let ten = DoubleDouble::from(10.0);

    while y >= ten {
        y /= ten;
        exp10 += 1;
    }

    while y < DoubleDouble::ONE {
        y *= ten;
        exp10 -= 1;
    }

    (y, exp10)
}

fn extract_digits(mut y: DoubleDouble, count: usize) -> ([u8; MAX_DISPLAY_DIGITS], bool) {
    debug_assert!((1..=MAX_DISPLAY_DIGITS).contains(&count));

    let mut digits = [0_u8; MAX_DISPLAY_DIGITS];
    let ten = DoubleDouble::from(10.0);

    for slot in digits.iter_mut().take(count) {
        let mut d = Float::floor(y.hi);

        if d == y.hi && y.lo < 0.0 {
            d -= 1.0;
        }

        let digit = (d as i32).clamp(0, 9) as u8;
        *slot = digit;
        y = (y - DoubleDouble::from(f64::from(digit))) * ten;
    }

    if y < DoubleDouble::from(5.0) {
        return (digits, false);
    }

    for slot in digits[..count].iter_mut().rev() {
        if *slot < 9 {
            *slot += 1;
            return (digits, false);
        }

        *slot = 0;
    }

    digits[0] = 1;

    (digits, true)
}

#[cfg(feature = "alloc")]
type DecimalBuf = alloc::string::String;

#[cfg(not(feature = "alloc"))]
struct DecimalBuf {
    bytes: [u8; 160],
    len: usize,
}

#[cfg(not(feature = "alloc"))]
impl DecimalBuf {
    fn with_capacity(_: usize) -> Self {
        Self {
            bytes: [0; 160],
            len: 0,
        }
    }

    fn push(&mut self, c: char) {
        let mut enc = [0_u8; 4];
        self.push_str(c.encode_utf8(&mut enc));
    }

    fn push_str(&mut self, s: &str) {
        let avail = self.bytes.len().saturating_sub(self.len);
        let n = s.len().min(avail);

        self.bytes[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len]).unwrap_or("")
    }
}

#[cfg(not(feature = "alloc"))]
impl fmt::Write for DecimalBuf {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push_str(s);
        Ok(())
    }
}

#[cfg(not(feature = "alloc"))]
impl core::ops::Deref for DecimalBuf {
    type Target = str;

    fn deref(&self) -> &str {
        self.as_str()
    }
}

fn push_scientific(
    buf: &mut DecimalBuf,
    digits: &[u8],
    exp10: i32,
    prec: Option<usize>,
    marker: char,
) {
    buf.push((b'0' + digits[0]) as char);

    match prec {
        Some(0) => {}
        Some(p) => {
            buf.push('.');

            for i in 0..p {
                let d = digits.get(i + 1).copied().unwrap_or(0);
                buf.push((b'0' + d) as char);
            }
        }
        None => {
            if digits.len() > 1 {
                buf.push('.');

                for &d in &digits[1..] {
                    buf.push((b'0' + d) as char);
                }
            }
        }
    }

    let _ = write!(buf, "{marker}{exp10}");
}

fn push_fixed(buf: &mut DecimalBuf, digits: &[u8], exp10: i32, prec: Option<usize>) {
    if exp10 >= 0 {
        let int_len = (exp10 + 1) as usize;

        for i in 0..int_len {
            let d = digits.get(i).copied().unwrap_or(0);
            buf.push((b'0' + d) as char);
        }

        match prec {
            Some(0) => {}
            Some(p) => {
                buf.push('.');

                for i in 0..p {
                    let d = digits.get(int_len + i).copied().unwrap_or(0);
                    buf.push((b'0' + d) as char);
                }
            }
            None => {
                if digits.len() > int_len {
                    buf.push('.');

                    for &d in &digits[int_len..] {
                        buf.push((b'0' + d) as char);
                    }
                }
            }
        }
    } else {
        buf.push('0');
        let leading_zeros = (-exp10 - 1) as usize;

        match prec {
            Some(0) => {}
            Some(p) => {
                buf.push('.');

                for i in 0..p {
                    let d = if i < leading_zeros {
                        0
                    } else {
                        digits.get(i - leading_zeros).copied().unwrap_or(0)
                    };
                    buf.push((b'0' + d) as char);
                }
            }
            None => {
                buf.push('.');

                for _ in 0..leading_zeros {
                    buf.push('0');
                }

                for &d in digits {
                    buf.push((b'0' + d) as char);
                }
            }
        }
    }
}

impl DoubleDouble {
    pub(super) fn is_nonnegative(self) -> bool {
        if self.hi == 0.0 {
            if self.lo == 0.0 {
                self.hi.is_sign_positive()
            } else {
                self.lo.is_sign_positive()
            }
        } else {
            self.hi.is_sign_positive()
        }
    }

    fn fmt_exp(self, f: &mut fmt::Formatter<'_>, marker: char) -> fmt::Result {
        if !self.hi.is_finite() || (self.hi == 0.0 && self.lo == 0.0) {
            return if marker == 'e' {
                LowerExp::fmt(&self.hi, f)
            } else {
                UpperExp::fmt(&self.hi, f)
            };
        }

        let (y, mut exp10) = normalize_decimal(self.abs());
        let prec = f.precision();
        let count = prec.map_or(MAX_DISPLAY_DIGITS, |p| {
            p.saturating_add(1).min(MAX_DISPLAY_DIGITS)
        });
        let (digits, carried) = extract_digits(y, count);

        if carried {
            exp10 += 1;
        }

        let mut len = count;

        if prec.is_none() {
            while len > 1 && digits[len - 1] == 0 {
                len -= 1;
            }
        }

        let mut buf = DecimalBuf::with_capacity(len + 16);
        push_scientific(&mut buf, &digits[..len], exp10, prec, marker);

        f.pad_integral(self.is_nonnegative(), "", &buf)
    }
}

impl Display for DoubleDouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.hi.is_finite() || (self.hi == 0.0 && self.lo == 0.0) {
            return Display::fmt(&self.hi, f);
        }

        let (y, mut exp10) = normalize_decimal(self.abs());
        let mut buf = DecimalBuf::with_capacity(MAX_DISPLAY_DIGITS + 16);

        if let Some(prec) = f.precision() {
            let needed = i64::from(exp10) + 1 + prec as i64;

            match needed.cmp(&0) {
                Ordering::Less => {
                    buf.push('0');

                    if prec > 0 {
                        buf.push('.');

                        for _ in 0..prec {
                            buf.push('0');
                        }
                    }
                }
                Ordering::Equal => {
                    if y >= DoubleDouble::from(5.0) {
                        if prec == 0 {
                            buf.push('1');
                        } else {
                            buf.push_str("0.");

                            for _ in 1..prec {
                                buf.push('0');
                            }

                            buf.push('1');
                        }
                    } else {
                        buf.push('0');

                        if prec > 0 {
                            buf.push('.');

                            for _ in 0..prec {
                                buf.push('0');
                            }
                        }
                    }
                }
                Ordering::Greater => {
                    let count = (needed as usize).min(MAX_DISPLAY_DIGITS);
                    let (digits, carried) = extract_digits(y, count);

                    if carried {
                        exp10 += 1;
                    }

                    push_fixed(&mut buf, &digits[..count], exp10, Some(prec));
                }
            }
        } else {
            let (digits, carried) = extract_digits(y, MAX_DISPLAY_DIGITS);

            if carried {
                exp10 += 1;
            }

            let mut len = MAX_DISPLAY_DIGITS;

            while len > 1 && digits[len - 1] == 0 {
                len -= 1;
            }

            if (-4..MAX_DISPLAY_DIGITS as i32).contains(&exp10) {
                push_fixed(&mut buf, &digits[..len], exp10, None);
            } else {
                push_scientific(&mut buf, &digits[..len], exp10, None, 'e');
            }
        }

        f.pad_integral(self.is_nonnegative(), "", &buf)
    }
}

impl LowerExp for DoubleDouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_exp(f, 'e')
    }
}

impl UpperExp for DoubleDouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_exp(f, 'E')
    }
}
