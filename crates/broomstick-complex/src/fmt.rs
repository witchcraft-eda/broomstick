use core::fmt::{self, Alignment, Write};

use super::{Complex, Zero};

struct CharCounter(usize);

impl fmt::Write for CharCounter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.0 += s.chars().count();
        Ok(())
    }
}

struct StripMinus<'a, 'b> {
    out: &'a mut fmt::Formatter<'b>,
    stripped: bool,
}

impl fmt::Write for StripMinus<'_, '_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if !self.stripped && !s.is_empty() {
            self.stripped = true;
            self.out.write_str(s.strip_prefix('-').unwrap_or(s))
        } else {
            self.out.write_str(s)
        }
    }
}

fn write_padding(f: &mut fmt::Formatter<'_>, count: usize) -> fmt::Result {
    let fill = f.fill();

    for _ in 0..count {
        f.write_char(fill)?;
    }

    Ok(())
}

macro_rules! cartesian_format {
    ($format:ident, $spec:literal) => {
        impl<Q> fmt::$format for Complex<Q>
        where
            Q: fmt::$format + PartialOrd + Zero + Copy,
        {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                let sign_plus = f.sign_plus();
                let alternate = f.alternate();
                let precision = f.precision();

                let write_unpadded = |out: &mut dyn fmt::Write| -> fmt::Result {
                    match (sign_plus, alternate, precision) {
                        (true, true, Some(p)) => {
                            write!(out, concat!("{:+#.*", $spec, "}"), p, self)
                        }
                        (true, true, None) => write!(out, concat!("{:+#", $spec, "}"), self),
                        (true, false, Some(p)) => {
                            write!(out, concat!("{:+.*", $spec, "}"), p, self)
                        }
                        (true, false, None) => write!(out, concat!("{:+", $spec, "}"), self),
                        (false, true, Some(p)) => {
                            write!(out, concat!("{:#.*", $spec, "}"), p, self)
                        }
                        (false, true, None) => write!(out, concat!("{:#", $spec, "}"), self),
                        (false, false, Some(p)) => {
                            write!(out, concat!("{:.*", $spec, "}"), p, self)
                        }
                        (false, false, None) => write!(out, concat!("{:", $spec, "}"), self),
                    }
                };

                if let Some(width) = f.width() {
                    let mut counter = CharCounter(0);
                    write_unpadded(&mut counter)?;

                    if counter.0 >= width {
                        return write_unpadded(f);
                    }

                    let pad = width - counter.0;
                    let (left, right) = match f.align() {
                        Some(Alignment::Left) => (0, pad),
                        Some(Alignment::Center) => (pad / 2, pad - pad / 2),
                        None | Some(Alignment::Right) => (pad, 0),
                    };

                    write_padding(f, left)?;
                    write_unpadded(f)?;

                    return write_padding(f, right);
                }

                self.re.fmt(f)?;

                let negative = self.im < Q::ZERO;
                f.write_str(if negative { " - " } else { " + " })?;
                let im = if self.im == Q::ZERO { Q::ZERO } else { self.im };

                if negative || sign_plus {
                    // Strip the formatted sign instead of negating a coordinate
                    // whose positive magnitude may not fit in its type.
                    let mut stripped = StripMinus {
                        out: f,
                        stripped: false,
                    };

                    match (alternate, precision) {
                        (true, Some(p)) => write!(stripped, concat!("{:#.*", $spec, "}"), p, im)?,
                        (true, None) => write!(stripped, concat!("{:#", $spec, "}"), im)?,
                        (false, Some(p)) => write!(stripped, concat!("{:.*", $spec, "}"), p, im)?,
                        (false, None) => write!(stripped, concat!("{:", $spec, "}"), im)?,
                    }
                } else {
                    im.fmt(f)?;
                }

                f.write_str("i")
            }
        }
    };
}

cartesian_format!(Display, "");
cartesian_format!(LowerExp, "e");
cartesian_format!(UpperExp, "E");
