use core::fmt::{self, Alignment, Write};

use super::{Complex, Zero};

fn write_padded(f: &mut fmt::Formatter<'_>, whole: &str, width: usize) -> fmt::Result {
    let count = whole.chars().count();

    if count >= width {
        return f.write_str(whole);
    }

    let pad = width - count;
    let fill = f.fill();
    let (left, right) = match f.align() {
        Some(Alignment::Left) => (0, pad),
        Some(Alignment::Center) => (pad / 2, pad - pad / 2),
        None | Some(Alignment::Right) => (pad, 0),
    };

    for _ in 0..left {
        f.write_char(fill)?;
    }

    f.write_str(whole)?;

    for _ in 0..right {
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
                if let Some(width) = f.width() {
                    let mut whole = String::new();

                    match (f.sign_plus(), f.alternate(), f.precision()) {
                        (true, true, Some(p)) => {
                            write!(whole, concat!("{:+#.*", $spec, "}"), p, self)?
                        }
                        (true, true, None) => write!(whole, concat!("{:+#", $spec, "}"), self)?,
                        (true, false, Some(p)) => {
                            write!(whole, concat!("{:+.*", $spec, "}"), p, self)?
                        }
                        (true, false, None) => write!(whole, concat!("{:+", $spec, "}"), self)?,
                        (false, true, Some(p)) => {
                            write!(whole, concat!("{:#.*", $spec, "}"), p, self)?
                        }
                        (false, true, None) => write!(whole, concat!("{:#", $spec, "}"), self)?,
                        (false, false, Some(p)) => {
                            write!(whole, concat!("{:.*", $spec, "}"), p, self)?
                        }
                        (false, false, None) => write!(whole, concat!("{:", $spec, "}"), self)?,
                    }

                    return write_padded(f, &whole, width);
                }

                self.re.fmt(f)?;

                let negative = self.im < Q::ZERO;
                f.write_str(if negative { " - " } else { " + " })?;
                let im = if self.im == Q::ZERO { Q::ZERO } else { self.im };

                if negative || f.sign_plus() {
                    // Strip the formatted sign instead of negating a coordinate
                    // whose positive magnitude may not fit in its type.
                    let mut text = String::new();

                    match (f.alternate(), f.precision()) {
                        (true, Some(p)) => write!(text, concat!("{:#.*", $spec, "}"), p, im)?,
                        (true, None) => write!(text, concat!("{:#", $spec, "}"), im)?,
                        (false, Some(p)) => write!(text, concat!("{:.*", $spec, "}"), p, im)?,
                        (false, None) => write!(text, concat!("{:", $spec, "}"), im)?,
                    }

                    let magnitude = text.strip_prefix('-').unwrap_or(&text);
                    f.write_str(magnitude)?;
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
