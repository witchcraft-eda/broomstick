//! Fast byte- and word-buffered bit I/O for `#![no_std]` compression codecs.

use super::CompressError;

/// Zero-allocation LSB-first bitstream writer over a caller-owned byte slice.
pub struct BitWriter<'a> {
    dst: &'a mut [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitWriter<'a> {
    /// Create a new bitstream writer starting at byte offset `start`.
    #[inline]
    pub fn new(dst: &'a mut [u8], start: usize) -> Self {
        Self {
            dst,
            pos: start,
            buf: 0,
            bits: 0,
        }
    }

    /// Current exact bit position from the start of the slice.
    #[inline]
    #[must_use]
    pub fn bit_pos(&self) -> usize {
        self.pos * 8 + (self.bits as usize)
    }

    /// Write the lowest `n` bits (`0 <= n <= 64`) of `val`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::OutputBufferTooSmall`] if the destination slice is exhausted.
    #[inline(always)]
    pub fn write_bits(&mut self, val: u64, n: u32) -> Result<(), CompressError> {
        if n == 0 {
            return Ok(());
        }

        if n <= 32 {
            let masked = if n < 32 {
                val & ((1_u64 << n) - 1)
            } else {
                val & 0xFFFF_FFFF
            };

            self.buf |= masked << self.bits;
            self.bits += n;

            if self.bits >= 32 {
                if self.pos + 4 > self.dst.len() {
                    return Err(CompressError::OutputBufferTooSmall {
                        required: self.pos + 4,
                        available: self.dst.len(),
                    });
                }

                let word = (self.buf as u32).to_le_bytes();
                self.dst[self.pos..self.pos + 4].copy_from_slice(&word);
                self.pos += 4;
                self.buf >>= 32;
                self.bits -= 32;
            }

            return Ok(());
        }

        // Split wide writes (> 32 bits) into low 32 bits + upper `n - 32` bits.
        self.write_bits(val & 0xFFFF_FFFF, 32)?;
        self.write_bits(val >> 32, n - 32)
    }

    /// Write an exact `u64` (64 bits).
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::OutputBufferTooSmall`] if the destination slice is exhausted.
    #[inline(always)]
    pub fn write_u64(&mut self, val: u64) -> Result<(), CompressError> {
        self.write_bits(val & 0xFFFF_FFFF, 32)?;
        self.write_bits(val >> 32, 32)
    }

    /// Write an exact `u32` (32 bits).
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::OutputBufferTooSmall`] if the destination slice is exhausted.
    #[inline(always)]
    pub fn write_u32(&mut self, val: u32) -> Result<(), CompressError> {
        self.write_bits(u64::from(val), 32)
    }

    /// Flush all buffered bits to the output slice and return total bytes written.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::OutputBufferTooSmall`] if the destination slice is exhausted.
    #[inline]
    pub fn finish(mut self) -> Result<usize, CompressError> {
        while self.bits > 0 {
            if self.pos >= self.dst.len() {
                return Err(CompressError::OutputBufferTooSmall {
                    required: self.pos + 1,
                    available: self.dst.len(),
                });
            }

            self.dst[self.pos] = self.buf as u8;
            self.pos += 1;
            self.buf >>= 8;
            self.bits = self.bits.saturating_sub(8);
        }

        Ok(self.pos)
    }
}

/// Zero-allocation LSB-first bitstream reader over a compressed byte slice.
pub struct BitReader<'a> {
    src: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    /// Create a new bitstream reader starting at byte offset `start`.
    #[inline]
    pub fn new(src: &'a [u8], start: usize) -> Self {
        Self {
            src,
            pos: start,
            buf: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn refill(&mut self, needed: u32) -> Result<(), CompressError> {
        if self.bits >= needed {
            return Ok(());
        }

        if self.pos + 4 <= self.src.len() && self.bits <= 32 {
            let word = u32::from_le_bytes([
                self.src[self.pos],
                self.src[self.pos + 1],
                self.src[self.pos + 2],
                self.src[self.pos + 3],
            ]);

            self.buf |= u64::from(word) << self.bits;
            self.pos += 4;
            self.bits += 32;

            if self.bits >= needed {
                return Ok(());
            }
        }

        while self.bits < needed {
            if self.pos >= self.src.len() {
                return Err(CompressError::TruncatedInput);
            }

            self.buf |= u64::from(self.src[self.pos]) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }

        Ok(())
    }

    /// Read `n` bits (`0 <= n <= 64`) in LSB-first order.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::TruncatedInput`] if fewer than `n` bits remain.
    #[inline(always)]
    pub fn read_bits(&mut self, n: u32) -> Result<u64, CompressError> {
        if n == 0 {
            return Ok(0);
        }

        if n <= 32 {
            self.refill(n)?;

            let val = if n < 32 {
                self.buf & ((1_u64 << n) - 1)
            } else {
                self.buf & 0xFFFF_FFFF
            };

            self.buf >>= n;
            self.bits -= n;

            return Ok(val);
        }

        let lo = self.read_bits(32)?;
        let hi = self.read_bits(n - 32)?;

        Ok(lo | (hi << 32))
    }

    /// Read an exact `u64` (64 bits).
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::TruncatedInput`] if fewer than 64 bits remain.
    #[inline(always)]
    pub fn read_u64(&mut self) -> Result<u64, CompressError> {
        let lo = self.read_bits(32)?;
        let hi = self.read_bits(32)?;

        Ok(lo | (hi << 32))
    }

    /// Read an exact `u32` (32 bits).
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::TruncatedInput`] if fewer than 32 bits remain.
    #[inline(always)]
    pub fn read_u32(&mut self) -> Result<u32, CompressError> {
        self.read_bits(32).map(|v| v as u32)
    }
}

/// Pack 8 `u64` values of uniform bit-width `width` (`1 <= width <= 63`) into
/// exactly `width` bytes (`dst.len() >= width`).
#[inline(always)]
pub fn pack_8_u64(vals: &[u64; 8], width: u32, dst: &mut [u8]) {
    debug_assert!((1..=63).contains(&width));
    debug_assert!(dst.len() >= width as usize);

    let mask = (1_u64 << width) - 1;
    let mut buf = 0_u64;
    let mut bits = 0_u32;
    let mut out_idx = 0_usize;

    if width <= 32 {
        for &raw in vals {
            buf |= (raw & mask) << bits;
            bits += width;

            if bits >= 32 {
                let bytes = (buf as u32).to_le_bytes();
                dst[out_idx..out_idx + 4].copy_from_slice(&bytes);
                out_idx += 4;
                buf >>= 32;
                bits -= 32;
            }
        }
    } else {
        for &raw in vals {
            let v = raw & mask;
            buf |= (v & 0xFFFF_FFFF) << bits;
            bits += 32;

            let bytes = (buf as u32).to_le_bytes();
            dst[out_idx..out_idx + 4].copy_from_slice(&bytes);
            out_idx += 4;
            buf >>= 32;
            bits -= 32;

            let hi_bits = width - 32;
            buf |= (v >> 32) << bits;
            bits += hi_bits;

            if bits >= 32 {
                let bytes2 = (buf as u32).to_le_bytes();
                dst[out_idx..out_idx + 4].copy_from_slice(&bytes2);
                out_idx += 4;
                buf >>= 32;
                bits -= 32;
            }
        }
    }

    while bits >= 8 {
        dst[out_idx] = buf as u8;
        out_idx += 1;
        buf >>= 8;
        bits -= 8;
    }

    debug_assert_eq!(bits, 0);
    debug_assert_eq!(out_idx, width as usize);
}

/// Unpack 8 `u64` values of uniform bit-width `width` (`1 <= width <= 63`) from
/// exactly `width` bytes (`src.len() >= width`).
#[inline(always)]
pub fn unpack_8_u64(src: &[u8], width: u32, out: &mut [u64; 8]) {
    debug_assert!((1..=63).contains(&width));
    debug_assert!(src.len() >= width as usize);

    let mask = (1_u64 << width) - 1;
    let mut buf = 0_u64;
    let mut bits = 0_u32;
    let mut in_idx = 0_usize;
    let len = width as usize;

    if width <= 32 {
        for slot in out.iter_mut() {
            if bits < width {
                if in_idx + 4 <= len && bits <= 32 {
                    let word = u32::from_le_bytes([
                        src[in_idx],
                        src[in_idx + 1],
                        src[in_idx + 2],
                        src[in_idx + 3],
                    ]);
                    buf |= u64::from(word) << bits;
                    in_idx += 4;
                    bits += 32;
                } else {
                    while bits < width {
                        buf |= u64::from(src[in_idx]) << bits;
                        in_idx += 1;
                        bits += 8;
                    }
                }
            }

            *slot = buf & mask;
            buf >>= width;
            bits -= width;
        }
    } else {
        let hi_bits = width - 32;
        let hi_mask = (1_u64 << hi_bits) - 1;

        for slot in out.iter_mut() {
            if bits < 32 {
                if in_idx + 4 <= len {
                    let word = u32::from_le_bytes([
                        src[in_idx],
                        src[in_idx + 1],
                        src[in_idx + 2],
                        src[in_idx + 3],
                    ]);
                    buf |= u64::from(word) << bits;
                    in_idx += 4;
                    bits += 32;
                } else {
                    while bits < 32 {
                        buf |= u64::from(src[in_idx]) << bits;
                        in_idx += 1;
                        bits += 8;
                    }
                }
            }

            let lo = buf & 0xFFFF_FFFF;
            buf >>= 32;
            bits -= 32;

            if bits < hi_bits {
                if in_idx + 4 <= len && bits <= 32 {
                    let word = u32::from_le_bytes([
                        src[in_idx],
                        src[in_idx + 1],
                        src[in_idx + 2],
                        src[in_idx + 3],
                    ]);
                    buf |= u64::from(word) << bits;
                    in_idx += 4;
                    bits += 32;
                } else {
                    while bits < hi_bits {
                        buf |= u64::from(src[in_idx]) << bits;
                        in_idx += 1;
                        bits += 8;
                    }
                }
            }

            let hi = buf & hi_mask;
            buf >>= hi_bits;
            bits -= hi_bits;

            *slot = lo | (hi << 32);
        }
    }
}

/// Pack 8 `u32` values of uniform bit-width `width` (`1 <= width <= 31`) into
/// exactly `width` bytes (`dst.len() >= width`).
#[inline(always)]
pub fn pack_8_u32(vals: &[u32; 8], width: u32, dst: &mut [u8]) {
    debug_assert!((1..=31).contains(&width));
    debug_assert!(dst.len() >= width as usize);

    let mask = (1_u64 << width) - 1;
    let mut buf = 0_u64;
    let mut bits = 0_u32;
    let mut out_idx = 0_usize;

    for &raw in vals {
        buf |= (u64::from(raw) & mask) << bits;
        bits += width;

        if bits >= 32 {
            let bytes = (buf as u32).to_le_bytes();
            dst[out_idx..out_idx + 4].copy_from_slice(&bytes);
            out_idx += 4;
            buf >>= 32;
            bits -= 32;
        }
    }

    while bits >= 8 {
        dst[out_idx] = buf as u8;
        out_idx += 1;
        buf >>= 8;
        bits -= 8;
    }

    debug_assert_eq!(bits, 0);
    debug_assert_eq!(out_idx, width as usize);
}

/// Unpack 8 `u32` values of uniform bit-width `width` (`1 <= width <= 31`) from
/// exactly `width` bytes (`src.len() >= width`).
#[inline(always)]
pub fn unpack_8_u32(src: &[u8], width: u32, out: &mut [u32; 8]) {
    debug_assert!((1..=31).contains(&width));
    debug_assert!(src.len() >= width as usize);

    let mask = (1_u64 << width) - 1;
    let mut buf = 0_u64;
    let mut bits = 0_u32;
    let mut in_idx = 0_usize;
    let len = width as usize;

    for slot in out.iter_mut() {
        if bits < width {
            if in_idx + 4 <= len && bits <= 32 {
                let word = u32::from_le_bytes([
                    src[in_idx],
                    src[in_idx + 1],
                    src[in_idx + 2],
                    src[in_idx + 3],
                ]);
                buf |= u64::from(word) << bits;
                in_idx += 4;
                bits += 32;
            } else {
                while bits < width {
                    buf |= u64::from(src[in_idx]) << bits;
                    in_idx += 1;
                    bits += 8;
                }
            }
        }

        *slot = (buf & mask) as u32;
        buf >>= width;
        bits -= width;
    }
}
