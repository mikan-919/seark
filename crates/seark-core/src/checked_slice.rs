use core::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceBoundsError {
    OutOfBounds { offset: u64, len: u64, total: usize },
    Overflow { offset: u64, len: u64 },
}

impl fmt::Display for SliceBoundsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBounds { offset, len, total } => write!(
                f,
                "slice access out of bounds: offset={offset}, len={len}, total={total}"
            ),
            Self::Overflow { offset, len } => {
                write!(f, "slice bounds overflow: offset={offset}, len={len}")
            }
        }
    }
}

impl std::error::Error for SliceBoundsError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckedSlice<'a>(&'a [u8]);

impl<'a> CheckedSlice<'a> {
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.0
    }

    #[inline]
    fn check_range(&self, offset: u64, len: u64) -> Result<usize, SliceBoundsError> {
        let end = offset
            .checked_add(len)
            .ok_or(SliceBoundsError::Overflow { offset, len })?;
        let total = self.0.len();
        if end > total as u64 {
            return Err(SliceBoundsError::OutOfBounds { offset, len, total });
        }
        usize::try_from(offset).map_err(|_| SliceBoundsError::Overflow { offset, len })
    }

    pub fn subslice(&self, offset: u64, len: u64) -> Result<CheckedSlice<'a>, SliceBoundsError> {
        let start_usize = self.check_range(offset, len)?;
        let len_usize =
            usize::try_from(len).map_err(|_| SliceBoundsError::Overflow { offset, len })?;
        let end_usize = start_usize + len_usize;
        let total = self.0.len();
        let slice = self
            .0
            .get(start_usize..end_usize)
            .ok_or(SliceBoundsError::OutOfBounds { offset, len, total })?;
        Ok(CheckedSlice(slice))
    }

    pub fn read_array<const N: usize>(&self, offset: u64) -> Result<[u8; N], SliceBoundsError> {
        let len = N as u64;
        let base = self.check_range(offset, len)?;
        let mut out = [0u8; N];
        let mut i = 0;
        while i < N {
            out[i] = self.0[base + i];
            i += 1;
        }
        Ok(out)
    }

    pub fn read_bytes32(&self, offset: u64) -> Result<[u8; 32], SliceBoundsError> {
        let base = self.check_range(offset, 32)?;
        let s = self.0;
        Ok([
            s[base],
            s[base + 1],
            s[base + 2],
            s[base + 3],
            s[base + 4],
            s[base + 5],
            s[base + 6],
            s[base + 7],
            s[base + 8],
            s[base + 9],
            s[base + 10],
            s[base + 11],
            s[base + 12],
            s[base + 13],
            s[base + 14],
            s[base + 15],
            s[base + 16],
            s[base + 17],
            s[base + 18],
            s[base + 19],
            s[base + 20],
            s[base + 21],
            s[base + 22],
            s[base + 23],
            s[base + 24],
            s[base + 25],
            s[base + 26],
            s[base + 27],
            s[base + 28],
            s[base + 29],
            s[base + 30],
            s[base + 31],
        ])
    }

    pub fn read_u8(&self, offset: u64) -> Result<u8, SliceBoundsError> {
        let base = self.check_range(offset, 1)?;
        Ok(self.0[base])
    }

    pub fn read_u16_le(&self, offset: u64) -> Result<u16, SliceBoundsError> {
        let base = self.check_range(offset, 2)?;
        Ok(u16::from_le_bytes([self.0[base], self.0[base + 1]]))
    }

    pub fn read_u32_le(&self, offset: u64) -> Result<u32, SliceBoundsError> {
        let base = self.check_range(offset, 4)?;
        Ok(u32::from_le_bytes([
            self.0[base],
            self.0[base + 1],
            self.0[base + 2],
            self.0[base + 3],
        ]))
    }

    pub fn read_u64_le(&self, offset: u64) -> Result<u64, SliceBoundsError> {
        let base = self.check_range(offset, 8)?;
        Ok(u64::from_le_bytes([
            self.0[base],
            self.0[base + 1],
            self.0[base + 2],
            self.0[base + 3],
            self.0[base + 4],
            self.0[base + 5],
            self.0[base + 6],
            self.0[base + 7],
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_reads_and_bounds() {
        let raw = [0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let cs = CheckedSlice::new(&raw);
        assert_eq!(cs.len(), 8);
        assert!(!cs.is_empty());
        assert_eq!(cs.read_u8(0), Ok(0x01));
        assert_eq!(cs.read_u16_le(0), Ok(0x0201));
        assert_eq!(cs.read_u32_le(0), Ok(0x0403_0201));
        assert_eq!(cs.read_u64_le(0), Ok(0x0807_0605_0403_0201));
        assert_eq!(cs.read_array::<4>(4), Ok([0x05, 0x06, 0x07, 0x08]));
        assert_eq!(cs.subslice(8, 0).map(|s| s.len()), Ok(0));
        assert_eq!(
            cs.subslice(u64::MAX, 1),
            Err(SliceBoundsError::Overflow {
                offset: u64::MAX,
                len: 1
            })
        );
        assert_eq!(
            cs.read_u16_le(7),
            Err(SliceBoundsError::OutOfBounds {
                offset: 7,
                len: 2,
                total: 8
            })
        );
    }
}
