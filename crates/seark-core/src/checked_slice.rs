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

    pub fn subslice(&self, offset: u64, len: u64) -> Result<CheckedSlice<'a>, SliceBoundsError> {
        let end = offset
            .checked_add(len)
            .ok_or(SliceBoundsError::Overflow { offset, len })?;
        let total = self.0.len();
        let total_u64 = total as u64;
        if end > total_u64 {
            return Err(SliceBoundsError::OutOfBounds { offset, len, total });
        }
        let start_usize =
            usize::try_from(offset).map_err(|_| SliceBoundsError::Overflow { offset, len })?;
        let end_usize =
            usize::try_from(end).map_err(|_| SliceBoundsError::Overflow { offset, len })?;
        let slice = self
            .0
            .get(start_usize..end_usize)
            .ok_or(SliceBoundsError::OutOfBounds { offset, len, total })?;
        Ok(CheckedSlice(slice))
    }

    pub fn read_array<const N: usize>(&self, offset: u64) -> Result<[u8; N], SliceBoundsError> {
        let len = N as u64;
        let sub = self.subslice(offset, len)?;
        sub.as_bytes()
            .try_into()
            .map_err(|_| SliceBoundsError::OutOfBounds {
                offset,
                len,
                total: self.0.len(),
            })
    }

    pub fn read_u8(&self, offset: u64) -> Result<u8, SliceBoundsError> {
        let [b] = self.read_array::<1>(offset)?;
        Ok(b)
    }

    pub fn read_u16_le(&self, offset: u64) -> Result<u16, SliceBoundsError> {
        let bytes = self.read_array::<2>(offset)?;
        Ok(u16::from_le_bytes(bytes))
    }

    pub fn read_u32_le(&self, offset: u64) -> Result<u32, SliceBoundsError> {
        let bytes = self.read_array::<4>(offset)?;
        Ok(u32::from_le_bytes(bytes))
    }

    pub fn read_u64_le(&self, offset: u64) -> Result<u64, SliceBoundsError> {
        let bytes = self.read_array::<8>(offset)?;
        Ok(u64::from_le_bytes(bytes))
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
