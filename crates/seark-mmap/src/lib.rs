//! Cross-platform 64-byte aligned buffers and read-only Copy-on-Write file mappings.
//!
//! Zero external crate dependencies (`std` only). When built with `--no-default-features`
//! (disabling `os-mmap`), the entire crate compiles under `#![forbid(unsafe_code)]`.

#![cfg_attr(not(feature = "os-mmap"), forbid(unsafe_code))]

use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::ops::Deref;
use std::path::Path;

const ALIGN_BYTES: usize = 64;

/// 100% safe heap buffer guaranteed to start at a 64-byte aligned address.
pub struct AlignedBuf {
    raw: Vec<u8>,
    start: usize,
    byte_len: usize,
}

impl AlignedBuf {
    /// Copies `src` into a newly allocated 64-byte aligned buffer.
    pub fn from_slice(src: &[u8]) -> Self {
        if src.is_empty() {
            return Self {
                raw: Vec::new(),
                start: 0,
                byte_len: 0,
            };
        }
        let mut raw = vec![0u8; src.len() + (ALIGN_BYTES - 1)];
        let addr = raw.as_ptr() as usize;
        let rem = addr % ALIGN_BYTES;
        let start = if rem == 0 { 0 } else { ALIGN_BYTES - rem };
        raw[start..start + src.len()].copy_from_slice(src);
        Self {
            raw,
            start,
            byte_len: src.len(),
        }
    }

    /// Reads all bytes from `reader` into a 64-byte aligned buffer.
    pub fn from_reader<R: Read>(mut reader: R) -> io::Result<Self> {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        Ok(Self::from_slice(&buf))
    }

    /// Reads an entire file into a 64-byte aligned buffer.
    pub fn from_file(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        Self::from_reader(file)
    }

    /// Returns the exact logical byte length of the buffer.
    pub fn len(&self) -> usize {
        self.byte_len
    }

    /// Returns `true` if the buffer contains zero bytes.
    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Returns the initialized byte slice (guaranteed 64-byte aligned when non-empty).
    pub fn as_slice(&self) -> &[u8] {
        if self.byte_len == 0 {
            &[]
        } else {
            &self.raw[self.start..self.start + self.byte_len]
        }
    }
}

impl Clone for AlignedBuf {
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[u8]> for AlignedBuf {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl fmt::Debug for AlignedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBuf")
            .field("byte_len", &self.byte_len)
            .field(
                "aligned_64",
                &(self.as_slice().as_ptr() as usize).is_multiple_of(ALIGN_BYTES),
            )
            .finish()
    }
}

/// Read-only Copy-on-Write mapped buffer backed by either an OS mapping or `AlignedBuf`.
pub struct MappedBuffer {
    inner: MappedInner,
}

enum MappedInner {
    Aligned(AlignedBuf),
    #[cfg(all(feature = "os-mmap", any(unix, windows)))]
    Os(OsMapping),
}

impl MappedBuffer {
    /// Copies `data` into a 64-byte aligned heap-backed buffer.
    pub fn from_aligned_bytes(data: &[u8]) -> Self {
        Self {
            inner: MappedInner::Aligned(AlignedBuf::from_slice(data)),
        }
    }

    /// Opens `path` as a read-only Copy-on-Write memory mapping (or `AlignedBuf` fallback).
    pub fn open_readonly_cow(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len_u64 = file.metadata()?.len();
        if len_u64 == 0 {
            return Ok(Self::from_aligned_bytes(&[]));
        }
        let len = usize::try_from(len_u64)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "file size exceeds usize"))?;
        #[cfg(all(feature = "os-mmap", unix))]
        {
            let mapping = OsMapping::map_unix(&file, len)?;
            Ok(Self {
                inner: MappedInner::Os(mapping),
            })
        }
        #[cfg(all(feature = "os-mmap", windows))]
        {
            let mapping = OsMapping::map_windows(&file, len)?;
            Ok(Self {
                inner: MappedInner::Os(mapping),
            })
        }
        #[cfg(not(all(feature = "os-mmap", any(unix, windows))))]
        {
            let _ = len;
            Ok(Self {
                inner: MappedInner::Aligned(AlignedBuf::from_reader(file)?),
            })
        }
    }

    /// Returns the mapped byte slice.
    pub fn as_slice(&self) -> &[u8] {
        match &self.inner {
            MappedInner::Aligned(buf) => buf.as_slice(),
            #[cfg(all(feature = "os-mmap", any(unix, windows)))]
            MappedInner::Os(map) => map.as_slice(),
        }
    }

    /// Returns the exact logical byte length of the mapping.
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` if the mapping is empty.
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    /// Returns `true` if backed directly by an OS `mmap` / `MapViewOfFile` mapping.
    pub fn is_os_mapped(&self) -> bool {
        match &self.inner {
            MappedInner::Aligned(_) => false,
            #[cfg(all(feature = "os-mmap", any(unix, windows)))]
            MappedInner::Os(_) => true,
        }
    }
}

impl Deref for MappedBuffer {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[u8]> for MappedBuffer {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl fmt::Debug for MappedBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedBuffer")
            .field("len", &self.len())
            .field("os_mapped", &self.is_os_mapped())
            .finish()
    }
}

#[cfg(all(feature = "os-mmap", unix))]
mod os_unix {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    pub struct OsMapping {
        ptr: *mut c_void,
        len: usize,
    }

    // SAFETY: `OsMapping` exposes only an immutable `&[u8]` over a read-only `MAP_PRIVATE`
    // mapping whose backing region stays valid until `Drop` calls `munmap`.
    unsafe impl Send for OsMapping {}
    // SAFETY: Concurrent shared reads from an immutable `PROT_READ | MAP_PRIVATE` mapping
    // are data-race free.
    unsafe impl Sync for OsMapping {}

    impl OsMapping {
        pub fn map_unix(file: &File, len: usize) -> io::Result<Self> {
            if len > isize::MAX as usize {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "mapping length exceeds isize::MAX",
                ));
            }
            let fd = file.as_raw_fd();
            // SAFETY: `len` is non-zero and <= `isize::MAX`, `fd` is a valid open read-only
            // file descriptor for the duration of this call, and `offset` is 0 (page-aligned).
            let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
            if ptr == MAP_FAILED || ptr.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self { ptr, len })
        }

        pub fn as_slice(&self) -> &[u8] {
            // SAFETY: `self.ptr` was returned by a successful `mmap` of `self.len` bytes
            // with `PROT_READ | MAP_PRIVATE`, and remains mapped until `Drop`.
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
        }
    }

    impl Drop for OsMapping {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` and `self.len` match the exact live mapping created by `mmap`.
            let _ = unsafe { munmap(self.ptr, self.len) };
        }
    }
}

#[cfg(all(feature = "os-mmap", unix))]
use os_unix::OsMapping;

#[cfg(all(feature = "os-mmap", windows))]
mod os_windows {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_COPY: u32 = 0x0001;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            file: *mut c_void,
            security_attributes: *mut c_void,
            protect: u32,
            max_size_high: u32,
            max_size_low: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            mapping_object: *mut c_void,
            desired_access: u32,
            file_offset_high: u32,
            file_offset_low: u32,
            number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(base_address: *const c_void) -> i32;
        fn CloseHandle(object: *mut c_void) -> i32;
    }

    pub struct OsMapping {
        mapping: *mut c_void,
        ptr: *mut c_void,
        len: usize,
    }

    // SAFETY: `OsMapping` exposes only an immutable `&[u8]` over a `FILE_MAP_COPY` view
    // and releases the view and handle only in `Drop`.
    unsafe impl Send for OsMapping {}
    // SAFETY: Concurrent shared reads from an immutable mapping view are data-race free.
    unsafe impl Sync for OsMapping {}

    impl OsMapping {
        pub fn map_windows(file: &File, len: usize) -> io::Result<Self> {
            if len > isize::MAX as usize {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "mapping length exceeds isize::MAX",
                ));
            }
            let handle = file.as_raw_handle();
            // SAFETY: `handle` is a valid open file handle for the duration of this call.
            let mapping = unsafe {
                CreateFileMappingW(
                    handle,
                    std::ptr::null_mut(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `mapping` is a valid live file-mapping object and `len` is non-zero.
            let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_COPY, 0, 0, len) };
            if ptr.is_null() {
                let err = io::Error::last_os_error();
                // SAFETY: `mapping` is valid and must be closed on failure.
                unsafe { CloseHandle(mapping) };
                return Err(err);
            }
            Ok(Self { mapping, ptr, len })
        }

        pub fn as_slice(&self) -> &[u8] {
            // SAFETY: `self.ptr` points to `self.len` readable bytes valid until `Drop`.
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
        }
    }

    impl Drop for OsMapping {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` and `self.mapping` are valid live Win32 objects owned by `self`.
            unsafe {
                UnmapViewOfFile(self.ptr);
                CloseHandle(self.mapping);
            }
        }
    }
}

#[cfg(all(feature = "os-mmap", windows))]
use os_windows::OsMapping;

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_path(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "seark_mmap_{tag}_{}_{nanos}.bin",
            std::process::id()
        ))
    }

    #[test]
    fn aligned_buf_is_64_byte_aligned() {
        for len in [0usize, 1, 7, 63, 64, 65, 128, 1000] {
            let data: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
                .collect();
            let buf = AlignedBuf::from_slice(&data);
            assert_eq!(buf.as_slice(), data.as_slice());
            if len > 0 {
                assert_eq!((buf.as_slice().as_ptr() as usize) % 64, 0, "len={len}");
            }
            let cloned = buf.clone();
            assert_eq!(cloned.as_slice(), data.as_slice());
            if len > 0 {
                assert_eq!(
                    (cloned.as_slice().as_ptr() as usize) % 64,
                    0,
                    "cloned len={len}"
                );
            }
        }
    }

    #[test]
    fn mapped_buffer_empty_file_does_not_fail() {
        let path = unique_temp_path("empty");
        File::create(&path).expect("create empty file");
        let mapped = MappedBuffer::open_readonly_cow(&path).expect("open empty");
        assert!(mapped.is_empty());
        assert_eq!(mapped.as_slice(), &[]);
        assert!(!mapped.is_os_mapped());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn mapped_buffer_reads_real_file_page_aligned() {
        let path = unique_temp_path("data");
        let payload: Vec<u8> = (0usize..4099)
            .map(|i| (i.wrapping_mul(17) ^ 0x5A) as u8)
            .collect();
        {
            let mut file = File::create(&path).expect("create data file");
            file.write_all(&payload).expect("write data");
            file.sync_all().expect("sync data");
        }
        let mapped = MappedBuffer::open_readonly_cow(&path).expect("open mapped");
        assert_eq!(mapped.len(), payload.len());
        assert_eq!(&*mapped, payload.as_slice());
        assert_eq!((mapped.as_slice().as_ptr() as usize) % 64, 0);
        #[cfg(all(feature = "os-mmap", any(unix, windows)))]
        assert!(mapped.is_os_mapped());
        #[cfg(not(all(feature = "os-mmap", any(unix, windows))))]
        assert!(!mapped.is_os_mapped());
        let _ = std::fs::remove_file(&path);
    }
}
