// Copyright (c) 2026 Hunter L. Allen
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! File and memory operations whose system calls differ by host.
//!
//! Linux keeps `O_DIRECT`, `pread`, `/sys` block-size discovery and `MADV_DONTNEED`.
//! Windows has no direct-I/O flag. Offset reads go through `seek_read`, which passes the
//! offset to `NtReadFile`. That call reads the requested offset and also moves the shared
//! file cursor to the end of the transfer.

use std::fs::File;
use std::io::{self, ErrorKind};
use std::path::Path;

use anyhow::{Context, Result, bail};
use memmap2::Mmap;

/// Floor used when a discovered block size is too small to be a direct-I/O unit.
#[cfg(unix)]
const MIN_BLOCK_BYTES: u64 = 512;

/// Read `buf.len()` bytes at `offset`.
///
/// Unix `pread` leaves the cursor where it was. Windows `seek_read` moves the
/// shared cursor to the end of the transfer.
///
/// # Errors
/// The file ends before the buffer is full, or the operating system refuses the read.
pub(crate) fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        FileExt::read_exact_at(file, buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        read_full(buf, offset, |dst, at| FileExt::seek_read(file, dst, at))
    }
}

#[cfg(windows)]
fn read_full(
    mut buf: &mut [u8],
    mut offset: u64,
    mut read: impl FnMut(&mut [u8], u64) -> io::Result<usize>,
) -> io::Result<()> {
    while !buf.is_empty() {
        if offset > i64::MAX as u64 {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "file offset does not fit in a signed 64-bit position",
            ));
        }
        match read(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            Ok(n) => {
                let n = u64::try_from(n).expect("a read length fits in u64");
                buf = &mut buf[n as usize..];
                offset = offset.checked_add(n).ok_or_else(|| {
                    io::Error::new(ErrorKind::InvalidInput, "file offset overflow")
                })?;
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Logical block size of the device behind `path`, when this host can ask.
#[cfg(unix)]
pub(crate) fn logical_block_size(path: &Path) -> Option<u64> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let metadata = std::fs::metadata(path).ok()?;
    if let Some(size) = sysfs_logical_block_size(metadata.dev()) {
        return Some(size);
    }
    if metadata.file_type().is_block_device() {
        return blksszget(path);
    }
    None
}

/// Windows has no block-device logical-block query for an ordinary file.
#[cfg(windows)]
pub(crate) fn logical_block_size(_path: &Path) -> Option<u64> {
    None
}

#[cfg(unix)]
fn sysfs_logical_block_size(device: u64) -> Option<u64> {
    let (major, minor) = (libc::major(device), libc::minor(device));
    let path = std::path::PathBuf::from(format!(
        "/sys/dev/block/{major}:{minor}/queue/logical_block_size"
    ));
    std::fs::read_to_string(path)
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|size| *size >= MIN_BLOCK_BYTES)
}

#[cfg(unix)]
fn blksszget(path: &Path) -> Option<u64> {
    use std::os::unix::io::AsRawFd;
    let file = File::open(path).ok()?;
    let mut size: libc::c_int = 0;
    // SAFETY: BLKSSZGET writes one c_int through the pointer for a block-device descriptor.
    let result = unsafe { libc::ioctl(file.as_raw_fd(), libc::BLKSSZGET, &mut size) };
    (result == 0 && size >= MIN_BLOCK_BYTES as libc::c_int).then_some(size as u64)
}

/// `statx` preferred I/O size. Windows metadata has no equivalent.
#[cfg(unix)]
pub(crate) fn preferred_io_size(path: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path)
        .ok()
        .map(|metadata| metadata.blksize())
}

#[cfg(windows)]
pub(crate) fn preferred_io_size(_path: &Path) -> Option<u64> {
    None
}

/// True when the kernel refused an `O_DIRECT` request for alignment or missing support.
///
/// Linux reports that as `EINVAL` or `ENOTSUP`. The numeric values are the same check on
/// every host so a test can name them without a Unix-only constant.
pub(crate) fn is_alignment_error(error: &io::Error) -> bool {
    #[cfg(unix)]
    {
        matches!(
            error.raw_os_error(),
            Some(libc::EINVAL) | Some(libc::ENOTSUP)
        )
    }
    #[cfg(windows)]
    {
        // Linux EINVAL is 22 and ENOTSUP is 95. Windows offset reads do not return them
        // for alignment, so this latch stays closed here.
        matches!(error.raw_os_error(), Some(22) | Some(95))
    }
}

/// Opens `path` with `O_DIRECT`. Windows has no such flag, so the caller falls back.
///
/// # Errors
/// The path contains a NUL, `open` fails, or this host cannot request direct I/O.
pub(crate) fn open_direct_file(path: &Path) -> Result<File> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::io::FromRawFd;
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes())
            .with_context(|| format!("path {} contains a NUL byte", path.display()))?;
        // SAFETY: c_path is a valid NUL-terminated string that outlives the call.
        let fd = unsafe {
            libc::open(
                c_path.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECT | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            let error = io::Error::last_os_error();
            bail!("open O_DIRECT {}: {error}", path.display());
        }
        // SAFETY: fd is a fresh descriptor owned by this process, handed to File exactly once.
        Ok(unsafe { File::from_raw_fd(fd) })
    }
    #[cfg(windows)]
    {
        let _ = path;
        bail!(
            "open O_DIRECT {}: this host has no O_DIRECT flag",
            path.display()
        )
    }
}

/// Asks the kernel to treat `map` as a sequential scan. Windows has no `madvise`.
///
/// # Errors
/// Linux refused the advice.
pub(crate) fn advise_sequential(map: &Mmap, path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        map.advise(memmap2::Advice::Sequential)
            .with_context(|| format!("advise Sequential on {}", path.display()))?;
    }
    #[cfg(windows)]
    {
        let _ = (map, path);
    }
    Ok(())
}

/// Maps `file` read-only. Linux also asks for random access.
///
/// # Errors
/// The mapping cannot be created, or the random-access advice is refused.
pub(crate) fn map_random(file: &File, path: &Path) -> Result<Mmap> {
    // SAFETY: the mapping is read-only, and it keeps its own reference to the file.
    let map =
        unsafe { Mmap::map(file) }.with_context(|| format!("mmap rank file {}", path.display()))?;
    #[cfg(unix)]
    {
        map.advise(memmap2::Advice::Random)
            .with_context(|| format!("advise MADV_RANDOM on {}", path.display()))?;
    }
    Ok(map)
}

/// Drops a mapping's resident pages. Best effort: a failure only keeps them cached.
pub(crate) fn release_pages(map: &Mmap) {
    if map.is_empty() {
        return;
    }
    #[cfg(unix)]
    {
        // SAFETY: the pointer and length come from the live mapping, and MADV_DONTNEED only
        // releases resident pages of an address range this process owns.
        unsafe {
            libc::madvise(
                map.as_ptr().cast_mut().cast(),
                map.len(),
                libc::MADV_DONTNEED,
            );
        }
    }
}

/// Available physical memory from `sysconf`, for a host without `/proc/meminfo`.
///
/// # Errors
/// The query fails or reports a non-positive page count.
#[cfg(unix)]
pub(crate) fn available_memory_bytes() -> Result<u64> {
    let pages = unsafe { libc::sysconf(libc::_SC_AVPHYS_PAGES) };
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if pages <= 0 || page_size <= 0 {
        bail!(
            "cannot determine available memory (sysconf returned {pages} pages of {page_size} bytes)"
        );
    }
    Ok(pages as u64 * page_size as u64)
}

/// Available physical memory from `GlobalMemoryStatusEx`.
///
/// # Errors
/// The status call fails.
#[cfg(windows)]
pub(crate) fn available_memory_bytes() -> Result<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // SAFETY: status is a live MemoryStatusEx and length is its size.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 || status.avail_phys == 0 {
        bail!("cannot determine available memory (GlobalMemoryStatusEx failed)");
    }
    Ok(status.avail_phys)
}
