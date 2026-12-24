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

//! Positioned file reads and writes.
//!
//! Unix calls these `pread` and `pwrite` (`FileExt::read_exact_at`). Those
//! calls do not move the file cursor. Windows calls `seek_read` and
//! `seek_write`, which pass the offset to `NtReadFile` and `NtWriteFile`.
//! One call reads or writes that offset, and it also moves the shared cursor
//! to the end of the transfer. A short transfer is normal on Windows, so
//! that side loops until the buffer is full. A Windows caller must not follow
//! one of these calls with a cursor read on the same handle.

use std::fs::File;
use std::io::{self, ErrorKind};

/// Read or write a byte range at an absolute offset.
pub trait PositionedFile {
    /// Read `buf.len()` bytes at `offset`.
    ///
    /// # Errors
    ///
    /// Returns an error when the file ends before the buffer is full, or when
    /// the operating system refuses the read.
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()>;

    /// Write every byte of `buf` at `offset`.
    ///
    /// # Errors
    ///
    /// Returns an error when the operating system writes nothing or refuses
    /// the write before `buf` is exhausted.
    fn write_all_at(&self, buf: &[u8], offset: u64) -> io::Result<()>;
}

#[cfg(unix)]
impl PositionedFile for File {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(self, buf, offset)
    }

    fn write_all_at(&self, buf: &[u8], offset: u64) -> io::Result<()> {
        std::os::unix::fs::FileExt::write_all_at(self, buf, offset)
    }
}

#[cfg(windows)]
impl PositionedFile for File {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        read_full(buf, offset, |dst, at| FileExt::seek_read(self, dst, at))
    }

    fn write_all_at(&self, buf: &[u8], offset: u64) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        write_full(buf, offset, |src, at| FileExt::seek_write(self, src, at))
    }
}

/// `NtReadFile` takes a signed 64-bit position. `u64::MAX` and `u64::MAX - 1`
/// are the append and current-cursor sentinels, and adding a transfer length
/// to either one overflows.
#[cfg(windows)]
fn absolute_offset(offset: u64) -> io::Result<u64> {
    if offset > i64::MAX as u64 {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "file offset does not fit in a signed 64-bit position",
        ));
    }
    Ok(offset)
}

#[cfg(windows)]
fn read_full(
    mut buf: &mut [u8],
    mut offset: u64,
    mut read: impl FnMut(&mut [u8], u64) -> io::Result<usize>,
) -> io::Result<()> {
    while !buf.is_empty() {
        let at = absolute_offset(offset)?;
        match read(buf, at) {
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

#[cfg(windows)]
fn write_full(
    mut buf: &[u8],
    mut offset: u64,
    mut write: impl FnMut(&[u8], u64) -> io::Result<usize>,
) -> io::Result<()> {
    while !buf.is_empty() {
        let at = absolute_offset(offset)?;
        match write(buf, at) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::WriteZero,
                    "failed to write whole buffer",
                ));
            }
            Ok(n) => {
                let n = u64::try_from(n).expect("a write length fits in u64");
                buf = &buf[n as usize..];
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_exact_at_reads_the_requested_offset() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("bytes.bin");
        std::fs::write(&path, b"abcdefghij").expect("write");
        let file = File::open(&path).expect("open");
        let mut buf = [0u8; 3];
        PositionedFile::read_exact_at(&file, &mut buf, 4).expect("read");
        assert_eq!(&buf, b"efg");
        let mut past_end = [0u8; 8];
        let error = PositionedFile::read_exact_at(&file, &mut past_end, 4).expect_err("short");
        assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
    }

    /// Two threads read different offsets of one file. The helper must pass each offset
    /// itself. A shared `Seek` plus `Read` would mix the two ranges.
    #[test]
    fn concurrent_offset_reads_do_not_share_the_file_cursor() {
        use std::io::{Read, Seek, SeekFrom};
        use std::sync::Arc;
        use std::thread;

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("concurrent.bin");
        let bytes: Vec<u8> = (0..64).map(|index| index as u8).collect();
        std::fs::write(&path, &bytes).expect("write");
        let file = Arc::new(File::open(&path).expect("open"));
        let mut handles = Vec::new();
        for start in [0u64, 16, 32, 48] {
            let file = Arc::clone(&file);
            let slice = bytes[start as usize..start as usize + 8].to_vec();
            handles.push(thread::spawn(move || {
                let mut buf = [0u8; 8];
                for _ in 0..32 {
                    PositionedFile::read_exact_at(&*file, &mut buf, start).expect("read");
                    assert_eq!(buf, slice.as_slice());
                }
            }));
        }
        for handle in handles {
            handle.join().expect("thread");
        }
        let mut cursor = [0u8; 4];
        file.as_ref()
            .seek(SeekFrom::Start(0))
            .and_then(|_| file.as_ref().read_exact(&mut cursor))
            .expect("cursor read");
        assert_eq!(cursor, bytes[..4]);
    }

    /// `u64::MAX` and `u64::MAX - 1` are Windows file-position sentinels
    /// (`FILE_WRITE_TO_END_OF_FILE` and `FILE_USE_FILE_POINTER_POSITION`).
    /// A numeric offset must not append, must not read the cursor, and must
    /// not panic when the helper advances the offset.
    #[cfg(windows)]
    #[test]
    fn a_windows_sentinel_offset_is_refused() {
        use std::io::{Read, Seek, SeekFrom};

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("sentinel.bin");
        let bytes: Vec<u8> = (0..16).map(|index| index as u8).collect();
        std::fs::write(&path, &bytes).expect("write");
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .expect("open");
        file.seek(SeekFrom::Start(2)).expect("seek");
        let mut buf = [0u8; 4];
        let error = PositionedFile::read_exact_at(&file, &mut buf, u64::MAX - 1)
            .expect_err("u64::MAX - 1 is the current-position sentinel");
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        let error = PositionedFile::write_all_at(&file, b"ZZZZ", u64::MAX)
            .expect_err("u64::MAX is the append sentinel");
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        file.seek(SeekFrom::Start(0)).expect("rewind");
        let mut all = [0u8; 16];
        file.read_exact(&mut all).expect("read");
        assert_eq!(all.as_slice(), bytes.as_slice());
    }
}
