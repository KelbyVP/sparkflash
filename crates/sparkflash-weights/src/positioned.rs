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

//! Positioned file reads and writes that do not move the file cursor.
//!
//! Unix calls these `pread` and `pwrite` (`FileExt::read_exact_at`). Windows
//! has the same operations as `seek_read` and `seek_write`, and a short read
//! is normal there, so the Windows side loops until the buffer is full.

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

#[cfg(windows)]
fn read_full(
    mut buf: &mut [u8],
    mut offset: u64,
    mut read: impl FnMut(&mut [u8], u64) -> io::Result<usize>,
) -> io::Result<()> {
    while !buf.is_empty() {
        match read(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                offset += u64::try_from(n).expect("a read length fits in u64");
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
        match write(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::WriteZero,
                    "failed to write whole buffer",
                ));
            }
            Ok(n) => {
                buf = &buf[n..];
                offset += u64::try_from(n).expect("a write length fits in u64");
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
}
