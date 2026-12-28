//! Bounded UTF-8 scanning shared by Read and Grep. An editable Read keeps
//! validating and hashing after its output window has filled.
use super::workspace::{Failure, Result, FILE_LIMIT};
use crate::CancelToken;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

fn binary_error() -> Failure {
    Failure {
        text: "expected UTF-8 text without NUL bytes".into(),
        kind: Some("binary"),
    }
}

pub(super) fn open(path: &Path) -> Result<(File, u64)> {
    if !path.metadata().map_err(|e| e.to_string())?.is_file() {
        return Err("expected a regular file".into());
    }
    let file = File::open(path).map_err(|e| e.to_string())?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("expected a regular file".into());
    }
    Ok((file, meta.len()))
}

// A paginated directory search must classify a file the same way on
// every page, even if a binary byte follows hundreds of matching lines.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Finish {
    Stop,
    Validate,
    Digest,
}

pub(super) struct Scan {
    pub first: u64,
    pub skip: u64,
    pub cap: usize,
    pub finish: Finish,
}

impl Scan {
    // Visit each logical line once, including its newline. A long line is
    // reported as soon as the first character beyond the cap is seen.
    pub fn run(
        self,
        mut file: impl Read,
        cancel: &CancelToken,
        mut visit: impl FnMut(u64, &str, bool) -> bool,
    ) -> Result<(u64, Option<String>)> {
        let mut hash = (self.finish == Finish::Digest).then(Sha256::new);
        let mut total = 0u64;
        let mut buf = vec![0u8; 64 * 1024];
        let mut carry = 0;
        let mut line = String::new();
        let mut number = 1u64;
        let mut last = 0;
        let mut skip = self.skip;
        let mut sent = false;
        let mut done = false;
        loop {
            if cancel.is_cancelled() {
                return Err("cancelled".into());
            }
            let size = match file.read(&mut buf[carry..]) {
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                other => other.map_err(|e| e.to_string())?,
            };
            if size == 0 {
                if carry != 0 {
                    return Err(binary_error());
                }
                if !done && !sent && !line.is_empty() {
                    visit(number, &line, false);
                }
                break;
            }
            total += size as u64;
            if self.finish != Finish::Stop && total > FILE_LIMIT {
                return Err("file grew beyond 8 MiB; retry the operation".into());
            }
            if let Some(h) = &mut hash {
                h.update(&buf[carry..carry + size]);
            }
            let bytes = &buf[..carry + size];
            let (valid, invalid) = match std::str::from_utf8(bytes) {
                Ok(s) => (s, false),
                Err(e) => (
                    std::str::from_utf8(&bytes[..e.valid_up_to()]).unwrap(),
                    e.error_len().is_some(),
                ),
            };
            let (valid, binary) = match valid.split_once('\0') {
                Some((prefix, _)) => (prefix, true),
                None => (valid, false),
            };
            if !done {
                for part in valid.split_inclusive('\n') {
                    last = number;
                    let end = part.ends_with('\n');
                    if number >= self.first && !sent {
                        let n = skip.min(part.len() as u64) as usize;
                        let rest = part
                            .get(n..)
                            .ok_or("byte_offset must be a UTF-8 character boundary")?;
                        skip -= n as u64;
                        if end && rest.is_empty() {
                            return Err("byte_offset exceeds line length".into());
                        }
                        let room = self.cap - line.len();
                        let overflow = rest.len() > room;
                        line.push_str(&rest[..rest.floor_char_boundary(room.min(rest.len()))]);
                        if overflow || end {
                            sent = true;
                            done = !visit(number, &line, overflow);
                            if done {
                                break;
                            }
                        }
                    }
                    if end {
                        line.clear();
                        number += 1;
                        sent = false;
                    }
                }
                if done && self.finish == Finish::Stop {
                    break;
                }
            }
            if invalid || binary {
                return Err(binary_error());
            }
            let used = valid.len();
            carry = bytes.len() - used;
            buf.copy_within(used..used + carry, 0);
        }
        if skip > 0 || (self.skip > 0 && !done && number == self.first && line.is_empty()) {
            return Err("byte_offset exceeds line length".into());
        }
        if cancel.is_cancelled() {
            return Err("cancelled".into());
        }
        Ok((last, hash.map(|h| format!("{:x}", h.finalize()))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancelled_scan_never_returns_a_digest() {
        let source = b"row\n".repeat(32_768);
        let token = CancelToken::new();
        let mut reader = source.as_slice();
        let result = Scan {
            first: 1,
            skip: 0,
            cap: 100,
            finish: Finish::Digest,
        }
        .run(&mut reader, &token, |_, _, _| {
            token.cancel();
            false
        });
        assert_eq!(result.unwrap_err().text, "cancelled");
        assert!(!reader.is_empty());
    }

    #[test]
    fn split_utf8_codepoints_are_hashed_once() {
        let source = format!("{}精\r\nend", "a".repeat(65535));
        let mut result = String::new();
        let (last, hash) = Scan {
            first: 1,
            skip: 0,
            cap: 100_000,
            finish: Finish::Digest,
        }
        .run(source.as_bytes(), &CancelToken::new(), |_, part, long| {
            assert!(!long);
            result.push_str(part);
            true
        })
        .unwrap();
        assert_eq!(result, source);
        assert_eq!(last, 2);
        assert_eq!(hash.unwrap(), crate::digest(source.as_bytes()));
    }
}
