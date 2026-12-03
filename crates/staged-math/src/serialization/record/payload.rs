//! Counted stream reads reject truncation and limits without trusting declared allocation sizes.
use super::{Read, Result, failure};
pub(super) struct Reader<'a> {
    source: &'a mut dyn Read,
    remaining: Option<u64>,
}
impl<'a> Reader<'a> {
    pub(super) fn new(source: &'a mut dyn Read, remaining: Option<u64>) -> Self {
        Self { source, remaining }
    }
    pub(super) fn bytes(&mut self, length: u64) -> Result<Vec<u8>> {
        if self.remaining.is_some_and(|remaining| length > remaining) {
            return Err(failure(
                "read canonical record",
                "declared data exceeds the source length or requested byte limit",
            ));
        }
        let mut bytes = Vec::new();
        let mut unread = length;
        let mut buffer = [0_u8; 8192];
        while unread > 0 {
            let amount =
                usize::try_from(unread.min(buffer.len() as u64)).expect("bounded stream chunk");
            self.source
                .read_exact(&mut buffer[..amount])
                .map_err(|error| failure("read canonical record", error))?;
            bytes
                .try_reserve(amount)
                .map_err(|error| failure("allocate canonical source bytes", error))?;
            bytes.extend_from_slice(&buffer[..amount]);
            unread -= amount as u64;
        }
        if let Some(remaining) = &mut self.remaining {
            *remaining -= length;
        }
        Ok(bytes)
    }
    pub(super) fn finish(&mut self) -> Result<()> {
        let mut trailing = [0];
        if self
            .source
            .read(&mut trailing)
            .map_err(|error| failure("check canonical record end", error))?
            != 0
        {
            return Err(failure(
                "read canonical record",
                "unexpected trailing bytes",
            ));
        }
        Ok(())
    }
}
