//! Retained endpoint ownership and explicit stream adaptation.
use super::*;

/// A canonical source endpoint; constructing it opens no file and reads no bytes.
pub struct SerializationSource<'a> {
    endpoint: Source<'a>,
    maximum_bytes: Option<u64>,
}
enum Source<'a> {
    File(PathBuf),
    Reader(Box<dyn Read + Send + 'a>),
}
/// A canonical destination endpoint; constructing it writes nothing.
pub struct SerializationDestination<'a> {
    endpoint: Destination<'a>,
}
enum Destination<'a> {
    File(PathBuf),
    Writer(Box<dyn Write + Send + 'a>),
}
/// Retains a reader for explicit execution; borrowing a reader preserves its caller ownership.
pub fn reader<'a>(reader: impl Read + Send + 'a) -> SerializationSource<'a> {
    SerializationSource {
        endpoint: Source::Reader(Box::new(reader)),
        maximum_bytes: None,
    }
}
/// Retains a writer for explicit execution; stream failures can leave partially written bytes.
pub fn writer<'a>(writer: impl Write + Send + 'a) -> SerializationDestination<'a> {
    SerializationDestination {
        endpoint: Destination::Writer(Box::new(writer)),
    }
}
macro_rules! paths {
    ($($kind:ty),*) => {$ (
        impl From<$kind> for SerializationSource<'_> {
            fn from(path: $kind) -> Self { Self { endpoint: Source::File(PathBuf::from(path)), maximum_bytes: None } }
        }
        impl From<$kind> for SerializationDestination<'_> {
            fn from(path: $kind) -> Self { Self { endpoint: Destination::File(PathBuf::from(path)) } }
        }
    )*};
}
paths!(PathBuf, &Path, &PathBuf, String, &String, &str);
impl SerializationSource<'_> {
    /// Caps complete encoded input bytes, including metadata, independently of numerical dtype.
    pub fn with_maximum_bytes(mut self, bytes: u64) -> Self {
        self.maximum_bytes = Some(bytes);
        self
    }
    pub(in crate::serialization) fn validate(&self) -> Result<()> {
        if let Source::File(path) = &self.endpoint {
            validate_path(path)?;
        }
        Ok(())
    }
    pub(in crate::serialization) fn read(self) -> Result<Record> {
        match self.endpoint {
            Source::File(path) => {
                let mut file = std::fs::File::open(&path).map_err(|error| {
                    failure(&format!("open canonical source {}", path.display()), error)
                })?;
                let length = file
                    .metadata()
                    .map_err(|error| failure("inspect canonical source", error))?
                    .len();
                if self.maximum_bytes.is_some_and(|maximum| length > maximum) {
                    return Err(failure(
                        "read canonical source",
                        "file exceeds the requested byte limit",
                    ));
                }
                Record::read(&mut file, Some(length))
            }
            Source::Reader(mut reader) => Record::read(&mut reader, self.maximum_bytes),
        }
    }
}
impl SerializationDestination<'_> {
    pub(in crate::serialization) fn validate(&self) -> Result<()> {
        if let Destination::File(path) = &self.endpoint {
            validate_path(path)?;
        }
        Ok(())
    }
    pub(in crate::serialization) fn write(self, record: &Record) -> Result<()> {
        match self.endpoint {
            Destination::File(path) => replacement::write(&path, record),
            Destination::Writer(mut writer) => {
                record.write(&mut writer)?;
                writer
                    .flush()
                    .map_err(|error| failure("flush canonical destination", error))
            }
        }
    }
}
fn validate_path(path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() || path.file_name().is_none() {
        return Err(Error::new(
            ErrorKind::Domain,
            "canonical file endpoint requires a nonempty file path",
        ));
    }
    Ok(())
}
