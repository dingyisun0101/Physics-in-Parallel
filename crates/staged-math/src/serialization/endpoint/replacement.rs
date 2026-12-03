//! Same-directory temporary files preserve an existing destination until complete publication.
use super::{Path, PathBuf, Record, Result, failure};
use std::{
    fs::{File, OpenOptions},
    io::Write,
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
struct Temporary {
    path: PathBuf,
    file: File,
    published: bool,
}
impl Drop for Temporary {
    fn drop(&mut self) {
        if !self.published {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}
pub(super) fn write(destination: &Path, record: &Record) -> Result<()> {
    let parent = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temporary = loop {
        let sequence = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(
            ".staged-math-{}-{sequence}.tmp",
            std::process::id()
        ));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&path) {
            Ok(file) => {
                break Temporary {
                    path,
                    file,
                    published: false,
                };
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(failure("create canonical temporary file", error)),
        }
    };
    if let Ok(metadata) = std::fs::symlink_metadata(destination)
        && metadata.is_file()
    {
        temporary
            .file
            .set_permissions(metadata.permissions())
            .map_err(|error| failure("preserve canonical file permissions", error))?;
    }
    {
        let mut buffered = std::io::BufWriter::new(&temporary.file);
        record.write(&mut buffered)?;
        buffered
            .flush()
            .map_err(|error| failure("flush canonical temporary file", error))?;
    }
    temporary
        .file
        .sync_all()
        .map_err(|error| failure("sync canonical temporary file", error))?;
    std::fs::rename(&temporary.path, destination)
        .map_err(|error| failure("publish canonical file", error))?;
    temporary.published = true;
    Ok(())
}
