use super::transfer::{DownloadTarget, DownloadTargetKind, MODEL_ARCHIVE_SHA256_MARKER};
use crate::model::catalog::FileIntegrity;
use anyhow::{Context, Result};
use bzip2::read::BzDecoder;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    path::{Component, Path, PathBuf},
};
use tar::Archive;

pub(super) fn install_downloaded_target(
    target: &DownloadTarget,
    temporary_path: &Path,
) -> Result<()> {
    if let Some(integrity) = target.integrity {
        verify_file_integrity(temporary_path, integrity, "downloaded model archive")?;
    }
    match target.kind {
        DownloadTargetKind::File => {
            fs::rename(temporary_path, &target.output_path).with_context(|| {
                format!(
                    "Failed to move downloaded model from {} to {}",
                    temporary_path.display(),
                    target.output_path.display()
                )
            })?;
        }
        DownloadTargetKind::LocalFile => unreachable!("local files are not archive-installed"),
        DownloadTargetKind::TarBz2Directory => {
            extract_tar_bz2_directory(temporary_path, &target.output_path)?;
            if let Some(integrity) = target.integrity {
                fs::write(
                    target.output_path.join(MODEL_ARCHIVE_SHA256_MARKER),
                    integrity.sha256,
                )
                .with_context(|| {
                    format!(
                        "Failed to record installed model archive revision: {}",
                        target.output_path.display()
                    )
                })?;
            }
        }
    }
    Ok(())
}

pub(super) fn verify_file_integrity(
    path: &Path,
    expected: FileIntegrity,
    label: &str,
) -> Result<()> {
    let actual_size = path
        .metadata()
        .with_context(|| format!("Failed to inspect {label}: {}", path.display()))?
        .len();
    if actual_size != expected.size {
        anyhow::bail!(
            "{label} size mismatch for {}: expected {} bytes, got {} bytes",
            path.display(),
            expected.size,
            actual_size
        );
    }

    let actual_sha256 = sha256_file(path, label)?;
    if actual_sha256 != expected.sha256 {
        anyhow::bail!(
            "{label} SHA-256 mismatch for {}: expected {}, got {}",
            path.display(),
            expected.sha256,
            actual_sha256
        );
    }
    Ok(())
}

fn sha256_file(path: &Path, label: &str) -> Result<String> {
    let mut input = fs::File::open(path)
        .with_context(|| format!("Failed to open {label}: {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let read = input
            .read(&mut buffer)
            .with_context(|| format!("Failed to hash {label}: {}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn extract_tar_bz2_directory(archive_path: &Path, output_path: &Path) -> Result<()> {
    let file = fs::File::open(archive_path)
        .with_context(|| format!("Failed to open TTS archive: {}", archive_path.display()))?;
    let decoder = BzDecoder::new(file);
    extract_tar_directory(decoder, archive_path, output_path, "TTS")
}

fn extract_tar_directory(
    reader: impl std::io::Read,
    archive_path: &Path,
    output_path: &Path,
    label: &str,
) -> Result<()> {
    extract_archive_directory(archive_path, output_path, label, |temp_dir| {
        let mut archive = Archive::new(reader);
        unpack_tar_entries_within(&mut archive, temp_dir, label).with_context(|| {
            format!(
                "Failed to extract {label} archive: {}",
                archive_path.display()
            )
        })?;
        Ok(())
    })
}

fn unpack_tar_entries_within<R: std::io::Read>(
    archive: &mut Archive<R>,
    temp_dir: &Path,
    label: &str,
) -> Result<()> {
    for entry in archive.entries()? {
        let mut entry = entry?;
        let entry_type = entry.header().entry_type();
        if entry_type.is_symlink() || entry_type.is_hard_link() {
            anyhow::bail!("{label} archive contains unsupported link entry");
        }
        let entry_path = entry.path()?.into_owned();
        let output_path = contained_tar_entry_path(temp_dir, &entry_path).with_context(|| {
            format!(
                "{label} archive entry escaped output dir: {}",
                entry_path.display()
            )
        })?;
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "Failed to create {label} extraction parent: {}",
                    parent.display()
                )
            })?;
        }
        entry.unpack(&output_path).with_context(|| {
            format!(
                "Failed to unpack {label} archive entry {}",
                entry_path.display()
            )
        })?;
    }
    Ok(())
}

pub(super) fn contained_tar_entry_path(temp_dir: &Path, entry_path: &Path) -> Result<PathBuf> {
    let mut output_path = temp_dir.to_path_buf();
    for component in entry_path.components() {
        match component {
            Component::Normal(part) => output_path.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                anyhow::bail!("unsafe archive path component: {}", entry_path.display());
            }
        }
    }
    if !output_path.starts_with(temp_dir) {
        anyhow::bail!("archive path escaped output dir: {}", entry_path.display());
    }
    Ok(output_path)
}

fn extract_archive_directory(
    archive_path: &Path,
    output_path: &Path,
    label: &str,
    unpack: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let parent = output_path.parent().with_context(|| {
        format!(
            "{label} output path has no parent directory: {}",
            output_path.display()
        )
    })?;
    let temp_dir = output_path.with_extension("extracting");
    if temp_dir.is_dir() {
        fs::remove_dir_all(&temp_dir).with_context(|| {
            format!(
                "Failed to remove temporary TTS extraction dir: {}",
                temp_dir.display()
            )
        })?;
    }
    fs::create_dir_all(&temp_dir).with_context(|| {
        format!(
            "Failed to create temporary {label} extraction dir: {}",
            temp_dir.display()
        )
    })?;

    unpack(&temp_dir)?;

    let extracted_dir = temp_dir.join(output_path.file_name().with_context(|| {
        format!(
            "{label} output path has no directory name: {}",
            output_path.display()
        )
    })?);
    if !extracted_dir.is_dir() {
        anyhow::bail!(
            "{label} archive did not contain expected directory: {}",
            extracted_dir.display()
        );
    }
    if output_path.is_dir() {
        fs::remove_dir_all(output_path).with_context(|| {
            format!(
                "Failed to replace existing TTS model dir: {}",
                output_path.display()
            )
        })?;
    }
    fs::rename(&extracted_dir, output_path).with_context(|| {
        format!(
            "Failed to move extracted {label} from {} to {}",
            extracted_dir.display(),
            output_path.display()
        )
    })?;
    fs::remove_dir_all(&temp_dir).ok();
    fs::remove_file(archive_path).ok();

    if !output_path.starts_with(parent) {
        anyhow::bail!("{label} extraction escaped model root");
    }
    Ok(())
}
