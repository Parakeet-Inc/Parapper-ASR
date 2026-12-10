use super::ModelDownloadProgress;
use super::install::{install_downloaded_target, verify_file_integrity};
use crate::model::catalog::FileIntegrity;
use anyhow::{Context, Result};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tauri::{AppHandle, Emitter};
use tokio::{fs::File, io::AsyncWriteExt};

pub(super) struct DownloadTarget {
    pub(super) url: String,
    pub(super) output_path: PathBuf,
    pub(super) file_name: String,
    pub(super) kind: DownloadTargetKind,
    pub(super) integrity: Option<FileIntegrity>,
}

pub(super) const MODEL_ARCHIVE_SHA256_MARKER: &str = ".parapper-archive-sha256";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DownloadTargetKind {
    File,
    LocalFile,
    TarBz2Directory,
}

pub(super) async fn download_file<R: tauri::Runtime>(
    handle: &AppHandle<R>,
    target: &DownloadTarget,
    file_index: usize,
    total_files: usize,
) -> Result<()> {
    let temporary_path = target.output_path.with_extension("download");
    if let Some(parent) = target.output_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create model output dir: {}", parent.display()))?;
    }
    if target.kind == DownloadTargetKind::LocalFile {
        copy_local_model_file(handle, target, file_index, total_files)?;
        return Ok(());
    }
    if try_install_cached_archive(handle, target, &temporary_path, file_index, total_files)? {
        return Ok(());
    }
    let mut response = reqwest::get(&target.url)
        .await
        .with_context(|| format!("Failed to start model download: {}", target.url))?
        .error_for_status()
        .with_context(|| format!("Model download returned an error: {}", target.url))?;
    let total_bytes = response.content_length();
    if let (Some(integrity), Some(actual_size)) = (target.integrity, total_bytes)
        && actual_size != integrity.size
    {
        anyhow::bail!(
            "Model download size header did not match {}: expected {} bytes, got {} bytes",
            target.url,
            integrity.size,
            actual_size
        );
    }
    emit_download_progress(
        handle,
        &target.file_name,
        file_index,
        total_files,
        0,
        total_bytes,
        false,
    );
    let mut file = File::create(&temporary_path).await.with_context(|| {
        format!(
            "Failed to create download file: {}",
            temporary_path.display()
        )
    })?;
    let mut downloaded_bytes = 0_u64;

    while let Some(chunk) = response
        .chunk()
        .await
        .with_context(|| format!("Failed to read model download: {}", target.url))?
    {
        file.write_all(&chunk).await.with_context(|| {
            format!(
                "Failed to write download file: {}",
                temporary_path.display()
            )
        })?;
        downloaded_bytes =
            downloaded_bytes.saturating_add(u64::try_from(chunk.len()).unwrap_or(u64::MAX));
        emit_download_progress(
            handle,
            &target.file_name,
            file_index,
            total_files,
            downloaded_bytes,
            total_bytes,
            false,
        );
    }
    file.flush().await?;
    drop(file);
    install_downloaded_target(target, &temporary_path)?;
    emit_download_progress(
        handle,
        &target.file_name,
        file_index,
        total_files,
        total_bytes.unwrap_or(0),
        total_bytes,
        file_index + 1 == total_files,
    );
    Ok(())
}

fn try_install_cached_archive<R: tauri::Runtime>(
    handle: &AppHandle<R>,
    target: &DownloadTarget,
    temporary_path: &Path,
    file_index: usize,
    total_files: usize,
) -> Result<bool> {
    if !cached_archive_available(target, temporary_path)? {
        return Ok(false);
    }
    if target.integrity.is_some() {
        install_downloaded_archive(handle, target, temporary_path, file_index, total_files)?;
        return Ok(true);
    }

    match install_downloaded_archive(handle, target, temporary_path, file_index, total_files) {
        Ok(()) => Ok(true),
        Err(err) => {
            log::warn!(
                "Failed to install existing model archive {}; downloading it again: {err}",
                temporary_path.display()
            );
            fs::remove_file(temporary_path).ok();
            Ok(false)
        }
    }
}

fn cached_archive_available(target: &DownloadTarget, temporary_path: &Path) -> Result<bool> {
    if target.kind == DownloadTargetKind::File || !temporary_path.is_file() {
        return Ok(false);
    }
    if let Some(integrity) = target.integrity
        && let Err(err) = verify_file_integrity(temporary_path, integrity, "cached model archive")
    {
        log::warn!(
            "Discarding invalid cached model archive {}: {err}",
            temporary_path.display()
        );
        fs::remove_file(temporary_path).with_context(|| {
            format!(
                "Failed to remove invalid cached model archive: {}",
                temporary_path.display()
            )
        })?;
        return Ok(false);
    }
    Ok(true)
}

fn copy_local_model_file<R: tauri::Runtime>(
    handle: &AppHandle<R>,
    target: &DownloadTarget,
    file_index: usize,
    total_files: usize,
) -> Result<()> {
    let source_path = Path::new(&target.url);
    let total_bytes = source_path.metadata().map(|metadata| metadata.len()).ok();
    emit_download_progress(
        handle,
        &target.file_name,
        file_index,
        total_files,
        0,
        total_bytes,
        false,
    );
    let copied_bytes = fs::copy(source_path, &target.output_path).with_context(|| {
        format!(
            "Failed to copy local model file from {} to {}",
            source_path.display(),
            target.output_path.display()
        )
    })?;
    emit_download_progress(
        handle,
        &target.file_name,
        file_index,
        total_files,
        copied_bytes,
        total_bytes,
        file_index + 1 == total_files,
    );
    Ok(())
}

fn install_downloaded_archive<R: tauri::Runtime>(
    handle: &AppHandle<R>,
    target: &DownloadTarget,
    temporary_path: &Path,
    file_index: usize,
    total_files: usize,
) -> Result<()> {
    let downloaded_bytes = temporary_path
        .metadata()
        .map_or(0, |metadata| metadata.len());
    emit_download_progress(
        handle,
        &target.file_name,
        file_index,
        total_files,
        downloaded_bytes,
        Some(downloaded_bytes),
        false,
    );

    install_downloaded_target(target, temporary_path)?;

    emit_download_progress(
        handle,
        &target.file_name,
        file_index,
        total_files,
        downloaded_bytes,
        Some(downloaded_bytes),
        file_index + 1 == total_files,
    );
    Ok(())
}

#[expect(clippy::cast_precision_loss)]
fn emit_download_progress<R: tauri::Runtime>(
    handle: &AppHandle<R>,
    file_name: &str,
    file_index: usize,
    total_files: usize,
    downloaded_bytes: u64,
    total_bytes: Option<u64>,
    finished: bool,
) {
    if total_files == 0 {
        return;
    }

    let file_progress = total_bytes.filter(|total| *total > 0).map_or(0.0, |total| {
        (downloaded_bytes as f64 / total as f64).clamp(0.0, 1.0)
    });
    let progress = ((file_index as f64 + file_progress) / total_files as f64).clamp(0.0, 1.0);
    let _ = handle.emit(
        "parapper://model-download-progress",
        ModelDownloadProgress {
            file_name: file_name.to_string(),
            file_index: file_index + 1,
            total_files,
            downloaded_bytes,
            total_bytes,
            progress: if finished { 1.0 } else { progress },
            finished,
        },
    );
}
