use super::ParapperConfig;
use anyhow::{Context, Result};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

impl ParapperConfig {
    pub(crate) fn load_for_startup(path: &Path) -> Result<(Self, Option<PathBuf>)> {
        match Self::load(path) {
            Ok(config) => Ok((config, None)),
            Err(error) => {
                let backup = backup_unreadable_config(path)?;
                log::warn!(
                    "Saved configuration could not be loaded: {error:#}. Backup: {}",
                    backup.display()
                );
                Ok((Self::default(), Some(backup)))
            }
        }
    }

    pub fn load(path: &Path) -> Result<Self> {
        if !path.is_file() {
            return Ok(Self::default());
        }

        let content = fs::read_to_string(path)
            .with_context(|| format!("Failed to read config: {}", path.display()))?;
        let explicit_schema_requested = match serde_json::from_str::<serde_json::Value>(&content) {
            Ok(serde_json::Value::Object(object)) => {
                object.contains_key("capture_endpoint")
                    || object.contains_key("recognition_sources")
                    || object.get("stt_profiles").is_some_and(|profiles| {
                        profiles
                            .as_array()
                            .is_none_or(|profiles| !profiles.is_empty())
                    })
            }
            Ok(_) | Err(_) => false,
        };
        match serde_json::from_str::<Self>(&content) {
            Ok(config) => {
                let config = config.normalized();
                if explicit_schema_requested {
                    if config.input.capture_endpoint.is_none()
                        && config.input.recognition_sources.is_empty()
                        && config.stt_profiles.is_empty()
                    {
                        return Err(anyhow::anyhow!(
                            "explicit capture config must include capture_endpoint and recognition_sources"
                        ))
                        .with_context(|| {
                            format!("Invalid explicit capture config: {}", path.display())
                        });
                    }
                    config.validate().with_context(|| {
                        format!("Invalid explicit capture config: {}", path.display())
                    })?;
                }
                Ok(config)
            }
            Err(err) if explicit_schema_requested => Err(err).with_context(|| {
                format!(
                    "Failed to parse explicit capture config: {}",
                    path.display()
                )
            }),
            Err(err) => {
                log::warn!(
                    "Failed to parse config: {}. Falling back to default config. Error: {err}",
                    path.display()
                );
                Ok(Self::default())
            }
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create config dir: {}", parent.display()))?;
        }

        let content = serde_json::to_string_pretty(self)?;
        fs::write(path, content)
            .with_context(|| format!("Failed to write config: {}", path.display()))
    }
}

fn backup_unreadable_config(path: &Path) -> Result<PathBuf> {
    let content = fs::read(path)
        .with_context(|| format!("Failed to read settings for backup: {}", path.display()))?;
    let backup = path.with_extension(format!(
        "invalid-{}-{}.json",
        chrono::Utc::now().timestamp_micros(),
        std::process::id()
    ));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(&backup)
        .with_context(|| format!("Failed to create settings backup: {}", backup.display()))?;
    file.write_all(&content)
        .and_then(|()| file.sync_all())
        .with_context(|| format!("Failed to write settings backup: {}", backup.display()))?;
    Ok(backup)
}
