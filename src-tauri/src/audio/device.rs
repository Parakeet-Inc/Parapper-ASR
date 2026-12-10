use anyhow::{Context, Result, bail};
use cpal::{
    Device, HostId, SampleFormat, StreamConfig,
    traits::{DeviceTrait, HostTrait},
};
use serde::{Deserialize, Serialize};

use crate::config::ParapperConfig;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceInfo {
    pub id: String,
    pub host: String,
    pub display_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    input_kind: Option<AudioInputKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    input_address: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    output_kind: Option<AudioOutputKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    output_address: Option<String>,
    pub channels: u16,
    pub sample_rate: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum AudioInputKind {
    BuiltIn,
    Usb,
    Bluetooth,
    Headset,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum AudioOutputKind {
    BuiltInSpeaker,
    Earpiece,
    Usb,
    Bluetooth,
    Headset,
    Hdmi,
    Line,
}

#[derive(Debug)]
pub(crate) struct MissingInputDevice {
    pub host: String,
    pub id: String,
}

impl std::fmt::Display for MissingInputDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "explicit input endpoint was not found: host={}, id={}",
            self.host, self.id
        )
    }
}

impl std::error::Error for MissingInputDevice {}

pub(crate) struct InputDeviceSelection {
    pub device: Device,
    pub stream_config: StreamConfig,
    pub sample_format: SampleFormat,
}

pub(crate) struct OutputDeviceSelection {
    pub device: Device,
}

pub fn collect_input_devices() -> Vec<DeviceInfo> {
    let mut devices = collect_devices(DeviceDirection::Input);
    if LOOPBACK_SUPPORTED {
        // Output devices are exposed as additional "loopback" sources so the user can
        // transcribe whatever is playing through the speakers. cpal records them by
        // building an input stream on the output device (a CoreAudio process tap on
        // macOS, WASAPI loopback on Windows).
        devices.extend(collect_loopback_devices());
    }
    devices
}

pub fn collect_output_devices() -> Vec<DeviceInfo> {
    collect_devices(DeviceDirection::Output)
}

fn collect_devices(direction: DeviceDirection) -> Vec<DeviceInfo> {
    let mut devices = Vec::new();
    for host_id in available_non_asio_hosts() {
        let Ok(host) = cpal::host_from_id(host_id) else {
            continue;
        };
        let Ok(host_devices) = direction.devices(&host) else {
            continue;
        };

        for device in host_devices {
            let Some(device_info) = device_info(host_id, &device, direction) else {
                continue;
            };
            devices.push(device_info);
        }
    }

    devices
}

pub(crate) fn selected_input_device(config: &ParapperConfig) -> Result<InputDeviceSelection> {
    if let (Some(host), Some(id)) = (
        config.input.device_host.as_deref(),
        config.input.device_id.as_deref(),
    ) {
        #[cfg(target_os = "android")]
        return selected_input_device_strict(host, id);
        #[cfg(not(target_os = "android"))]
        if let Some(real_host) = loopback_source_host(host) {
            if LOOPBACK_SUPPORTED && let Some(selected) = find_loopback_device(real_host, id)? {
                return Ok(selected);
            }
        } else if let Some(selected) = find_input_device(host, id)? {
            return Ok(selected);
        }
    }

    default_input_device()
}

/// Resolves an explicitly configured input endpoint without falling back to a
/// default device or another capture mode.
pub(crate) fn selected_input_device_strict(host: &str, id: &str) -> Result<InputDeviceSelection> {
    resolve_input_device_strict_with(
        host,
        id,
        LOOPBACK_SUPPORTED,
        find_input_device,
        find_loopback_device,
    )
}

fn resolve_input_device_strict_with<T, FindPhysical, FindLoopback>(
    host: &str,
    id: &str,
    loopback_supported: bool,
    mut find_physical: FindPhysical,
    mut find_loopback: FindLoopback,
) -> Result<T>
where
    FindPhysical: FnMut(&str, &str) -> Result<Option<T>>,
    FindLoopback: FnMut(&str, &str) -> Result<Option<T>>,
{
    let selected = if let Some(real_host) = loopback_source_host(host) {
        if !loopback_supported {
            bail!(
                "explicit input endpoint uses unsupported loopback capture: host={host}, id={id}"
            );
        }
        find_loopback(real_host, id)
    } else {
        find_physical(host, id)
    }
    .with_context(|| format!("failed to resolve explicit input endpoint: host={host}, id={id}"))?;

    selected
        .ok_or_else(|| MissingInputDevice {
            host: host.to_owned(),
            id: id.to_owned(),
        })
        .map_err(Into::into)
}

pub(crate) fn selected_output_device_by_id(
    host: Option<&str>,
    id: Option<&str>,
) -> Result<OutputDeviceSelection> {
    if let (Some(host), Some(id)) = (host, id)
        && let Some(selected) = find_output_device(host, id)?
    {
        return Ok(selected);
    }

    default_output_device()
}

fn find_input_device(host_name: &str, device_id: &str) -> Result<Option<InputDeviceSelection>> {
    for host_id in available_non_asio_hosts() {
        if host_name_from_id(host_id) != host_name {
            continue;
        }
        let host = cpal::host_from_id(host_id)?;
        let input_devices = DeviceDirection::Input.devices(&host)?;
        for device in input_devices {
            let Some(device_info) = device_info(host_id, &device, DeviceDirection::Input) else {
                continue;
            };
            if device_info.id == device_id {
                let default_config = super::platform_stream::input_config(&device)?;
                return Ok(Some(InputDeviceSelection {
                    device,
                    stream_config: default_config.config(),
                    sample_format: default_config.sample_format(),
                }));
            }
        }
    }

    Ok(None)
}

fn find_output_device(host_name: &str, device_id: &str) -> Result<Option<OutputDeviceSelection>> {
    for host_id in available_non_asio_hosts() {
        if host_name_from_id(host_id) != host_name {
            continue;
        }
        let host = cpal::host_from_id(host_id)?;
        let output_devices = DeviceDirection::Output.devices(&host)?;
        for device in output_devices {
            let Some(device_info) = device_info(host_id, &device, DeviceDirection::Output) else {
                continue;
            };
            if device_info.id == device_id {
                return Ok(Some(OutputDeviceSelection { device }));
            }
        }
    }

    Ok(None)
}

/// Loopback (system-audio) capture is only wired up on platforms where cpal records an
/// output device by building an input stream on it: a `CoreAudio` process tap on macOS
/// (requires macOS 14.4+) and `WASAPI` loopback on Windows.
#[cfg(any(target_os = "macos", target_os = "windows"))]
const LOOPBACK_SUPPORTED: bool = true;
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
const LOOPBACK_SUPPORTED: bool = false;

/// Suffix appended to a host name to mark a device entry as a loopback capture source.
/// A real host name never contains it, so it round-trips unambiguously through the saved
/// `input_device_host`/`input_device_id` config and back into device resolution.
const LOOPBACK_HOST_SUFFIX: &str = " (Loopback)";

fn loopback_host_label(real_host: &str) -> String {
    format!("{real_host}{LOOPBACK_HOST_SUFFIX}")
}

/// Returns the underlying host name if `host_label` refers to a loopback source.
fn loopback_source_host(host_label: &str) -> Option<&str> {
    host_label.strip_suffix(LOOPBACK_HOST_SUFFIX)
}

fn collect_loopback_devices() -> Vec<DeviceInfo> {
    let mut devices = Vec::new();
    for host_id in available_non_asio_hosts() {
        let Ok(host) = cpal::host_from_id(host_id) else {
            continue;
        };
        let Ok(output_devices) = host.output_devices() else {
            continue;
        };
        for device in output_devices {
            let Some(device_info) = loopback_device_info(host_id, &device) else {
                continue;
            };
            devices.push(device_info);
        }
    }

    devices
}

fn loopback_device_info(host_id: HostId, device: &Device) -> Option<DeviceInfo> {
    let default_config = device.default_output_config().ok()?;
    let stream_config = default_config.config();
    Some(DeviceInfo {
        id: device_id(device),
        host: loopback_host_label(&host_name_from_id(host_id)),
        display_name: device_name(device),
        input_kind: None,
        input_address: None,
        output_kind: None,
        output_address: None,
        channels: stream_config.channels,
        sample_rate: stream_config.sample_rate,
    })
}

fn find_loopback_device(host_name: &str, device_id: &str) -> Result<Option<InputDeviceSelection>> {
    for host_id in available_non_asio_hosts() {
        if host_name_from_id(host_id) != host_name {
            continue;
        }
        let host = cpal::host_from_id(host_id)?;
        for device in host.output_devices()? {
            let Some(device_info) = loopback_device_info(host_id, &device) else {
                continue;
            };
            if device_info.id == device_id {
                // A CoreAudio process tap records silence without the System Audio
                // Recording permission, so require it before starting capture.
                super::ensure_system_audio_permission()?;
                return Ok(Some(loopback_selection(device)?));
            }
        }
    }

    Ok(None)
}

/// Builds an input selection that captures an output device's audio via loopback.
///
/// The source device is the output device itself; cpal transparently creates the
/// process tap / loopback stream when an input stream is built on it. Because the
/// device has no input configuration, the stream is driven by its output format
/// (`default_output_config`).
fn loopback_selection(device: Device) -> Result<InputDeviceSelection> {
    let default_config = device.default_output_config()?;
    Ok(InputDeviceSelection {
        stream_config: default_config.config(),
        sample_format: default_config.sample_format(),
        device,
    })
}

fn default_input_device() -> Result<InputDeviceSelection> {
    for host_id in available_non_asio_hosts() {
        let host = cpal::host_from_id(host_id)?;
        let Some(device) = host.default_input_device() else {
            continue;
        };
        if device_info(host_id, &device, DeviceDirection::Input).is_none() {
            continue;
        }
        let default_config = super::platform_stream::input_config(&device)?;
        return Ok(InputDeviceSelection {
            device,
            stream_config: default_config.config(),
            sample_format: default_config.sample_format(),
        });
    }

    bail!("No input audio device is available")
}

fn default_output_device() -> Result<OutputDeviceSelection> {
    for host_id in available_non_asio_hosts() {
        let host = cpal::host_from_id(host_id)?;
        let Some(device) = host.default_output_device() else {
            continue;
        };
        if device_info(host_id, &device, DeviceDirection::Output).is_none() {
            continue;
        }
        return Ok(OutputDeviceSelection { device });
    }

    bail!("No output audio device is available")
}

fn device_info(host_id: HostId, device: &Device, direction: DeviceDirection) -> Option<DeviceInfo> {
    let default_config = direction.default_config(device)?;
    let stream_config = default_config.config();
    #[cfg(target_os = "android")]
    let (input_kind, input_address, output_kind, output_address) =
        match (direction, device.description()) {
            (DeviceDirection::Input, Ok(description)) => {
                let kind = android_input_kind(&description);
                let address = if kind == Some(AudioInputKind::BuiltIn) {
                    description.address().map(str::to_owned)
                } else {
                    None
                };
                (kind, address, None, None)
            }
            (DeviceDirection::Output, Ok(description)) => {
                let (kind, address) = android_output_label_parts(&description);
                (None, None, kind, address.map(str::to_owned))
            }
            (_, Err(_)) => (None, None, None, None),
        };
    #[cfg(not(target_os = "android"))]
    let (input_kind, input_address, output_kind, output_address) = (None, None, None, None);
    Some(DeviceInfo {
        id: device_id(device),
        host: host_name_from_id(host_id),
        display_name: device_name(device),
        input_kind,
        input_address,
        output_kind,
        output_address,
        channels: stream_config.channels,
        sample_rate: stream_config.sample_rate,
    })
}

#[derive(Debug, Clone, Copy)]
enum DeviceDirection {
    Input,
    Output,
}

impl DeviceDirection {
    fn devices(self, host: &cpal::Host) -> Result<Box<dyn Iterator<Item = Device>>> {
        #[cfg(target_os = "android")]
        {
            // The default route is selected separately and has no physical device ID.
            let notification_speakers = match self {
                Self::Input => Vec::new(),
                Self::Output => super::android_output::notification_speaker_ids()?,
            };
            Ok(Box::new(host.devices()?.filter(move |device| {
                let Some(id) = device.id().ok().and_then(|id| {
                    super::platform_stream::aaudio_device_id(&id.1)
                        .ok()
                        .flatten()
                }) else {
                    return false;
                };
                !notification_speakers.contains(&id)
                    && device
                        .description()
                        .is_ok_and(|description| self.accepts_android_device(&description))
            })))
        }
        #[cfg(not(target_os = "android"))]
        match self {
            Self::Input => Ok(Box::new(host.input_devices()?)),
            Self::Output => Ok(Box::new(host.output_devices()?)),
        }
    }

    #[cfg(any(target_os = "android", test))]
    fn accepts_android_device(self, description: &cpal::DeviceDescription) -> bool {
        use cpal::DeviceDirection::{Duplex, Input, Output};

        match self {
            Self::Input => {
                matches!(description.direction(), Input | Duplex)
                    && android_input_kind(description).is_some()
            }
            Self::Output => {
                matches!(description.direction(), Output | Duplex)
                    && android_output_label_parts(description).0.is_some()
            }
        }
    }

    fn default_config(self, device: &Device) -> Option<cpal::SupportedStreamConfig> {
        match self {
            Self::Input => device.default_input_config().ok(),
            Self::Output => device.default_output_config().ok(),
        }
    }
}

#[cfg(any(target_os = "android", test))]
fn android_input_kind(description: &cpal::DeviceDescription) -> Option<AudioInputKind> {
    use cpal::{DeviceType, InterfaceType};

    match (description.interface_type(), description.device_type()) {
        (InterfaceType::BuiltIn, DeviceType::Microphone) => Some(AudioInputKind::BuiltIn),
        (InterfaceType::Usb, _) => Some(AudioInputKind::Usb),
        (InterfaceType::Bluetooth, DeviceType::Headset) => Some(AudioInputKind::Bluetooth),
        (_, DeviceType::Headset) => Some(AudioInputKind::Headset),
        _ => None,
    }
}

#[cfg(any(target_os = "android", test))]
fn android_output_label_parts(
    description: &cpal::DeviceDescription,
) -> (Option<AudioOutputKind>, Option<&str>) {
    use cpal::{DeviceType, InterfaceType};

    let kind = match (description.interface_type(), description.device_type()) {
        (InterfaceType::BuiltIn, DeviceType::Speaker) => AudioOutputKind::BuiltInSpeaker,
        (InterfaceType::BuiltIn, DeviceType::Earpiece) => AudioOutputKind::Earpiece,
        (InterfaceType::Usb, _) => AudioOutputKind::Usb,
        (InterfaceType::Bluetooth, _) => AudioOutputKind::Bluetooth,
        (InterfaceType::Hdmi, _) => AudioOutputKind::Hdmi,
        (InterfaceType::Line, _) => AudioOutputKind::Line,
        (_, DeviceType::Headphones | DeviceType::Headset) => AudioOutputKind::Headset,
        _ => return (None, None),
    };
    let address = if matches!(
        kind,
        AudioOutputKind::BuiltInSpeaker | AudioOutputKind::Earpiece
    ) {
        description.address()
    } else {
        None
    };
    (Some(kind), address)
}

fn available_non_asio_hosts() -> impl Iterator<Item = HostId> {
    cpal::available_hosts()
        .into_iter()
        .filter(|host| host_name_from_id(*host) != "Asio")
}

fn host_name_from_id(host_id: HostId) -> String {
    format!("{host_id:?}")
}

fn device_id(device: &Device) -> String {
    device
        .id()
        .map_or_else(|_| device_name(device), |id| id.to_string())
}

fn device_name(device: &Device) -> String {
    if let Ok(description) = device.description() {
        if let Some(extended_name) = description.extended().first()
            && !extended_name.trim().is_empty()
        {
            return normalize_device_name(extended_name);
        }

        let name = description.name();

        #[cfg(target_os = "windows")]
        {
            if let Some(manufacturer) = description.manufacturer() {
                return normalize_device_name(&format!("{name} ({manufacturer})"));
            }
            if let Some(driver) = description.driver() {
                return normalize_device_name(&format!("{name} ({driver})"));
            }
        }

        return normalize_device_name(name);
    }

    #[allow(deprecated)]
    device.name().map_or_else(
        |_| "Unknown Device".to_string(),
        |name| normalize_device_name(&name),
    )
}

#[cfg(target_os = "windows")]
fn normalize_device_name(name: &str) -> String {
    if name.contains(" - ") {
        name.replace(" - ", " (") + ")"
    } else {
        name.to_string()
    }
}

#[cfg(not(target_os = "windows"))]
fn normalize_device_name(name: &str) -> String {
    name.to_string()
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::{
        AudioInputKind, AudioOutputKind, DeviceDirection, android_input_kind,
        android_output_label_parts, resolve_input_device_strict_with,
    };
    use cpal::{
        DeviceDescriptionBuilder,
        DeviceDirection::{Duplex, Input, Output},
        DeviceType::{Earpiece, Headphones, Headset, Microphone, Speaker, Tuner, Unknown, Virtual},
        InterfaceType::{
            Bluetooth, BuiltIn, Hdmi, Line, Unknown as UnknownInterface, Usb,
            Virtual as VirtualInterface,
        },
    };

    #[test]
    fn android_lists_microphones_and_playback_outputs_by_kind() {
        let routes = [
            ("Built-in mic", Input, BuiltIn, Microphone, ""),
            ("Top mic", Input, BuiltIn, Microphone, "top"),
            ("Bottom mic", Input, BuiltIn, Microphone, "bottom"),
            ("Back mic", Input, BuiltIn, Microphone, "back"),
            ("Speaker", Output, BuiltIn, Speaker, "speaker_raw"),
            ("Earpiece", Output, BuiltIn, Earpiece, "earpiece_raw"),
            ("USB audio", Duplex, Usb, Unknown, ""),
            ("USB speaker", Output, Usb, Unknown, "usb_raw"),
            (
                "Bluetooth speaker",
                Output,
                Bluetooth,
                Speaker,
                "bluetooth_raw",
            ),
            ("Wired headphones", Output, UnknownInterface, Headphones, ""),
            ("Display", Output, Hdmi, Unknown, ""),
            ("Line output", Output, Line, Unknown, ""),
            ("Telephony", Output, UnknownInterface, Unknown, ""),
            ("FM out", Output, UnknownInterface, Tuner, ""),
            (
                "Remote submix output",
                Output,
                VirtualInterface,
                Virtual,
                "",
            ),
            ("Bluetooth headset", Input, Bluetooth, Headset, ""),
            ("Bluetooth broadcast", Input, Bluetooth, Unknown, ""),
            ("Wired headset", Input, UnknownInterface, Headset, ""),
            ("Telephone receiver", Input, UnknownInterface, Unknown, ""),
            ("Remote submix", Input, VirtualInterface, Virtual, ""),
            ("FM tuner", Input, UnknownInterface, Tuner, ""),
            ("Echo reference", Input, UnknownInterface, Unknown, ""),
        ]
        .map(|(name, direction, interface, device_type, address)| {
            DeviceDescriptionBuilder::new(name.to_owned())
                .direction(direction)
                .interface_type(interface)
                .device_type(device_type)
                .address(address)
                .build()
        });

        let inputs: Vec<_> = routes
            .iter()
            .filter(|description| DeviceDirection::Input.accepts_android_device(description))
            .map(|description| (description.name(), android_input_kind(description)))
            .collect();
        assert_eq!(
            inputs,
            [
                ("Built-in mic", Some(AudioInputKind::BuiltIn)),
                ("Top mic", Some(AudioInputKind::BuiltIn)),
                ("Bottom mic", Some(AudioInputKind::BuiltIn)),
                ("Back mic", Some(AudioInputKind::BuiltIn)),
                ("USB audio", Some(AudioInputKind::Usb)),
                ("Bluetooth headset", Some(AudioInputKind::Bluetooth)),
                ("Wired headset", Some(AudioInputKind::Headset)),
            ]
        );
        let outputs: Vec<_> = routes
            .iter()
            .filter(|description| DeviceDirection::Output.accepts_android_device(description))
            .map(|description| (description.name(), android_output_label_parts(description)))
            .collect();
        assert_eq!(
            outputs,
            [
                (
                    "Speaker",
                    (Some(AudioOutputKind::BuiltInSpeaker), Some("speaker_raw"))
                ),
                (
                    "Earpiece",
                    (Some(AudioOutputKind::Earpiece), Some("earpiece_raw"))
                ),
                ("USB audio", (Some(AudioOutputKind::Usb), None)),
                ("USB speaker", (Some(AudioOutputKind::Usb), None)),
                (
                    "Bluetooth speaker",
                    (Some(AudioOutputKind::Bluetooth), None)
                ),
                ("Wired headphones", (Some(AudioOutputKind::Headset), None)),
                ("Display", (Some(AudioOutputKind::Hdmi), None)),
                ("Line output", (Some(AudioOutputKind::Line), None)),
            ]
        );
    }

    #[test]
    fn strict_resolver_returns_exact_physical_match_without_trying_loopback() {
        let physical_calls = Cell::new(0);
        let loopback_calls = Cell::new(0);

        let selected = resolve_input_device_strict_with(
            "WASAPI",
            "mic-1",
            true,
            |host, id| {
                physical_calls.set(physical_calls.get() + 1);
                assert_eq!((host, id), ("WASAPI", "mic-1"));
                Ok(Some("physical"))
            },
            |_host, _id| {
                loopback_calls.set(loopback_calls.get() + 1);
                Ok(Some("loopback"))
            },
        )
        .expect("exact physical endpoint should resolve");

        assert_eq!(selected, "physical");
        assert_eq!(physical_calls.get(), 1);
        assert_eq!(loopback_calls.get(), 0);
    }

    #[test]
    fn strict_resolver_reports_physical_miss_without_trying_another_resolver() {
        let physical_calls = Cell::new(0);
        let loopback_calls = Cell::new(0);

        let error = resolve_input_device_strict_with::<(), _, _>(
            "WASAPI",
            "missing-mic",
            true,
            |_host, _id| {
                physical_calls.set(physical_calls.get() + 1);
                Ok(None)
            },
            |_host, _id| {
                loopback_calls.set(loopback_calls.get() + 1);
                Ok(None)
            },
        )
        .expect_err("a missing explicit endpoint must fail");

        assert_eq!(
            error.to_string(),
            "explicit input endpoint was not found: host=WASAPI, id=missing-mic"
        );
        let missing = error
            .downcast_ref::<super::MissingInputDevice>()
            .expect("missing devices must be distinguishable from stream failures");
        assert_eq!(
            (missing.host.as_str(), missing.id.as_str()),
            ("WASAPI", "missing-mic")
        );
        assert_eq!(physical_calls.get(), 1);
        assert_eq!(loopback_calls.get(), 0);
    }

    #[test]
    fn strict_resolver_returns_exact_loopback_match_without_trying_physical() {
        let physical_calls = Cell::new(0);
        let loopback_calls = Cell::new(0);

        let selected = resolve_input_device_strict_with(
            "WASAPI (Loopback)",
            "speakers-1",
            true,
            |_host, _id| {
                physical_calls.set(physical_calls.get() + 1);
                Ok(Some("physical"))
            },
            |host, id| {
                loopback_calls.set(loopback_calls.get() + 1);
                assert_eq!((host, id), ("WASAPI", "speakers-1"));
                Ok(Some("loopback"))
            },
        )
        .expect("exact loopback endpoint should resolve");

        assert_eq!(selected, "loopback");
        assert_eq!(physical_calls.get(), 0);
        assert_eq!(loopback_calls.get(), 1);
    }

    #[test]
    fn strict_resolver_reports_loopback_miss_without_trying_physical() {
        let physical_calls = Cell::new(0);
        let loopback_calls = Cell::new(0);

        let error = resolve_input_device_strict_with::<(), _, _>(
            "WASAPI (Loopback)",
            "missing-speakers",
            true,
            |_host, _id| {
                physical_calls.set(physical_calls.get() + 1);
                Ok(None)
            },
            |_host, _id| {
                loopback_calls.set(loopback_calls.get() + 1);
                Ok(None)
            },
        )
        .expect_err("a missing explicit loopback endpoint must fail");

        assert_eq!(
            error.to_string(),
            "explicit input endpoint was not found: host=WASAPI (Loopback), id=missing-speakers"
        );
        assert_eq!(physical_calls.get(), 0);
        assert_eq!(loopback_calls.get(), 1);
    }

    #[test]
    fn strict_resolver_rejects_unsupported_loopback_without_calling_resolvers() {
        let physical_calls = Cell::new(0);
        let loopback_calls = Cell::new(0);

        let error = resolve_input_device_strict_with::<(), _, _>(
            "ALSA (Loopback)",
            "speakers-1",
            false,
            |_host, _id| {
                physical_calls.set(physical_calls.get() + 1);
                Ok(None)
            },
            |_host, _id| {
                loopback_calls.set(loopback_calls.get() + 1);
                Ok(None)
            },
        )
        .expect_err("unsupported loopback must fail explicitly");

        assert_eq!(
            error.to_string(),
            "explicit input endpoint uses unsupported loopback capture: host=ALSA (Loopback), id=speakers-1"
        );
        assert_eq!(physical_calls.get(), 0);
        assert_eq!(loopback_calls.get(), 0);
    }
}
