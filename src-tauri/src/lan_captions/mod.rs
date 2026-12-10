pub(crate) mod error;
#[cfg(not(target_os = "ios"))]
pub(crate) mod protocol;
#[cfg(any(target_os = "android", all(test, not(target_os = "ios"))))]
pub(crate) mod sender;

#[cfg(not(any(target_os = "android", target_os = "ios")))]
mod ingress;
#[cfg(not(any(target_os = "android", target_os = "ios")))]
mod pairing;
#[cfg(not(any(target_os = "android", target_os = "ios")))]
mod receiver;
#[cfg(not(any(target_os = "android", target_os = "ios")))]
pub(crate) use receiver::ReceiverSlot;
