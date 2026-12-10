//! Browser bindings for the shared speech segmentation and feature extractor.
#![cfg(any(target_arch = "wasm32", test))]

mod config;

#[cfg(target_arch = "wasm32")]
mod kanaria;

#[cfg(target_arch = "wasm32")]
mod nemotron;

#[cfg(target_arch = "wasm32")]
mod noise;

#[cfg(target_arch = "wasm32")]
mod web;
