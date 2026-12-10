use parapper_models::noise_spectrum::NoiseSpectrum;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct NoiseFrames(NoiseSpectrum);

#[wasm_bindgen]
impl NoiseFrames {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self(NoiseSpectrum::new())
    }

    pub fn analyze(&mut self, hop: &[f32]) -> Result<Vec<f32>, JsValue> {
        self.0.analyze(hop).map_err(crate::web::js_error)
    }

    pub fn synthesize(&mut self, spectrum: &[f32]) -> Result<Vec<f32>, JsValue> {
        self.0.synthesize(spectrum).map_err(crate::web::js_error)
    }
}
