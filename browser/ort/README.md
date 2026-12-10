# Browser ONNX Runtime

The static build packages ORT Web 1.27.0 from npm and a matching WASM build
compiled with Relaxed SIMD, pthreads and `-ffp-contract=off`. Recognition
selects the custom build when the ASR Worker can use multiple threads and
the browser supports Relaxed SIMD. It downloads one WASM binary per start.
The audio and ASR Workers keep their own thread counts and use the same
binary. ORT checks whether the host can use mixed unsigned/signed integer
dot products.

The source archive hash and uncompressed artifact hashes are in
[`build.json`](build.json). From the extracted ORT source, build with
Emscripten 4.0.23 and Ninja.

```sh
python tools/ci_build/build.py --build_dir build-wasm --config Release \
  --update --build --build_wasm --enable_wasm_simd --enable_wasm_relaxed_simd \
  --enable_wasm_threads --emsdk_version 4.0.23 --skip_tests --skip_submodule_sync \
  --disable_wasm_exception_catching --enable_wasm_api_exception_catching \
  --disable_rtti --cmake_generator Ninja --targets onnxruntime_webassembly \
  --cmake_extra_defines CMAKE_POLICY_VERSION_MINIMUM=3.5 \
  CMAKE_C_FLAGS=-ffp-contract=off CMAKE_CXX_FLAGS=-ffp-contract=off
```

Use the generated `ort-wasm-relaxedsimd-threaded.mjs` and `.wasm` together.
Disassemble the WASM and check that it contains the Relaxed integer dot
product and no Relaxed floating-point multiply-add instructions. Update the
gzip archives and the uncompressed hashes together after validation.

[ONNX Runtime build documentation](https://onnxruntime.ai/docs/build/web.html)
