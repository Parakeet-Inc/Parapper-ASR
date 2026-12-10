fn main() {
    #[cfg(feature = "asr-ort")]
    {
        // ONNX v1.20.1: https://github.com/onnx/onnx/blob/v1.20.1/onnx/onnx.proto3
        println!("cargo:rerun-if-changed=proto/onnx.proto");
        protobuf_codegen::Codegen::new()
            .pure()
            .cargo_out_dir("onnx_proto")
            .include("proto")
            .input("proto/onnx.proto")
            .run_from_script();
    }
}
