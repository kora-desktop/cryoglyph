//! Parses the text shader at build time.
//!
//! The parsed naga module ships in the binary, so a phone does not spend its launch parsing WGSL.
//! The web keeps WGSL, which WebGPU takes as it is.

use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let shader = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("src/shader.wgsl");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("shader.naga");

    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed={}", shader.display());

    let data = if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        Vec::new()
    } else {
        let source = fs::read_to_string(&shader).expect("read the shader");
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|error| {
            panic!(
                "the text shader does not parse:\n{}",
                error.emit_to_string(&source)
            )
        });
        bincode::serialize(&module).expect("serialize the module")
    };

    fs::write(out, data).expect("write the module");
}
