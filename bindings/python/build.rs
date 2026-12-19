fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match os.as_str() {
        "windows" => {}
        "macos" => println!("cargo:rustc-link-arg=-Wl,-export_dynamic"),
        _ => println!("cargo:rustc-link-arg=-rdynamic"),
    }
    // Unix wheels link the shared Ladybug core (see build_wheel.py). Keep its
    // directory on the link-time rpath so wheel repair can find and bundle it.
    println!("cargo:rerun-if-env-changed=LBUG_LIBRARY_DIR");
    if let Ok(lib_dir) = std::env::var("LBUG_LIBRARY_DIR") {
        if os != "windows" && !lib_dir.is_empty() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
        }
    }
}
