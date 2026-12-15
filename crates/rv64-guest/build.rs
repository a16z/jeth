use std::{env, fs, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=link.ld");
    println!("cargo:rerun-if-env-changed=JETH_GUEST_LAYOUT");
    println!("cargo:rerun-if-env-changed=JETH_GUEST_LAYOUT_FILE");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("none") {
        return;
    }

    let profile = if let Some(path) = env::var_os("JETH_GUEST_LAYOUT_FILE") {
        let path = PathBuf::from(path);
        println!("cargo:rerun-if-changed={}", path.display());
        fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("cannot read guest layout {}: {err}", path.display()))
    } else {
        env::var("JETH_GUEST_LAYOUT")
            .expect("set JETH_GUEST_LAYOUT_FILE or supply the layout JSON in JETH_GUEST_LAYOUT")
    };
    let layout: serde_json::Value =
        serde_json::from_str(&profile).expect("guest layout must contain valid JSON");
    let layout = layout
        .as_object()
        .expect("guest layout must be a JSON object");
    let mut constants = String::new();
    for name in [
        "advice_start",
        "advice_length",
        "output_start",
        "output_size",
        "heap_capacity",
        "stack_size",
        "stack_canary_size",
        "ram_start",
    ] {
        let value = layout
            .get(name)
            .unwrap_or_else(|| panic!("guest layout is missing {name}"))
            .as_u64()
            .unwrap_or_else(|| {
                panic!("guest layout requires an unsigned 64-bit integer for {name}")
            });
        println!("cargo:rustc-link-arg=--defsym=__jeth_{name}={value}");
        if matches!(
            name,
            "advice_start" | "advice_length" | "output_start" | "output_size" | "heap_capacity"
        ) {
            constants.push_str(&format!(
                "const {}: usize = {value};\n",
                name.to_uppercase()
            ));
        }
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo supplies OUT_DIR"));
    fs::write(out.join("block_layout.rs"), constants).expect("write guest layout constants");
}
