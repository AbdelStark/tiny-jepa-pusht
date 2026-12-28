fn main() {
    // The default install name embeds the build checkout and breaks relocatable C clients.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo::rustc-link-arg-cdylib=-Wl,-install_name,@rpath/libjepa_pusht.dylib");
    }
}
