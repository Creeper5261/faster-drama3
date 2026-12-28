fn main() {
    println!("cargo:rerun-if-changed=quantize.cpp");
    println!("cargo:rerun-if-changed=quantize.hpp");
    println!("cargo:rerun-if-changed=bridge.cpp");
    let mut c = cc::Build::new();
    c.cpp(true)
        .std("c++17")
        .files(["quantize.cpp", "bridge.cpp"]);
    if c.get_compiler().is_like_msvc() {
        c.flags(["/arch:AVX2", "/fp:precise"]);
    } else {
        c.flags(["-mavx2", "-mf16c", "-mfma", "-ffp-contract=off"]);
    }
    if std::env::var("TARGET").unwrap().ends_with("windows-gnu") {
        c.cpp_link_stdlib_static(true);
    }
    c.compile("fd3_quant");
}
