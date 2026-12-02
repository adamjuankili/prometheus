//! Lists a console container's GFX10 code in SP3 syntax with byte offsets,
//! and its root layout and used resources (offline, for study).
//!
//! `cargo run -p victory-shader --example disasm -- <container>`

fn main() {
    let path = std::env::args().nth(1).expect("a container");
    let bytes = std::fs::read(&path).expect("read");
    let c = victory_shader::Container::parse(&bytes).expect("container");
    let dxil = c
        .part(victory_shader::FourCC::DXIL)
        .or(c.part(victory_shader::FourCC::ACCC))
        .expect("DXIL part");
    for p in victory_shader::native_programs(dxil.data).expect("programs") {
        println!("stage {:?} wave64 {}", p.stage, p.wave64);
        for (i, l) in p.layout.iter().enumerate() {
            println!("layout[{i}] {l:?}");
        }
        for u in &p.used {
            println!("used {u:?}");
        }
        for inst in victory_shader::gfx10::decode(&p.code).expect("decode") {
            println!("{:#06x}: {}", inst.offset, inst.text(p.wave64));
        }
    }
}
