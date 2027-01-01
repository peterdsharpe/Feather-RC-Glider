//! Packs files for the page, or unpacks them: see lib.rs.

use std::{fs, path::Path};

fn main() {
    let all: Vec<String> = std::env::args().skip(1).collect();
    let Some((folder, files)) = all.split_last().filter(|(_, files)| !files.is_empty()) else {
        eprintln!("pack FILE... FOLDER: of each .bin a .pack in the folder, of each .pack the .bin");
        std::process::exit(2);
    };
    for file in files.iter().map(Path::new) {
        let name = file.file_stem().and_then(|n| n.to_str()).unwrap_or_default();
        let bytes = fs::read(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        let (to, out) = if file.extension().is_some_and(|e| e == "pack") {
            (format!("{folder}/{name}.bin"), pack::unpack(&bytes).unwrap_or_else(|| panic!("{} is broken", file.display())))
        } else {
            let (out, back) = pack::pack(name, &bytes).unwrap_or_else(|| panic!("{} is not as layouts.rs has it", file.display()));
            assert!(pack::unpack(&out) == Some(back), "{name} does not come back");
            (format!("{folder}/{name}.pack"), out)
        };
        // Whole, then renamed into its place, as others read the folder meanwhile
        fs::write(format!("{to}.part"), &out).and_then(|()| fs::rename(format!("{to}.part"), &to)).unwrap_or_else(|e| panic!("{to}: {e}"));
        println!("{to}: {:.0} kB of {:.0}", out.len() as f64 / 1e3, bytes.len() as f64 / 1e3);
    }
}
