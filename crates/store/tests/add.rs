//! `Store::add`: files already on this machine, into the store (issue #5).

#![forbid(unsafe_code)]

use aie_gguf::write::Writer;
use aie_gguf::{GgmlType, Value};
use aie_store::{AddMode, LocalRef, ModelRef, Progress, Source, Store};
use std::path::{Path, PathBuf};

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn dir(name: &str) -> Dir {
    let d = std::env::temp_dir().join(format!("aie-add-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    Dir(d)
}

fn gguf(path: &Path, split: Option<(u16, u16)>, tensor: &str) {
    let mut w = Writer::new().str("general.architecture", "x");
    if let Some((count, no)) = split {
        w = w
            .kv("split.count", Value::U16(count))
            .kv("split.no", Value::U16(no));
    }
    w.tensor(tensor, GgmlType::F32, &[256])
        .write_file(path)
        .unwrap();
}

fn added(name: &str) -> LocalRef {
    LocalRef::new(name, None).unwrap()
}

#[tokio::test]
async fn adds_a_file_by_hard_link_and_finds_it_by_name() {
    let d = dir("one");
    let src = d.0.join("src/model.gguf");
    std::fs::create_dir_all(src.parent().unwrap()).unwrap();
    gguf(&src, None, "a");
    let store = Store::open(d.0.join("store")).unwrap();
    let mut events: Vec<Progress> = Vec::new();
    let m = store
        .add(&src, &added("mine"), AddMode::LinkOrCopy, &mut |p| {
            events.push(p)
        })
        .await
        .unwrap();
    assert_eq!(m.manifest.name, "local/mine:latest");
    assert!(
        matches!(&m.manifest.source, Source::Local { name, tag, .. } if name == "mine" && tag == "latest")
    );
    assert_eq!(
        std::fs::read(&m.path).unwrap(),
        std::fs::read(&src).unwrap()
    );
    assert_eq!(events.last().unwrap().done, events.last().unwrap().total);
    // Same filesystem: the blob is the original's inode, no copy.
    use std::os::unix::fs::MetadataExt;
    assert_eq!(
        std::fs::metadata(store.blob_path(&m.manifest.files[0].sha256))
            .unwrap()
            .ino(),
        std::fs::metadata(&src).unwrap().ino()
    );

    let r = ModelRef::parse("local/mine").unwrap();
    assert_eq!(store.get(&r).unwrap().unwrap().path, m.path);
    assert_eq!(store.list().unwrap().len(), 1);
    // Adding again under another name shares the blob; removing one keeps it.
    store
        .add(&src, &added("again"), AddMode::Copy, &mut |_| {})
        .await
        .unwrap();
    store.remove(&r).unwrap();
    assert!(store.get(&r).unwrap().is_none());
    let again = store
        .get(&ModelRef::parse("local/again").unwrap())
        .unwrap()
        .unwrap();
    assert!(again.path.exists());
    // The original is untouched by removal.
    assert!(src.exists());
}

#[tokio::test]
async fn copies_when_asked_and_keeps_split_names() {
    let d = dir("split");
    let first = d.0.join("big-00001-of-00002.gguf");
    gguf(&first, Some((2, 0)), "a");
    gguf(&d.0.join("big-00002-of-00002.gguf"), Some((2, 1)), "b");
    let store = Store::open(d.0.join("store")).unwrap();
    let m = store
        .add(&first, &added("big"), AddMode::Copy, &mut |_| {})
        .await
        .unwrap();
    let names: Vec<&str> = m.manifest.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        names,
        ["big-00001-of-00002.gguf", "big-00002-of-00002.gguf"]
    );
    // Opening the store's copy finds both parts by name.
    let shards = aie_gguf::open_shards(&m.path, true).unwrap();
    assert_eq!(shards.len(), 2);
    use std::os::unix::fs::MetadataExt;
    assert_ne!(
        std::fs::metadata(store.blob_path(&m.manifest.files[0].sha256))
            .unwrap()
            .ino(),
        std::fs::metadata(&first).unwrap().ino()
    );
}

#[tokio::test]
async fn names_a_blob_without_an_extension_as_gguf() {
    // Another engine's blob store names files by digest, without .gguf.
    let d = dir("blob");
    let src = d.0.join("sha256-0123abcd");
    gguf(&src, None, "a");
    let store = Store::open(d.0.join("store")).unwrap();
    let m = store
        .add(&src, &added("other"), AddMode::LinkOrCopy, &mut |_| {})
        .await
        .unwrap();
    assert!(m.path.to_string_lossy().ends_with("sha256-0123abcd.gguf"));
}

#[tokio::test]
async fn refuses_what_isnt_a_whole_gguf() {
    let d = dir("bad");
    let store = Store::open(d.0.join("store")).unwrap();
    let txt = d.0.join("notes.txt");
    std::fs::write(&txt, "hello").unwrap();
    let e = store
        .add(&txt, &added("x"), AddMode::LinkOrCopy, &mut |_| {})
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("not a usable GGUF"), "{e}");
    // A split model with a part missing.
    let first = d.0.join("m-00001-of-00002.gguf");
    gguf(&first, Some((2, 0)), "a");
    let e = store
        .add(&first, &added("x"), AddMode::LinkOrCopy, &mut |_| {})
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("part 2 of 2"), "{e}");
    let missing = store
        .add(
            &d.0.join("nope.gguf"),
            &added("x"),
            AddMode::LinkOrCopy,
            &mut |_| {},
        )
        .await
        .unwrap_err()
        .to_string();
    assert!(missing.contains("nope.gguf"), "{missing}");
    assert!(store.list().unwrap().is_empty());
}
