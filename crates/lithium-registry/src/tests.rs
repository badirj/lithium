use super::*;
use std::sync::Arc;

/// A tiny hub that serves one repository and honours range requests.
struct Hub {
    url: String,
    server: Arc<tiny_http::Server>,
}

fn body() -> Vec<u8> {
    (0..700_000u32).map(|i| (i % 251) as u8).collect()
}

fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}

impl Hub {
    fn start() -> Self {
        let server = Arc::new(tiny_http::Server::http("127.0.0.1:0").unwrap());
        let url = format!("http://{}", server.server_addr());
        let s = server.clone();
        std::thread::spawn(move || {
            for req in s.incoming_requests() {
                let data = body();
                if req.url().starts_with("/api/models/org/repo") {
                    let json = serde_json::json!({
                        "sha": "0123456789abcdef",
                        "cardData": {"license": "mit"},
                        "siblings": [
                            {"rfilename": "m-Q8_0.gguf", "size": 1},
                            {"rfilename": "m-Q4_K_M.gguf", "size": data.len(), "lfs": {"sha256": hash(&data)}},
                        ],
                    });
                    let _ = req.respond(tiny_http::Response::from_string(json.to_string()));
                } else if req.url() == "/org/repo/resolve/0123456789abcdef/m-Q4_K_M.gguf" {
                    let from = req
                        .headers()
                        .iter()
                        .find(|h| h.field.equiv("Range"))
                        .and_then(|h| {
                            h.value
                                .as_str()
                                .strip_prefix("bytes=")?
                                .split('-')
                                .next()?
                                .parse::<usize>()
                                .ok()
                        });
                    let code = if from.is_some() { 206 } else { 200 };
                    let _ = req.respond(
                        tiny_http::Response::from_data(&data[from.unwrap_or(0)..])
                            .with_status_code(code),
                    );
                } else {
                    let _ = req.respond(tiny_http::Response::empty(404));
                }
            }
        });
        Self { url, server }
    }
}

impl Drop for Hub {
    fn drop(&mut self) {
        self.server.unblock();
    }
}

#[test]
fn resolves_downloads_resumes_and_removes() {
    let hub = Hub::start();
    let dir = tempfile::tempdir().unwrap();
    let r = Registry::with_hub(dir.path(), &hub.url);
    let m = r.resolve("org/repo").unwrap();
    assert_eq!(
        (m.file.as_str(), m.license.as_deref()),
        ("m-Q4_K_M.gguf", Some("mit"))
    );

    let mut first = 0;
    let stopped = r.download(&m, &mut |p| {
        first = p.done;
        false
    });
    assert!(matches!(stopped, Err(RegistryError::Cancelled)));
    assert!(first > 0 && first < m.size);

    let mut resumed_at = None;
    let i = r
        .download(&m, &mut |p| {
            resumed_at.get_or_insert(p.done);
            true
        })
        .unwrap();
    assert!(resumed_at.unwrap() > first, "download did not resume");
    assert_eq!(fs::read(&i.path).unwrap(), body());
    assert!(i.verified);
    r.verify(&i.id).unwrap();
    assert_eq!(r.list().unwrap(), vec![i.clone()]);
    assert_eq!(r.locate(&i.id).unwrap(), i.path);
    r.remove(&i.id).unwrap();
    assert!(!i.path.exists());
    assert!(matches!(
        r.installed(&i.id),
        Err(RegistryError::NotFound(_))
    ));
}

#[test]
fn a_wrong_checksum_is_rejected_and_cleaned_up() {
    let hub = Hub::start();
    let dir = tempfile::tempdir().unwrap();
    let r = Registry::with_hub(dir.path(), &hub.url);
    let mut m = r.resolve("org/repo:Q4_K_M").unwrap();
    m.sha256 = Some("00".into());
    assert!(matches!(
        r.download(&m, &mut |_| true),
        Err(RegistryError::Checksum { .. })
    ));
    assert_eq!(fs::read_dir(r.dir(&m.id())).unwrap().count(), 0);
}

#[test]
fn hostile_names_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let r = Registry::with_hub(dir.path(), "http://127.0.0.1:9");
    for bad in ["", "a", "../x/y", "a/..", "a/b/c", "a/b?x=1", "a b/c"] {
        assert!(
            matches!(r.resolve(bad), Err(RegistryError::BadReference(_))),
            "{bad}"
        );
    }
    for bad in ["..", ".", "a/b", "a\\b", ""] {
        assert!(r.remove(bad).is_err(), "{bad}");
    }
}

#[test]
fn catalog_entries_are_pinned() {
    for m in Registry::catalog() {
        assert_eq!(m.revision.len(), 40);
        assert_eq!(m.sha256.as_ref().map(String::len), Some(64));
        assert!(m.license.is_some() && m.size > 0);
    }
}
