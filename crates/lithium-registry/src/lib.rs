//! Finds, downloads, verifies and stores models.
//!
//! A download goes to a `.part` file that can be resumed, is hashed, compared with the checksum
//! published by the registry, and only then renamed. A model file that exists is therefore
//! complete and verified.

mod remote;

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use lithium_storage::{Gguf, GgufError};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const HUB: &str = "https://huggingface.co";

#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    #[error("storage error: {0}")]
    Io(#[from] io::Error),
    #[error("network error: {0}")]
    Network(String),
    #[error("model `{0}` was not found")]
    NotFound(String),
    #[error("access to `{0}` is restricted; accept its licence on Hugging Face and set HF_TOKEN")]
    Restricted(String),
    #[error("checksum mismatch: expected {expected}, got {actual}. The download was removed.")]
    Checksum { expected: String, actual: String },
    #[error("invalid model reference `{0}`; use an alias, a path, or org/repo[:file or quant]")]
    BadReference(String),
    #[error("cancelled; run the download again to resume")]
    Cancelled,
    #[error(transparent)]
    Gguf(#[from] GgufError),
    #[error("corrupt registry data: {0}")]
    Json(#[from] serde_json::Error),
}

type Result<T> = std::result::Result<T, RegistryError>;

/// A file in a registry, pinned to a revision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteModel {
    #[serde(default)]
    pub alias: Option<String>,
    pub repo: String,
    pub revision: String,
    pub file: String,
    /// None if the registry publishes no checksum; the file is then recorded but not verified.
    pub sha256: Option<String>,
    pub size: u64,
    pub license: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
}

impl RemoteModel {
    /// Name of the model in the local store.
    pub fn id(&self) -> String {
        self.alias.clone().unwrap_or_else(|| {
            let stem = self.file.rsplit('/').next().unwrap_or(&self.file);
            stem.strip_suffix(".gguf").unwrap_or(stem).to_lowercase()
        })
    }
}

/// A model in the local store.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledModel {
    pub id: String,
    pub path: PathBuf,
    pub sha256: String,
    /// True if `sha256` was checked against a published value.
    pub verified: bool,
    pub size: u64,
    pub license: Option<String>,
    /// Where it came from; None for imported files.
    pub source: Option<RemoteModel>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchHit {
    pub repo: String,
    pub downloads: u64,
    pub likes: u64,
    pub license: Option<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
}

pub struct Registry {
    root: PathBuf,
    hub: String,
    agent: ureq::Agent,
}

impl Registry {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self::with_hub(root, HUB)
    }

    /// Use another server that speaks the Hugging Face API, for example a mirror.
    pub fn with_hub(root: impl Into<PathBuf>, hub: &str) -> Self {
        Self {
            root: root.into(),
            hub: hub.trim_end_matches('/').to_owned(),
            agent: ureq::AgentBuilder::new()
                .timeout_connect(Duration::from_secs(15))
                .timeout_read(Duration::from_secs(60))
                .user_agent("lithium")
                .build(),
        }
    }

    /// Built-in models with pinned revisions and checksums.
    pub fn catalog() -> Vec<RemoteModel> {
        serde_json::from_str(include_str!("catalog.json")).expect("built-in catalog is valid")
    }

    fn get(&self, url: &str) -> ureq::Request {
        let r = self.agent.get(url);
        // ureq drops the header when a redirect leaves the host, so the token stays with the hub.
        match std::env::var("HF_TOKEN") {
            Ok(t) if !t.is_empty() && self.hub == HUB => {
                r.set("Authorization", &format!("Bearer {t}"))
            }
            _ => r,
        }
    }

    fn call(&self, what: &str, req: ureq::Request) -> Result<ureq::Response> {
        req.call().map_err(|e| match e {
            // The hub answers 401 for repositories that do not exist, too.
            ureq::Error::Status(404, _) => RegistryError::NotFound(what.into()),
            ureq::Error::Status(401 | 403, _) => RegistryError::Restricted(what.into()),
            ureq::Error::Status(code, _) => {
                RegistryError::Network(format!("{what}: HTTP status {code}"))
            }
            ureq::Error::Transport(t) => RegistryError::Network(t.to_string()),
        })
    }

    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchHit>> {
        let req = self
            .get(&format!("{}/api/models", self.hub))
            .query("search", query)
            .query("filter", "gguf")
            .query("sort", "downloads")
            .query("direction", "-1")
            .query("limit", &limit.to_string());
        let v: serde_json::Value = self.call(query, req)?.into_json()?;
        Ok(v.as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| {
                Some(SearchHit {
                    repo: m["id"].as_str()?.to_owned(),
                    downloads: m["downloads"].as_u64().unwrap_or(0),
                    likes: m["likes"].as_u64().unwrap_or(0),
                    license: m["tags"]
                        .as_array()?
                        .iter()
                        .filter_map(|t| t.as_str()?.strip_prefix("license:"))
                        .next()
                        .map(str::to_owned),
                })
            })
            .collect())
    }

    /// Turn an alias or `org/repo[:selector]` into a pinned file. The selector is a file name or a
    /// quantization such as `Q4_K_M`, which is also the default.
    pub fn resolve(&self, reference: &str) -> Result<RemoteModel> {
        if let Some(m) = Self::catalog()
            .into_iter()
            .find(|m| m.alias.as_deref() == Some(reference))
        {
            return Ok(m);
        }
        let bad = || RegistryError::BadReference(reference.to_owned());
        let (repo, selector) = match reference.split_once(':') {
            Some((r, s)) => (r, s),
            None => (reference, "Q4_K_M"),
        };
        let ok = |s: &str| {
            !s.is_empty()
                && s != "."
                && s != ".."
                && s.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
        };
        match repo.split('/').collect::<Vec<_>>()[..] {
            [org, name] if ok(org) && ok(name) => {}
            _ => return Err(bad()),
        }
        let req = self
            .get(&format!("{}/api/models/{repo}", self.hub))
            .query("blobs", "true");
        let v: serde_json::Value = self.call(repo, req)?.into_json()?;
        let revision = v["sha"].as_str().ok_or_else(bad)?.to_owned();
        let files: Vec<&serde_json::Value> = v["siblings"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|f| {
                f["rfilename"]
                    .as_str()
                    .is_some_and(|n| n.ends_with(".gguf") && !n.contains("mmproj"))
            })
            .collect();
        let wanted = selector.to_lowercase();
        let hit = files
            .iter()
            .find(|f| f["rfilename"] == selector)
            .or_else(|| {
                files.iter().find(|f| {
                    let n = f["rfilename"].as_str().unwrap_or("").to_lowercase();
                    n.ends_with(&format!("{wanted}.gguf"))
                })
            })
            .or_else(|| (files.len() == 1).then(|| &files[0]))
            .ok_or_else(|| RegistryError::NotFound(format!("{repo}:{selector}")))?;
        Ok(RemoteModel {
            alias: None,
            repo: repo.to_owned(),
            revision,
            file: hit["rfilename"].as_str().unwrap_or_default().to_owned(),
            sha256: hit["lfs"]["sha256"].as_str().map(str::to_owned),
            size: hit["size"].as_u64().unwrap_or(0),
            license: v["cardData"]["license"].as_str().map(str::to_owned),
            description: None,
        })
    }

    fn url(&self, m: &RemoteModel) -> String {
        format!("{}/{}/resolve/{}/{}", self.hub, m.repo, m.revision, m.file)
    }

    /// Read a model's GGUF header over HTTP, without downloading the weights.
    pub fn inspect_remote(&self, m: &RemoteModel) -> Result<Gguf> {
        let r = remote::RangeReader::new(self, self.url(m), m.size);
        Ok(Gguf::parse(io::BufReader::new(r), m.size)?)
    }

    fn dir(&self, id: &str) -> PathBuf {
        self.root.join("models").join(id)
    }

    fn check_id(id: &str) -> Result<()> {
        let ok = !id.is_empty()
            && !id.starts_with('.')
            && id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
        ok.then_some(())
            .ok_or_else(|| RegistryError::BadReference(id.to_owned()))
    }

    /// Download and verify a model. `progress` can return false to stop; a later call resumes.
    pub fn download(
        &self,
        m: &RemoteModel,
        progress: &mut dyn FnMut(Progress) -> bool,
    ) -> Result<InstalledModel> {
        let id = m.id();
        Self::check_id(&id)?;
        if let Ok(done) = self.installed(&id)
            && done.path.exists()
            && m.sha256.as_ref().is_none_or(|s| *s == done.sha256)
        {
            return Ok(done);
        }
        let dir = self.dir(&id);
        fs::create_dir_all(&dir)?;
        let name = m.file.rsplit('/').next().unwrap_or(&m.file);
        // The revision is part of the name, so a resumed file never mixes two versions.
        let part = dir.join(format!(
            "{name}.{}.part",
            &m.revision[..m.revision.len().min(12)]
        ));
        let mut have = fs::metadata(&part).map_or(0, |x| x.len());
        if m.size > 0 && have > m.size {
            fs::remove_file(&part)?;
            have = 0;
        }
        if m.size == 0 || have < m.size {
            self.fetch(m, &part, have, progress)?;
        }
        let (actual, size) = sha256_file(&part)?;
        if let Some(expected) = &m.sha256
            && *expected != actual
        {
            fs::remove_file(&part)?;
            return Err(RegistryError::Checksum {
                expected: expected.clone(),
                actual,
            });
        }
        let path = dir.join(name);
        fs::rename(&part, &path)?;
        let installed = InstalledModel {
            id,
            path,
            sha256: actual,
            verified: m.sha256.is_some(),
            size,
            license: m.license.clone(),
            source: Some(m.clone()),
        };
        self.write_manifest(&installed)?;
        Ok(installed)
    }

    fn fetch(
        &self,
        m: &RemoteModel,
        part: &Path,
        have: u64,
        progress: &mut dyn FnMut(Progress) -> bool,
    ) -> Result<()> {
        let mut req = self.get(&self.url(m));
        if have > 0 {
            req = req.set("Range", &format!("bytes={have}-"));
        }
        let resp = self.call(&m.file, req)?;
        let resumed = resp.status() == 206;
        let mut out = OpenOptions::new()
            .create(true)
            .write(true)
            .append(resumed)
            .truncate(!resumed)
            .open(part)?;
        let mut done = if resumed { have } else { 0 };
        let mut body = resp.into_reader();
        let mut buf = vec![0; 1 << 18];
        loop {
            let n = body
                .read(&mut buf)
                .map_err(|e| RegistryError::Network(format!("{e}; run again to resume")))?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
            done += n as u64;
            if m.size > 0 && done > m.size {
                return Err(RegistryError::Network("server sent too much data".into()));
            }
            if !progress(Progress {
                done,
                total: m.size,
            }) {
                out.sync_all()?;
                return Err(RegistryError::Cancelled);
            }
        }
        out.sync_all()?;
        if m.size > 0 && done < m.size {
            return Err(RegistryError::Network(
                "connection closed early; run again to resume".into(),
            ));
        }
        Ok(())
    }

    fn write_manifest(&self, m: &InstalledModel) -> Result<()> {
        let dir = self.dir(&m.id);
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(m)?)?;
        Ok(())
    }

    /// Register a local GGUF file without copying it.
    pub fn import(&self, path: &Path, id: Option<&str>) -> Result<InstalledModel> {
        let path = std::path::absolute(path)?;
        let license = Gguf::open(&path)?.summary().license;
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let id = id.map_or(stem, str::to_owned);
        Self::check_id(&id)?;
        let (sha256, size) = sha256_file(&path)?;
        let m = InstalledModel {
            id,
            path,
            sha256,
            verified: false,
            size,
            license,
            source: None,
        };
        self.write_manifest(&m)?;
        Ok(m)
    }

    pub fn installed(&self, id: &str) -> Result<InstalledModel> {
        Self::check_id(id)?;
        match fs::read(self.dir(id).join("manifest.json")) {
            Ok(b) => Ok(serde_json::from_slice(&b)?),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                Err(RegistryError::NotFound(id.into()))
            }
            Err(e) => Err(e.into()),
        }
    }

    pub fn list(&self) -> Result<Vec<InstalledModel>> {
        let mut out = Vec::new();
        let entries = match fs::read_dir(self.root.join("models")) {
            Ok(e) => e,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(out),
            Err(e) => return Err(e.into()),
        };
        for e in entries {
            if let Some(id) = e?.file_name().to_str()
                && let Ok(m) = self.installed(id)
            {
                out.push(m);
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(out)
    }

    /// Remove a model from the store. Imported files are only forgotten, not deleted.
    pub fn remove(&self, id: &str) -> Result<()> {
        self.installed(id)?;
        // Imported files live elsewhere, so only downloaded data is inside this directory.
        fs::remove_dir_all(self.dir(id))?;
        Ok(())
    }

    /// Hash the file again and compare it with the manifest.
    pub fn verify(&self, id: &str) -> Result<()> {
        let m = self.installed(id)?;
        let (actual, _) = sha256_file(&m.path)?;
        if actual == m.sha256 {
            return Ok(());
        }
        Err(RegistryError::Checksum {
            expected: m.sha256,
            actual,
        })
    }

    /// Path of a model given as a file path or an installed id.
    pub fn locate(&self, reference: &str) -> Result<PathBuf> {
        let p = Path::new(reference);
        if p.extension().is_some_and(|e| e == "gguf") && p.is_file() {
            return Ok(p.to_owned());
        }
        Ok(self.installed(reference)?.path)
    }
}

fn sha256_file(path: &Path) -> io::Result<(String, u64)> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let size = io::copy(&mut f, &mut h)?;
    Ok((format!("{:x}", h.finalize()), size))
}

#[cfg(test)]
mod tests;
