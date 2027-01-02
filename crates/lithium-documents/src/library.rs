//! Documents on disk: one directory for each, with the text and whatever a model has prepared for it.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Error, Index, Result, Section};

const TEXT: &str = "document.json";
const STATE: &str = "state";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub name: String,
    pub sections: Vec<Section>,
}

pub struct Library {
    dir: PathBuf,
    documents: Vec<Document>,
    index: Index,
    /// Document and section of each entry of the index.
    entries: Vec<(usize, usize)>,
}

impl Library {
    pub fn open(dir: &Path) -> Result<Self> {
        private_dir(dir)?;
        let mut documents: Vec<Document> = Vec::new();
        for e in fs::read_dir(dir)? {
            let e = e?;
            let Ok(text) = fs::read(e.path().join(TEXT)) else {
                continue;
            };
            // The name of the directory is the id, so a changed file cannot point elsewhere.
            if let Ok(d) = serde_json::from_slice::<Document>(&text)
                && e.file_name().to_str() == Some(&d.id)
            {
                documents.push(d);
            }
        }
        documents.sort_by(|a, b| (&a.name, &a.id).cmp(&(&b.name, &b.id)));
        let mut s = Self {
            dir: dir.to_owned(),
            documents,
            index: Index::default(),
            entries: Vec::new(),
        };
        s.reindex();
        Ok(s)
    }

    fn reindex(&mut self) {
        self.entries = (0..self.documents.len())
            .flat_map(|d| (0..self.documents[d].sections.len()).map(move |s| (d, s)))
            .collect();
        self.index = Index::new(
            self.entries
                .iter()
                .map(|&(d, s)| self.documents[d].sections[s].text.as_str()),
        );
    }

    pub fn documents(&self) -> &[Document] {
        &self.documents
    }

    /// Store a document. The same name with the same text is the same document.
    pub fn add(&mut self, name: &str, sections: Vec<Section>) -> Result<&Document> {
        let mut hash = Sha256::new();
        hash.update(name.as_bytes());
        for s in &sections {
            hash.update([0]);
            hash.update(s.text.as_bytes());
        }
        let id: String = format!("{:x}", hash.finalize())[..16].into();
        if let Some(i) = self.documents.iter().position(|d| d.id == id) {
            return Ok(&self.documents[i]);
        }
        let d = Document {
            id,
            name: name.into(),
            sections,
        };
        let dir = self.dir.join(&d.id);
        private_dir(&dir)?;
        let part = dir.join("document.part");
        fs::write(&part, serde_json::to_vec(&d).map_err(std::io::Error::from)?)?;
        fs::rename(&part, dir.join(TEXT))?;
        self.documents.push(d);
        self.reindex();
        Ok(&self.documents[self.documents.len() - 1])
    }

    /// Delete a document with everything that was derived from it.
    pub fn remove(&mut self, id: &str) -> Result<()> {
        let i = self
            .documents
            .iter()
            .position(|d| d.id == id)
            .ok_or(Error::NotFound)?;
        fs::remove_dir_all(self.dir.join(&self.documents[i].id))?;
        self.documents.remove(i);
        self.reindex();
        Ok(())
    }

    /// Sections that fit the question, best first, as positions of document and section. An empty list
    /// of ids means all documents.
    pub fn search(&self, question: &str, ids: &[String]) -> Vec<(usize, usize)> {
        self.index
            .search(question)
            .into_iter()
            .map(|(i, _)| self.entries[i])
            .filter(|&(d, _)| ids.is_empty() || ids.contains(&self.documents[d].id))
            .collect()
    }

    /// Where the prepared state `key` of a document belongs. `id` must come from this library.
    pub fn state(&self, id: &str, key: &str) -> PathBuf {
        self.dir.join(id).join(key).with_extension(STATE)
    }

    fn states(&self) -> Vec<(SystemTime, u64, PathBuf)> {
        let files = self.documents.iter().flat_map(|d| {
            fs::read_dir(self.dir.join(&d.id))
                .into_iter()
                .flatten()
                .flatten()
        });
        files
            .filter(|e| e.path().extension().is_some_and(|x| x == STATE))
            .filter_map(|e| {
                let m = e.metadata().ok()?;
                Some((m.modified().ok()?, m.len(), e.path()))
            })
            .collect()
    }

    /// Bytes of all prepared states.
    pub fn state_bytes(&self) -> u64 {
        self.states().iter().map(|s| s.1).sum()
    }

    /// Delete the states for which `keep` is false. It gets the path without its extension.
    pub fn retain_states(&self, keep: &dyn Fn(&Path) -> bool) -> Result<()> {
        for (_, _, path) in self.states() {
            if !keep(&path.with_extension("")) {
                fs::remove_file(path)?;
            }
        }
        Ok(())
    }

    /// Delete the oldest states until the rest fits.
    pub fn shrink_states(&self, limit: u64) -> Result<()> {
        let mut states = self.states();
        states.sort();
        let mut used: u64 = states.iter().map(|s| s.1).sum();
        for (_, len, path) in states {
            if used <= limit {
                break;
            }
            fs::remove_file(path)?;
            used -= len;
        }
        Ok(())
    }
}

/// Create a directory that other users of the computer cannot read. On Windows, a directory below the
/// user's own already is.
pub fn private_dir(dir: &Path) -> std::io::Result<()> {
    let mut b = fs::DirBuilder::new();
    b.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
    b.create(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sections(t: &[&str]) -> Vec<Section> {
        t.iter()
            .map(|t| Section {
                pages: None,
                text: (*t).into(),
            })
            .collect()
    }

    #[test]
    fn documents_survive_and_disappear() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path().join("documents");
        let mut l = Library::open(&dir).unwrap();
        let a = l
            .add(
                "lease.txt",
                sections(&["The deposit is 900.", "Pets are allowed."]),
            )
            .unwrap()
            .id
            .clone();
        let b = l
            .add("rules.txt", sections(&["Pets need a chip."]))
            .unwrap()
            .id
            .clone();
        assert_eq!(
            l.add("rules.txt", sections(&["Pets need a chip."]))
                .unwrap()
                .id,
            b
        );
        assert_eq!(l.documents().len(), 2);
        assert_eq!(l.search("deposit", &[]), [(0, 0)]);
        assert_eq!(l.search("pets", std::slice::from_ref(&b)), [(1, 0)]);

        for (k, n) in [("x", 10), ("y", 20)] {
            fs::write(l.state(&a, k), vec![0; n]).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(30));
        }
        assert_eq!(l.state_bytes(), 30);
        l.shrink_states(25).unwrap();
        assert!(!l.state(&a, "x").exists() && l.state(&a, "y").exists());

        l.retain_states(&|p| p.ends_with("y")).unwrap();
        assert_eq!(l.state_bytes(), 20);
        l.retain_states(&|p| p.ends_with("z")).unwrap();
        assert_eq!(l.state_bytes(), 0);

        let mut l = Library::open(&dir).unwrap();
        assert_eq!(l.documents().len(), 2);
        l.remove(&a).unwrap();
        assert!(!dir.join(&a).exists() && dir.join(&b).exists());
        assert!(matches!(l.remove("../documents"), Err(Error::NotFound)));
        assert_eq!(l.search("pets", &[]), [(0, 0)]);
    }
}
