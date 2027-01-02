//! States of chats on disk. The server has one KV cache, so a chat would otherwise have to be read again
//! whenever another one was answered in between.
//!
//! A state goes to the disk when a request is about to replace it, and comes back when a prompt begins
//! with the same tokens. The states are a cache: whatever is missing or damaged is read again.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use lithium_core::{Session, backend::Token};
use sha2::{Digest, Sha256};

/// Fewer tokens are read faster than a file is written.
const WORTH: usize = 64;
const STATE: &str = "state";
/// The tokens of a state, in a file of their own, so that a start need not read all states.
const TOKENS: &str = "tokens";

#[derive(Clone, Debug)]
pub struct ChatsConfig {
    pub dir: PathBuf,
    /// Most disk space for all states. The chats used longest ago are deleted first.
    pub bytes: u64,
}

struct Chat {
    /// Path of both files, without the extension.
    path: PathBuf,
    tokens: Vec<Token>,
    bytes: u64,
    used: SystemTime,
}

pub(crate) struct Chats {
    dir: PathBuf,
    limit: u64,
    key: String,
    chats: Vec<Chat>,
}

fn common(a: &[Token], b: &[Token]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// How many tokens of `prompt` need not be read if `state` is in the KV cache. Some models cannot take
/// tokens back, so their state is useless if it holds others, too.
fn usable(state: &[Token], prompt: &[Token], can_rewind: bool) -> usize {
    match common(state, prompt) {
        n if n < state.len() && !can_rewind => 0,
        n => n,
    }
}

/// Whether `new` makes `old` superfluous: an earlier state of the same chat. The end of an answer is often
/// split into other tokens when it comes back in the next prompt, so the beginnings need not be equal.
fn outdated(old: &[Token], new: &[Token], can_rewind: bool) -> bool {
    let n = common(old, new);
    n == old.len() || can_rewind && old.len() - n < WORTH && n >= WORTH
}

fn delete(path: &Path) {
    for x in [TOKENS, STATE] {
        if let Err(e) = fs::remove_file(path.with_extension(x))
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!("cannot delete the state of a chat: {e}");
        }
    }
}

impl Chats {
    /// States of other models, other versions and interrupted writes are deleted.
    pub fn open(c: &ChatsConfig, key: String) -> std::io::Result<Self> {
        lithium_documents::private_dir(&c.dir)?;
        let mut s = Self {
            dir: c.dir.clone(),
            limit: c.bytes,
            key,
            chats: Vec::new(),
        };
        for e in fs::read_dir(&c.dir)? {
            let file = e?.path();
            let ours = [TOKENS, STATE, "part"]
                .iter()
                .any(|x| file.extension().is_some_and(|f| f == *x));
            if !ours || file.extension().is_some_and(|x| x == STATE) && s.complete(&file) {
                continue;
            }
            match s.load(&file) {
                Some(chat) => s.chats.push(chat),
                None => {
                    let _ = fs::remove_file(&file);
                }
            }
        }
        s.shrink();
        Ok(s)
    }

    /// Whether the tokens of a state are there and belong to this model.
    fn complete(&self, state: &Path) -> bool {
        self.load(&state.with_extension(TOKENS)).is_some()
    }

    fn load(&self, file: &Path) -> Option<Chat> {
        if file.extension()? != TOKENS {
            return None;
        }
        let tokens: Vec<Token> = fs::read(file)
            .ok()?
            .chunks(4)
            .map(|b| Some(Token::from_le_bytes(b.try_into().ok()?)))
            .collect::<Option<_>>()?;
        let path = file.with_extension("");
        let m = fs::metadata(path.with_extension(STATE)).ok()?;
        (path == self.path(&tokens)).then_some(Chat {
            path,
            tokens,
            bytes: m.len(),
            used: m.modified().ok()?,
        })
    }

    fn path(&self, tokens: &[Token]) -> PathBuf {
        let mut hash = Sha256::new();
        hash.update(&self.key);
        for t in tokens {
            hash.update(t.to_le_bytes());
        }
        self.dir.join(&format!("{:x}", hash.finalize())[..24])
    }

    /// Before `prompt` is evaluated: keep what it would overwrite, and fetch the best beginning for it.
    pub fn switch(&mut self, s: &mut Session, prompt: &[Token]) {
        let can_rewind = s.model().backend().info().can_rewind;
        let live = usable(s.tokens(), prompt, can_rewind);
        if s.tokens().len() - live >= WORTH {
            self.keep(s);
        }
        let best = |c: &Chat| usable(&c.tokens, prompt, can_rewind);
        let Some(i) = (0..self.chats.len()).max_by_key(|&i| best(&self.chats[i])) else {
            return;
        };
        if best(&self.chats[i]) < live + WORTH {
            return;
        }
        let chat = &mut self.chats[i];
        let state = chat.path.with_extension(STATE);
        match s.restore(&state) {
            Ok(()) if s.tokens() == chat.tokens => {
                chat.used = SystemTime::now();
                // For the order after a restart.
                let _ = fs::File::options()
                    .write(true)
                    .open(&state)
                    .and_then(|f| f.set_modified(chat.used));
                return;
            }
            Ok(()) => {
                tracing::warn!("{} is the state of another chat", state.display());
                s.reset();
            }
            Err(e) => tracing::warn!("{}: {e}", state.display()),
        }
        delete(&self.chats.swap_remove(i).path);
    }

    /// Answers do not depend on the files, so a full disk is no reason to fail.
    fn keep(&mut self, s: &mut Session) {
        let tokens = s.tokens().to_vec();
        let can_rewind = s.model().backend().info().can_rewind;
        let covers = |c: &&mut Chat| usable(&c.tokens, &tokens, can_rewind) == tokens.len();
        if let Some(c) = self.chats.iter_mut().find(covers) {
            c.used = SystemTime::now();
            return;
        }
        let path = self.path(&tokens);
        let state = path.with_extension(STATE);
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let written = s
            .save(&state)
            .map_err(|e| e.to_string())
            .and_then(|()| fs::write(path.with_extension(TOKENS), bytes).map_err(|e| e.to_string()))
            .and_then(|()| fs::metadata(&state).map_err(|e| e.to_string()));
        let bytes = match written {
            Ok(m) => m.len(),
            Err(e) => {
                tracing::warn!("cannot keep the state of a chat: {e}");
                return delete(&path);
            }
        };
        // Earlier states of the same chat.
        self.chats.retain(|c| {
            let old = outdated(&c.tokens, &tokens, can_rewind);
            if old {
                delete(&c.path);
            }
            !old
        });
        self.chats.push(Chat {
            path,
            tokens,
            bytes,
            used: SystemTime::now(),
        });
        self.shrink();
    }

    fn shrink(&mut self) {
        self.chats.sort_by_key(|c| c.used);
        let mut used: u64 = self.chats.iter().map(|c| c.bytes).sum();
        while used > self.limit {
            let c = self.chats.remove(0);
            used -= c.bytes;
            delete(&c.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add(c: &Chats, tokens: &[Token], bytes: usize) -> PathBuf {
        let path = c.path(tokens);
        let t: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        fs::write(path.with_extension(TOKENS), t).unwrap();
        fs::write(path.with_extension(STATE), vec![0; bytes]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        path
    }

    #[test]
    fn what_a_state_is_worth() {
        assert_eq!(usable(&[1, 2, 3], &[1, 2, 3, 4], false), 3);
        assert_eq!(usable(&[1, 2, 9], &[1, 2, 3, 4], true), 2);
        assert_eq!(usable(&[1, 2, 9], &[1, 2, 3, 4], false), 0);
        assert_eq!(usable(&[], &[1], false), 0);
    }

    #[test]
    fn earlier_states_of_a_chat_are_outdated() {
        let old: Vec<Token> = (0..200).collect();
        let mut new = old.clone();
        new.extend(500..550);
        assert!(outdated(&old, &new, false));
        // The last tokens of the answer came back as others.
        new[195] = 999;
        assert!(outdated(&old, &new, true) && !outdated(&old, &new, false));
        // Another chat with the same instructions, and a short one that has only its start in common.
        new[100] = 999;
        assert!(!outdated(&old, &new, true));
        assert!(!outdated(&old[..40], &new[20..], true));
    }

    #[test]
    fn a_start_keeps_only_what_is_usable() {
        let home = tempfile::tempdir().unwrap();
        let config = |bytes| ChatsConfig {
            dir: home.path().join("chats"),
            bytes,
        };
        let open = |key: &str, bytes| Chats::open(&config(bytes), key.into()).unwrap();
        let c = open("model", 100);
        let old = add(&c, &[1, 2], 40);
        let new = add(&c, &[1, 3], 40);
        fs::write(c.dir.join("half.state"), b"x").unwrap();
        fs::write(c.dir.join("half.state.part"), b"x").unwrap();
        fs::write(c.dir.join("lonely.tokens"), [1, 0, 0, 0]).unwrap();
        fs::write(c.dir.join("notes.txt"), b"not ours").unwrap();
        let files = || fs::read_dir(home.path().join("chats")).unwrap().count();

        assert_eq!(open("model", 100).chats.len(), 2);
        assert_eq!(files(), 5);
        // The older one goes first.
        let c = open("model", 50);
        assert_eq!(c.chats.len(), 1);
        assert!(!old.with_extension(STATE).exists() && new.with_extension(STATE).exists());
        assert_eq!(open("another model", 100).chats.len(), 0);
        assert_eq!(files(), 1, "only the file that is not ours");
    }
}
