//! Documents for questions: read the text of a file, split it into sections, find the section that a
//! question is about, and keep all of it in one directory. Knows nothing about models.

mod library;
mod read;
mod search;
mod split;

pub use library::{Document, Library, private_dir};
pub use read::{Page, read};
pub use search::Index;
pub use split::{Section, split};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("cannot read this file: {0}")]
    Unreadable(String),
    #[error("the file contains no text; scanned pages would need text recognition first")]
    NoText,
    #[error("only .pdf, .docx, .txt and .md files are supported")]
    UnknownType,
    #[error("there is no such document")]
    NotFound,
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
