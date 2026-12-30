//! Text of a file. The files are untrusted: sizes are limited, and a parser that panics is an error.

use std::io::{Cursor, Read};

use crate::{Error, Result};

/// Most text that is taken from one file. A thousand full pages are about 3 MB.
const MAX_TEXT: u64 = 32 << 20;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Page {
    /// Counted from 1. Formats without fixed pages have none.
    pub number: Option<u32>,
    /// Paragraphs are separated by empty lines.
    pub text: String,
}

/// Read a file; its type follows from the end of its name.
pub fn read(name: &str, data: &[u8]) -> Result<Vec<Page>> {
    let kind = name.rsplit('.').next().unwrap_or("").to_lowercase();
    let pages = match kind.as_str() {
        "pdf" => pdf(data)?,
        "docx" => single(docx(data)?),
        "txt" | "md" => single(plain(data)?),
        _ => return Err(Error::UnknownType),
    };
    if pages.iter().map(|p| p.text.len() as u64).sum::<u64>() > MAX_TEXT {
        return Err(Error::Unreadable("it contains too much text".into()));
    }
    if pages.iter().all(|p| p.text.trim().is_empty()) {
        return Err(Error::NoText);
    }
    Ok(pages)
}

fn single(text: String) -> Vec<Page> {
    vec![Page { number: None, text }]
}

fn plain(data: &[u8]) -> Result<String> {
    let data = data.strip_prefix(b"\xef\xbb\xbf").unwrap_or(data);
    std::str::from_utf8(data)
        .map(|s| s.replace("\r\n", "\n"))
        .map_err(|_| Error::Unreadable("the text is not UTF-8".into()))
}

fn pdf(data: &[u8]) -> Result<Vec<Page>> {
    let data = data.to_vec();
    // The parser panics on some damaged files. A thread of its own also gives it a deeper stack.
    let result = std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || pdf_extract::extract_text_from_mem_by_pages(&data))?
        .join();
    match result {
        Ok(Ok(pages)) => Ok(pages
            .into_iter()
            .zip(1..)
            .map(|(text, n)| Page {
                number: Some(n),
                text,
            })
            .collect()),
        Ok(Err(e)) => Err(Error::Unreadable(e.to_string())),
        Err(_) => Err(Error::Unreadable("the PDF is damaged".into())),
    }
}

fn docx(data: &[u8]) -> Result<String> {
    let bad = |e: &dyn std::fmt::Display| Error::Unreadable(e.to_string());
    let mut archive = zip::ZipArchive::new(Cursor::new(data)).map_err(|e| bad(&e))?;
    let file = archive
        .by_name("word/document.xml")
        .map_err(|_| Error::Unreadable("it is not a Word document".into()))?;
    let mut xml = String::new();
    // The limit holds for what comes out, so a small file cannot fill the memory.
    let n = file
        .take(4 * MAX_TEXT + 1)
        .read_to_string(&mut xml)
        .map_err(|e| bad(&e))?;
    if n as u64 > 4 * MAX_TEXT {
        return Err(Error::Unreadable("it contains too much text".into()));
    }
    Ok(word_text(&xml))
}

/// The text of WordprocessingML: runs of text, tabs, line breaks, and one paragraph per `w:p`. Cells of
/// a table row stay on one line. Deleted text (`w:delText`) and field codes are left out.
fn word_text(xml: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    let mut cells = 0u32;
    for part in xml.split('<').skip(1) {
        let Some((tag, text)) = part.split_once('>') else {
            continue;
        };
        let name = tag
            .split([' ', '/', '\n', '\r', '\t'])
            .find(|s| !s.is_empty());
        let (closing, empty) = (tag.starts_with('/'), tag.ends_with('/'));
        match (name.unwrap_or(""), closing) {
            ("w:t", false) if !empty => inside = true,
            ("w:t", true) => inside = false,
            ("w:tab", false) => out.push('\t'),
            ("w:br" | "w:cr", false) => out.push('\n'),
            ("w:tr", false) if !empty => cells += 1,
            ("w:tr", true) => {
                cells = cells.saturating_sub(1);
                out.push('\n');
            }
            ("w:tc", true) => out.push_str(" | "),
            ("w:tbl", true) => out.push('\n'),
            ("w:p", true) => out.push_str(if cells > 0 { " " } else { "\n\n" }),
            _ => {}
        }
        if inside {
            unescape(text, &mut out);
        }
    }
    out
}

fn unescape(mut s: &str, out: &mut String) {
    while let Some(i) = s.find('&') {
        out.push_str(&s[..i]);
        s = &s[i..];
        let end = s.find(';').filter(|&e| e < 12);
        let c = end.and_then(|e| match &s[1..e] {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            n => n
                .strip_prefix("#x")
                .map(|h| u32::from_str_radix(h, 16).ok())
                .or_else(|| n.strip_prefix('#').map(|d| d.parse().ok()))
                .flatten()
                .and_then(char::from_u32),
        });
        if let (Some(c), Some(e)) = (c, end) {
            out.push(c);
            s = &s[e + 1..];
        } else {
            out.push('&');
            s = &s[1..];
        }
    }
    out.push_str(s);
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    fn word(xml: &str) -> Vec<u8> {
        let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
        z.start_file(
            "word/document.xml",
            zip::write::SimpleFileOptions::default(),
        )
        .unwrap();
        z.write_all(xml.as_bytes()).unwrap();
        z.finish().unwrap().into_inner()
    }

    #[test]
    fn word_documents() {
        let xml = r#"<?xml version="1.0"?><w:document><w:body><w:p w:id="1"><w:pPr><w:pStyle w:val="a"/></w:pPr><w:r><w:t>Kira </w:t></w:r><w:r><w:t xml:space="preserve">bedeli &lt;12&#x20BA; &amp; KDV</w:t></w:r></w:p><w:p/><w:p><w:del><w:r><w:delText>old</w:delText></w:r></w:del><w:r><w:t/><w:t>new</w:t><w:tab/><w:t>x</w:t></w:r></w:p><w:tbl><w:tr><w:tc><w:p><w:r><w:t>a</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>b</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>"#;
        let p = read("Sözleşme.DOCX", &word(xml)).unwrap();
        assert_eq!(p[0].number, None);
        assert_eq!(
            p[0].text,
            "Kira bedeli <12₺ & KDV\n\nnew\tx\n\na  | b  | \n\n"
        );
    }

    #[test]
    fn a_page_of_a_pdf() {
        let stream = "BT /F1 12 Tf 72 700 Td (The deposit is 4200 euros.) Tj ET";
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_owned(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_owned(),
            format!("<< /Length {} >>\nstream\n{stream}\nendstream", stream.len()),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_owned(),
        ];
        let mut pdf = "%PDF-1.4\n".to_owned();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf += &format!("{} 0 obj\n{o}\nendobj\n", i + 1);
        }
        let xref = pdf.len();
        pdf += "xref\n0 6\n0000000000 65535 f \n";
        for o in offsets {
            pdf += &format!("{o:010} 00000 n \n");
        }
        pdf += &format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n");
        let p = read("lease.pdf", pdf.as_bytes()).unwrap();
        assert_eq!((p.len(), p[0].number), (1, Some(1)));
        assert!(p[0].text.contains("The deposit is 4200 euros."), "{p:?}");
        // Every shortened file is an error or text, never a crash.
        for n in (0..pdf.len()).step_by(37) {
            let _ = read("lease.pdf", &pdf.as_bytes()[..n]);
        }
    }

    #[test]
    fn unusable_files() {
        assert!(matches!(read("a.xls", b"x"), Err(Error::UnknownType)));
        assert!(matches!(read("a.txt", b" \n"), Err(Error::NoText)));
        assert!(matches!(
            read("a.txt", b"\xff\xfe"),
            Err(Error::Unreadable(_))
        ));
        assert!(matches!(read("a.docx", b"PK"), Err(Error::Unreadable(_))));
        assert_eq!(read("a.md", b"\xef\xbb\xbfa\r\nb").unwrap()[0].text, "a\nb");
    }
}
