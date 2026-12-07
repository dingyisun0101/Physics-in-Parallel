//! Rectangular literal syntax retains exact mathematical tokens until execution.
use super::Initializer;
use crate::{Error, ErrorKind, Result, domain::DomainKind};
use std::sync::Arc;

impl Initializer {
    /// Macro support for rectangular exact-token arrays; invalid shapes fail at attachment.
    /// This stores text and shape metadata, never a native numerical array.
    #[doc(hidden)]
    pub fn from_array_tokens(text: &'static str, real: bool) -> Self {
        let parsed = parse(text, real);
        Self::composed(move |axes| {
            let (shape, tokens) = parsed.as_ref().map_err(Clone::clone)?;
            let requested: Vec<_> = axes.iter().map(|axis| axis.len()).collect();
            if &requested != shape {
                return Err(Error::new(
                    ErrorKind::Indices,
                    format!(
                        "array literal shape {shape:?} differs from the object's ordered index lengths {requested:?}"
                    ),
                ));
            }
            crate::object::InferredDefinition::primitive(
                axes.to_vec().into(),
                Vec::new(),
                crate::preparation::ArrayLiteral {
                    tokens: Arc::clone(tokens),
                    domain: if real {
                        DomainKind::Real
                    } else {
                        DomainKind::Integer
                    },
                },
            )
        })
    }
}

/// Child kinds distinguish a scalar leaf from another array at the same dimension.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ChildKind {
    Scalar,
    Array,
}
/// Parsing state has one frame per written dimension, without recursive calls or copied child shapes.
#[derive(Default)]
struct Frame {
    entries: usize,
    kind: Option<ChildKind>,
    after_value: bool,
}
impl Frame {
    /// Every sibling at this depth has the same mathematical order.
    fn append(&mut self, kind: ChildKind) -> Result<()> {
        if self.after_value {
            return Err(Error::new(
                ErrorKind::Indices,
                "array literal requires a comma between entries",
            ));
        }
        if self.kind.is_some_and(|previous| previous != kind) {
            return Err(ragged());
        }
        self.kind = Some(kind);
        self.entries += 1;
        self.after_value = true;
        Ok(())
    }
}
fn ragged() -> Error {
    Error::new(
        ErrorKind::Indices,
        "array literal is ragged; every sibling must have the same shape",
    )
}
/// Parses syntax and rectangular shape in linear text/rank space; values remain exact decimal text.
fn parse(text: &str, real: bool) -> Result<(Vec<usize>, Arc<[String]>)> {
    let text = text.trim().as_bytes();
    if text.first() != Some(&b'[') {
        return Err(Error::new(
            ErrorKind::Indices,
            "array literal requires brackets",
        ));
    }
    let mut frames = vec![Frame::default()];
    let mut dimensions: Vec<Option<(usize, Option<ChildKind>)>> = vec![None];
    let mut tokens = Vec::new();
    let mut position = 1;
    loop {
        while text.get(position).is_some_and(u8::is_ascii_whitespace) {
            position += 1;
        }
        let Some(&next) = text.get(position) else {
            return Err(Error::new(
                ErrorKind::Indices,
                "array literal has an unclosed bracket",
            ));
        };
        match next {
            b']' => {
                let depth = frames.len() - 1;
                let frame = frames.pop().expect("root or child frame");
                let descriptor = (frame.entries, frame.kind);
                if dimensions[depth].is_some_and(|previous| previous != descriptor) {
                    return Err(ragged());
                }
                dimensions[depth] = Some(descriptor);
                position += 1;
                if frames.is_empty() {
                    break;
                }
            }
            b',' => {
                let frame = frames.last_mut().expect("inside an array");
                if !frame.after_value {
                    return Err(Error::new(
                        ErrorKind::Indices,
                        "array literal has an empty entry",
                    ));
                }
                frame.after_value = false;
                position += 1;
            }
            b'[' => {
                frames
                    .last_mut()
                    .expect("inside an array")
                    .append(ChildKind::Array)?;
                frames.push(Frame::default());
                if dimensions.len() < frames.len() {
                    dimensions.push(None);
                }
                position += 1;
            }
            _ => {
                let begin = position;
                while text.get(position).is_some_and(|c| *c != b',' && *c != b']') {
                    position += 1;
                }
                let token = std::str::from_utf8(&text[begin..position]).map_err(|_| {
                    Error::new(ErrorKind::Domain, "array literal is not decimal text")
                })?;
                if !crate::scalar::valid_literal_token(token, real) {
                    return Err(Error::new(
                        ErrorKind::Domain,
                        format!("invalid unsuffixed array literal entry {token:?}"),
                    ));
                }
                frames
                    .last_mut()
                    .expect("inside an array")
                    .append(ChildKind::Scalar)?;
                tokens.push(
                    token
                        .chars()
                        .filter(|character| !character.is_whitespace())
                        .collect(),
                );
            }
        }
    }
    while text.get(position).is_some_and(u8::is_ascii_whitespace) {
        position += 1;
    }
    if position != text.len() {
        return Err(Error::new(
            ErrorKind::Indices,
            "unexpected text after array literal",
        ));
    }
    let shape = dimensions
        .into_iter()
        .map(|dimension| dimension.expect("every opened dimension closed").0)
        .collect();
    Ok((shape, tokens.into()))
}
