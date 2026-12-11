//! Comparison grammar for `--where`. Not the GWAS Polars parser: Hail names
//! such as `Is.SPA` and `locus.contig` are one identifier.

use crate::decode::DecodedRow;
use crate::error::HailError;

/// Hail spellings the expression may name. Unknown names fail at compile time.
pub const COLUMN_NAMES: &[&str] = &[
    "Pvalue",
    "BETA",
    "SE",
    "AF_Allele2",
    "AC_Allele2",
    "CHR",
    "POS",
    "MarkerID",
    "MissingRate",
    "Tstat",
    "var",
    "Pvalue_log10",
    "p.value.NA",
    "Is.SPA",
    "AF_case",
    "AF_ctrl",
    "Het_Q",
    "AC_case",
    "AC_ctrl",
    "Pvalue_log",
    "phenoname",
    "locus.contig",
    "locus.position",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, PartialEq)]
enum Literal {
    Number(f64),
    Text(String),
    Bool(bool),
}

#[derive(Debug, Clone)]
enum Expr {
    Cmp {
        column: String,
        op: Op,
        literal: Literal,
    },
    IsNull {
        column: String,
        negated: bool,
    },
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
}

/// Compiled `--where`. `None` means the flag was omitted.
#[derive(Debug, Clone)]
pub struct WhereExpr {
    root: Expr,
}

impl WhereExpr {
    pub fn compile(source: &str) -> Result<Self, HailError> {
        let mut parser = Parser::new(source);
        let root = parser.parse_or()?;
        parser.skip();
        if parser.peek().is_some() {
            return Err(invalid(format!(
                "trailing input at column {}",
                parser.pos + 1
            )));
        }
        check_types(&root)?;
        Ok(Self { root })
    }

    pub fn keep(&self, row: &DecodedRow) -> Result<bool, HailError> {
        eval(&self.root, row)
    }
}

fn eval(expr: &Expr, row: &DecodedRow) -> Result<bool, HailError> {
    match expr {
        Expr::And(left, right) => Ok(eval(left, row)? && eval(right, row)?),
        Expr::Or(left, right) => Ok(eval(left, row)? || eval(right, row)?),
        Expr::IsNull { column, negated } => {
            let is_null = value(column, row)?.is_null();
            Ok(if *negated { !is_null } else { is_null })
        }
        Expr::Cmp {
            column,
            op,
            literal,
        } => {
            let left = value(column, row)?;
            if left.is_null() {
                return Ok(false);
            }
            Ok(compare(left, *op, literal))
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Value<'a> {
    Number(f64),
    Text(&'a str),
    Bool(bool),
    Null,
}

impl Value<'_> {
    fn is_null(self) -> bool {
        matches!(self, Self::Null)
    }
}

fn value<'a>(column: &str, row: &'a DecodedRow) -> Result<Value<'a>, HailError> {
    let number = |raw: Option<f64>| match raw {
        Some(raw) if !raw.is_nan() => Value::Number(raw),
        _ => Value::Null,
    };
    let text = |raw: Option<&'a str>| raw.map(Value::Text).unwrap_or(Value::Null);
    let integer = |raw: Option<i64>| {
        raw.map(|raw| Value::Number(raw as f64))
            .unwrap_or(Value::Null)
    };
    Ok(match column {
        "Pvalue" => number(row.pvalue),
        "BETA" => number(row.beta),
        "SE" => number(row.se),
        "AF_Allele2" => number(row.af),
        "AC_Allele2" => integer(row.ac),
        "CHR" => text(row.chr.as_deref()),
        "POS" => integer(row.pos.map(i64::from)),
        "MarkerID" => text(row.marker_id.as_deref()),
        "MissingRate" => number(row.missing_rate),
        "Tstat" => number(row.tstat),
        "var" => number(row.var),
        "Pvalue_log10" => number(row.pvalue_log10),
        "p.value.NA" => number(row.pvalue_na),
        "Is.SPA" => row.is_spa.map(Value::Bool).unwrap_or(Value::Null),
        "AF_case" => number(row.af_case),
        "AF_ctrl" => number(row.af_ctrl),
        "phenoname" => Value::Text(row.phenoname.as_str()),
        "locus.contig" => text(row.contig.as_deref()),
        "locus.position" => integer(row.position.map(i64::from)),
        "Het_Q" => number(row.het_q),
        "AC_case" => number(row.ac_case),
        "AC_ctrl" => number(row.ac_ctrl),
        "Pvalue_log" => number(row.pvalue_log),
        other => {
            return Err(invalid(format!("unknown column {other}")));
        }
    })
}

fn compare(left: Value<'_>, op: Op, literal: &Literal) -> bool {
    match (left, literal) {
        (Value::Number(left), Literal::Number(right)) => cmp_ord(left, op, *right),
        (Value::Text(left), Literal::Text(right)) => match op {
            Op::Eq => left == right,
            Op::Ne => left != right,
            Op::Lt => left < right.as_str(),
            Op::Le => left <= right.as_str(),
            Op::Gt => left > right.as_str(),
            Op::Ge => left >= right.as_str(),
        },
        (Value::Bool(left), Literal::Bool(right)) => match op {
            Op::Eq => left == *right,
            Op::Ne => left != *right,
            _ => false,
        },
        (Value::Number(left), Literal::Bool(right)) if matches!(op, Op::Eq | Op::Ne) => {
            let as_bool = left != 0.0;
            if op == Op::Eq {
                as_bool == *right
            } else {
                as_bool != *right
            }
        }
        _ => false,
    }
}

fn cmp_ord(left: f64, op: Op, right: f64) -> bool {
    match op {
        Op::Eq => left == right,
        Op::Ne => left != right,
        Op::Lt => left < right,
        Op::Le => left <= right,
        Op::Gt => left > right,
        Op::Ge => left >= right,
    }
}

struct Parser<'a> {
    source: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(source: &'a str) -> Self {
        Self { source, pos: 0 }
    }

    fn parse_or(&mut self) -> Result<Expr, HailError> {
        let mut left = self.parse_and()?;
        while self.eat_word("or") {
            let right = self.parse_and()?;
            left = Expr::Or(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, HailError> {
        let mut left = self.parse_primary()?;
        while self.eat_word("and") {
            let right = self.parse_primary()?;
            left = Expr::And(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_primary(&mut self) -> Result<Expr, HailError> {
        self.skip();
        if self.eat("(") {
            let inner = self.parse_or()?;
            if !self.eat(")") {
                return Err(invalid("missing ')'"));
            }
            return Ok(inner);
        }
        let column = self.ident()?;
        self.skip();
        if self.eat_word("is") {
            let negated = self.eat_word("not");
            if !self.eat_word("null") {
                return Err(invalid(format!(
                    "expected 'null' after 'is' on column {column}"
                )));
            }
            return Ok(Expr::IsNull { column, negated });
        }
        let op = self.op()?;
        let literal = self.literal()?;
        Ok(Expr::Cmp {
            column,
            op,
            literal,
        })
    }

    fn ident(&mut self) -> Result<String, HailError> {
        self.skip();
        let start = self.pos;
        let bytes = self.source.as_bytes();
        if start >= bytes.len() || !is_ident_start(bytes[start]) {
            return Err(invalid(format!(
                "expected a column name at column {}",
                start + 1
            )));
        }
        let quoted = bytes[start] == b'`';
        self.pos += 1;
        if quoted {
            let close = self.source[self.pos..]
                .find('`')
                .ok_or_else(|| invalid("unterminated ` column name"))?;
            let name = &self.source[self.pos..self.pos + close];
            self.pos += close + 1;
            return self.finish_ident(name);
        }
        while self.pos < bytes.len() && is_ident_cont(bytes[self.pos]) {
            self.pos += 1;
        }
        self.finish_ident(&self.source[start..self.pos])
    }

    fn finish_ident(&self, name: &str) -> Result<String, HailError> {
        if !COLUMN_NAMES.contains(&name) {
            return Err(invalid(format!("unknown column {name}")));
        }
        Ok(name.to_string())
    }

    fn op(&mut self) -> Result<Op, HailError> {
        self.skip();
        let rest = &self.source[self.pos..];
        let (op, len) = if rest.starts_with("!=") {
            (Op::Ne, 2)
        } else if rest.starts_with("<=") {
            (Op::Le, 2)
        } else if rest.starts_with(">=") {
            (Op::Ge, 2)
        } else if rest.starts_with('=') {
            (Op::Eq, 1)
        } else if rest.starts_with('<') {
            (Op::Lt, 1)
        } else if rest.starts_with('>') {
            (Op::Gt, 1)
        } else {
            return Err(invalid(format!(
                "expected a comparison operator at column {}",
                self.pos + 1
            )));
        };
        self.pos += len;
        Ok(op)
    }

    fn literal(&mut self) -> Result<Literal, HailError> {
        self.skip();
        let rest = &self.source[self.pos..];
        if rest.is_empty() {
            return Err(invalid("expected a literal"));
        }
        let bytes = rest.as_bytes();
        if bytes[0] == b'\'' || bytes[0] == b'"' {
            let quote = bytes[0] as char;
            let mut out = String::new();
            let mut i = 1usize;
            let chars = rest.chars().skip(1);
            let mut consumed = 1usize;
            for ch in chars {
                consumed += ch.len_utf8();
                if ch == quote {
                    self.pos += consumed;
                    return Ok(Literal::Text(out));
                }
                if ch == '\\' {
                    return Err(invalid("string escapes are not accepted"));
                }
                out.push(ch);
                i += 1;
                let _ = i;
            }
            return Err(invalid("unterminated string literal"));
        }
        if self.eat_word("true") {
            return Ok(Literal::Bool(true));
        }
        if self.eat_word("false") {
            return Ok(Literal::Bool(false));
        }
        if self.eat_word("null") {
            return Err(invalid("use 'is null', not '= null'"));
        }
        let start = self.pos;
        let mut end = start;
        let src = self.source.as_bytes();
        if end < src.len() && (src[end] == b'+' || src[end] == b'-') {
            end += 1;
        }
        let mut saw_digit = false;
        let mut saw_dot = false;
        let mut saw_exp = false;
        while end < src.len() {
            let b = src[end];
            if b.is_ascii_digit() {
                saw_digit = true;
                end += 1;
            } else if b == b'.' && !saw_dot && !saw_exp {
                saw_dot = true;
                end += 1;
            } else if (b == b'e' || b == b'E') && !saw_exp && saw_digit {
                saw_exp = true;
                end += 1;
                if end < src.len() && (src[end] == b'+' || src[end] == b'-') {
                    end += 1;
                }
            } else {
                break;
            }
        }
        if !saw_digit || end == start {
            return Err(invalid(format!(
                "expected a literal at column {}",
                start + 1
            )));
        }
        let text = &self.source[start..end];
        let number = text
            .parse::<f64>()
            .map_err(|_| invalid(format!("expected a numeric literal, found {text}")))?;
        if !number.is_finite() {
            return Err(invalid("literal must be finite"));
        }
        self.pos = end;
        Ok(Literal::Number(number))
    }

    fn eat_word(&mut self, word: &str) -> bool {
        self.skip();
        let rest = &self.source[self.pos..];
        if rest.len() < word.len() || !rest[..word.len()].eq_ignore_ascii_case(word) {
            return false;
        }
        let after = rest.as_bytes().get(word.len()).copied();
        if after.is_some_and(is_ident_cont) {
            return false;
        }
        self.pos += word.len();
        true
    }

    fn eat(&mut self, token: &str) -> bool {
        self.skip();
        if self.source[self.pos..].starts_with(token) {
            self.pos += token.len();
            true
        } else {
            false
        }
    }

    fn skip(&mut self) {
        while self
            .source
            .as_bytes()
            .get(self.pos)
            .is_some_and(u8::is_ascii_whitespace)
        {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<char> {
        self.skip();
        self.source[self.pos..].chars().next()
    }
}

fn is_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_' || byte == b'`'
}

fn is_ident_cont(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.')
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColumnKind {
    Number,
    Text,
    Bool,
}

fn column_kind(column: &str) -> Result<ColumnKind, HailError> {
    match column {
        "Pvalue" | "BETA" | "SE" | "AF_Allele2" | "AC_Allele2" | "POS" | "MissingRate"
        | "Tstat" | "var" | "Pvalue_log10" | "p.value.NA" | "AF_case" | "AF_ctrl" | "Het_Q"
        | "AC_case" | "AC_ctrl" | "Pvalue_log" | "locus.position" => Ok(ColumnKind::Number),
        "CHR" | "MarkerID" | "phenoname" | "locus.contig" => Ok(ColumnKind::Text),
        "Is.SPA" => Ok(ColumnKind::Bool),
        other => Err(invalid(format!("unknown column {other}"))),
    }
}

fn kind_name(kind: ColumnKind) -> &'static str {
    match kind {
        ColumnKind::Number => "number",
        ColumnKind::Text => "text",
        ColumnKind::Bool => "bool",
    }
}

fn literal_kind(literal: &Literal) -> ColumnKind {
    match literal {
        Literal::Number(_) => ColumnKind::Number,
        Literal::Text(_) => ColumnKind::Text,
        Literal::Bool(_) => ColumnKind::Bool,
    }
}

/// A comparison whose column kind and literal kind disagree fails here, not by
/// dropping every row. `is null` is valid for every known column.
fn check_types(expr: &Expr) -> Result<(), HailError> {
    match expr {
        Expr::And(left, right) | Expr::Or(left, right) => {
            check_types(left)?;
            check_types(right)
        }
        Expr::IsNull { column, .. } => {
            column_kind(column)?;
            Ok(())
        }
        Expr::Cmp {
            column,
            op,
            literal,
        } => {
            let kind = column_kind(column)?;
            let literal_kind = literal_kind(literal);
            if kind != literal_kind {
                return Err(invalid(format!(
                    "column {column} is {} but the literal is {}",
                    kind_name(kind),
                    kind_name(literal_kind)
                )));
            }
            if kind == ColumnKind::Bool && !matches!(op, Op::Eq | Op::Ne) {
                return Err(invalid(format!(
                    "column {column} is bool and may only be compared with = or !="
                )));
            }
            Ok(())
        }
    }
}

fn invalid(message: impl Into<String>) -> HailError {
    HailError::InvalidWhere {
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(beta: f64, af: f64, pvalue: f64) -> DecodedRow {
        DecodedRow {
            contig: Some("chr1".into()),
            position: Some(10),
            ref_allele: "A".into(),
            alt_allele: "G".into(),
            phenoname: "1740555".into(),
            chr: Some("chr1".into()),
            pos: Some(10),
            marker_id: Some("rs1".into()),
            ac: Some(2),
            af: Some(af),
            missing_rate: Some(0.0),
            beta: Some(beta),
            se: Some(0.1),
            tstat: Some(1.0),
            var: Some(0.01),
            pvalue: Some(pvalue),
            pvalue_log10: Some(1.0),
            pvalue_na: Some(0.0),
            is_spa: Some(true),
            af_case: Some(0.02),
            af_ctrl: Some(0.001),
            het_q: None,
            ac_case: None,
            ac_ctrl: None,
            pvalue_log: None,
        }
    }

    #[test]
    fn beta_and_af_keeps_the_passing_row() {
        let expr = WhereExpr::compile("BETA > 0 and AF_Allele2 >= 1e-4").expect("compile");
        assert!(expr.keep(&row(0.2, 1e-4, 1e-9)).unwrap());
        assert!(!expr.keep(&row(-0.2, 1e-4, 1e-9)).unwrap());
        assert!(!expr.keep(&row(0.2, 1e-5, 1e-9)).unwrap());
    }

    #[test]
    fn unknown_column_fails_at_compile() {
        let err = WhereExpr::compile("not_a_column > 0").expect_err("unknown");
        assert!(err.to_string().contains("not_a_column"), "{err}");
    }

    #[test]
    fn type_mismatch_fails_at_compile() {
        for source in ["Is.SPA > 1", "BETA = 'x'", "CHR = 1"] {
            let err = WhereExpr::compile(source).expect_err(source);
            assert!(
                matches!(err, HailError::InvalidWhere { .. }),
                "{source}: {err}"
            );
        }
        WhereExpr::compile("Is.SPA = true").expect("bool eq");
        WhereExpr::compile("Is.SPA != false").expect("bool ne");
        let ordered = WhereExpr::compile("Is.SPA > true").expect_err("bool ordered");
        assert!(
            matches!(ordered, HailError::InvalidWhere { .. }),
            "{ordered}"
        );
        WhereExpr::compile("BETA is null").expect("null stays valid");
        WhereExpr::compile("CHR is not null").expect("text null");
    }

    #[test]
    fn dotted_names_and_null_compare() {
        let spa = WhereExpr::compile("`Is.SPA` = true").expect("spa");
        assert!(spa.keep(&row(0.1, 0.1, 0.1)).unwrap());
        let locus = WhereExpr::compile("locus.contig = 'chr1'").expect("locus");
        assert!(locus.keep(&row(0.1, 0.1, 0.1)).unwrap());
        let nan = row(0.1, 0.1, f64::NAN);
        let is_null = WhereExpr::compile("Pvalue is null").expect("null");
        assert!(is_null.keep(&nan).unwrap());
        assert!(!is_null.keep(&row(0.1, 0.1, 0.1)).unwrap());
    }

    #[test]
    fn missing_value_makes_a_comparison_false_and_is_null_true() {
        let mut missing = row(0.2, 1e-4, 1e-9);
        missing.beta = None;
        missing.chr = None;
        let cmp = WhereExpr::compile("BETA > 0").expect("cmp");
        assert!(!cmp.keep(&missing).unwrap());
        let is_null = WhereExpr::compile("BETA is null").expect("null");
        assert!(is_null.keep(&missing).unwrap());
        let not_null = WhereExpr::compile("CHR is not null").expect("not null");
        assert!(!not_null.keep(&missing).unwrap());
        assert!(not_null.keep(&row(0.2, 1e-4, 1e-9)).unwrap());
    }

    #[test]
    fn meta_where_reads_het_q_and_treats_nan_as_null() {
        let mut meta = row(0.2, 1e-4, 1e-9);
        meta.het_q = Some(19.52);
        meta.ac_case = Some(3.0);
        meta.pvalue_log = Some(-2.0);
        let het = WhereExpr::compile("Het_Q > 10").expect("het");
        assert!(het.keep(&meta).unwrap());
        assert!(!het.keep(&row(0.2, 1e-4, 1e-9)).unwrap());
        let log_p = WhereExpr::compile("Pvalue_log < 0").expect("log");
        assert!(log_p.keep(&meta).unwrap());
        let cases = WhereExpr::compile("AC_case is null").expect("cases");
        assert!(cases.keep(&row(0.2, 1e-4, 1e-9)).unwrap());
        assert!(!cases.keep(&meta).unwrap());
        let controls = WhereExpr::compile("AC_ctrl is null").expect("controls");
        assert!(controls.keep(&row(0.2, 1e-4, 1e-9)).unwrap());
        meta.ac_ctrl = Some(1.0);
        assert!(!controls.keep(&meta).unwrap());

        meta.het_q = Some(f64::NAN);
        let is_null = WhereExpr::compile("Het_Q is null").expect("nan");
        assert!(is_null.keep(&meta).unwrap());
        assert!(!het.keep(&meta).unwrap());
    }
}
