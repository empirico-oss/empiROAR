//! Headline threshold AND the optional `--where` comparison grammar.
//!
//! Compiled once, against the logical schema, before any file opens. An
//! unknown column or a token the grammar rejects is a plan failure, not a
//! per-file one.
//!
//! The grammar is `column <op> literal`, joined by `and` / `or`, with
//! parentheses. It compiles to a Polars `Expr` so evaluation stays columnar.
//! It is not a Polars expression string: the workspace Polars build has no
//! `sql` feature, and enabling it would turn that feature on for every Polars
//! user in the workspace.

use arrow::datatypes::{DataType, Schema};
use polars::prelude::{col, lit, DataFrame, Expr, IntoLazy, Series};

/// Operators, joins, and grouping the `--where` grammar accepts.
pub(crate) const WHERE_GRAMMAR: &str =
    "column <op> literal (= != < <= > >=), column is null, column is not null, joined by and/or, with parentheses";

use crate::error::FilterError;

/// A filter compiled once and applied to each decoded batch.
pub struct RowPredicate {
    threshold: f64,
    where_expr: Option<Expr>,
    /// Columns the expression names. Empty when `--where` is absent.
    referenced_columns: Vec<String>,
}

impl RowPredicate {
    /// Headline is not null and headline `<= threshold`, AND `where_expr` when set.
    ///
    /// The scan applies the bound to [`crate::kind::ResultKind::p_value_column`]:
    /// `p_value` on a GWAS tree, `meta_p_value` on a meta tree. `where_expr` is
    /// compiled against `schema` here, which is that tree's logical schema. A
    /// name the schema does not contain, or an expression this grammar rejects,
    /// returns before the caller opens a file.
    pub fn compile(
        schema: &Schema,
        threshold: f64,
        where_expr: Option<&str>,
        partition_columns: &[&str],
    ) -> Result<Self, FilterError> {
        let where_expr = where_expr.map(|raw| parse_where(raw, schema)).transpose()?;
        let referenced_columns = where_expr.as_ref().map(column_names).unwrap_or_default();
        // The scan evaluates `--where` on the file batch, before partition
        // values are filled. A Hive column compiles against the logical schema
        // and then fails mid-scan, after the session has opened.
        if let Some(name) = referenced_columns
            .iter()
            .find(|name| partition_columns.contains(&name.as_str()))
        {
            return Err(FilterError::InvalidWhere {
                message: format!(
                    "{name} is a Hive partition column; select it with --phenotypes, --chromosomes, or --sample-set-id"
                ),
            });
        }
        Ok(Self {
            threshold,
            where_expr,
            referenced_columns,
        })
    }

    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    pub fn where_expr(&self) -> Option<&Expr> {
        self.where_expr.as_ref()
    }

    /// Columns the compiled expression names. Empty when `--where` is absent.
    ///
    /// The scan projects only these columns into the evaluator. A name the
    /// schema does not contain fails in `compile`, so every name here is a
    /// column of the detected tree's logical schema.
    pub fn referenced_columns(&self) -> &[String] {
        &self.referenced_columns
    }

    /// Evaluate `expr` against a frame that already contains its columns.
    ///
    /// The headline bound is applied by the scan, so this series is only the
    /// caller expression. A non-boolean result is refused before a write.
    pub fn evaluate(expr: &Expr, frame: &DataFrame) -> Result<Series, FilterError> {
        let selected = frame
            .clone()
            .lazy()
            .select([expr.clone().alias("keep")])
            .collect()
            .map_err(|error| FilterError::InvalidWhere {
                message: error.to_string(),
            })?;
        Ok(selected
            .column("keep")
            .map_err(|error| FilterError::InvalidWhere {
                message: error.to_string(),
            })?
            .as_materialized_series()
            .clone())
    }
}

fn column_names(expr: &Expr) -> Vec<String> {
    let mut names = Vec::new();
    collect_columns(expr, &mut names);
    names.sort();
    names.dedup();
    names
}

/// Names this grammar can produce. Binary nodes cover `column <op> literal`
/// joined by `and` / `or`; both sides are walked.
fn collect_columns(expr: &Expr, names: &mut Vec<String>) {
    match expr {
        Expr::Column(name) => names.push(name.to_string()),
        Expr::Alias(inner, _) => collect_columns(inner, names),
        Expr::BinaryExpr { left, right, .. } => {
            collect_columns(left, names);
            collect_columns(right, names);
        }
        Expr::Function { input, .. } => {
            for inner in input {
                collect_columns(inner, names);
            }
        }
        _ => {}
    }
}

/// Types [`crate::read`] can turn into a comparison series, plus the integer
/// and float types the result schemas use (`UInt16`, `UInt32`, `Float32`,
/// `Float64`). Meta `n_studies` is `UInt16`.
///
/// A type outside this set is a compile failure. Discovering it on the first
/// decoded batch would already have opened the session and may have published
/// a part.
pub(crate) fn where_type_supported(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8
            | DataType::Float32
            | DataType::Float64
            | DataType::Boolean
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Int32
            | DataType::Int64
    )
}

/// `column <op> literal`, joined by `and` / `or`. Parentheses group one clause.
fn parse_where(raw: &str, schema: &Schema) -> Result<Expr, FilterError> {
    let tokens = tokenize(raw)?;
    let mut parser = Parser {
        tokens: &tokens,
        index: 0,
        schema,
    };
    let expr = parser.parse_or()?;
    if parser.index != tokens.len() {
        return Err(invalid(
            raw,
            &format!("unexpected token {}", token_text(&tokens[parser.index])),
        ));
    }
    Ok(expr)
}

struct Parser<'a> {
    tokens: &'a [Token],
    index: usize,
    schema: &'a Schema,
}

impl<'a> Parser<'a> {
    fn parse_or(&mut self) -> Result<Expr, FilterError> {
        let mut expr = self.parse_and()?;
        while self.eat_word("or") {
            expr = expr.or(self.parse_and()?);
        }
        Ok(expr)
    }

    fn parse_and(&mut self) -> Result<Expr, FilterError> {
        let mut expr = self.parse_cmp()?;
        while self.eat_word("and") {
            expr = expr.and(self.parse_cmp()?);
        }
        Ok(expr)
    }

    fn parse_cmp(&mut self) -> Result<Expr, FilterError> {
        if self.eat_symbol('(') {
            let inner = self.parse_or()?;
            self.expect_symbol(')')?;
            return Ok(inner);
        }
        let name = self.expect_ident()?;
        let Some(field) = self.schema.field_with_name(&name).ok() else {
            return Err(invalid(
                &name,
                &format!(
                    "unknown column {name:?}; expected a column of the detected result schema"
                ),
            ));
        };
        if !where_type_supported(field.data_type()) {
            return Err(invalid(
                &name,
                &format!(
                    "column {name} has type {} which --where cannot compare",
                    field.data_type()
                ),
            ));
        }
        if self.eat_word("is") {
            let negated = self.eat_word("not");
            if !self.eat_word("null") {
                return Err(invalid("", "expected 'null' after 'is'"));
            }
            let column = col(name.as_str());
            return Ok(if negated {
                column.is_not_null()
            } else {
                column.is_null()
            });
        }
        let op = self.expect_op()?;
        let value = self.expect_literal()?;
        let column = col(name.as_str());
        Ok(match op {
            "=" => column.eq(value),
            "!=" => column.neq(value),
            "<" => column.lt(value),
            "<=" => column.lt_eq(value),
            ">" => column.gt(value),
            ">=" => column.gt_eq(value),
            other => {
                return Err(FilterError::InvalidWhere {
                    message: format!("unsupported operator {other}"),
                })
            }
        })
    }

    fn eat_word(&mut self, word: &str) -> bool {
        match self.tokens.get(self.index) {
            Some(Token::Word(found)) if found.eq_ignore_ascii_case(word) => {
                self.index += 1;
                true
            }
            _ => false,
        }
    }

    fn eat_symbol(&mut self, symbol: char) -> bool {
        match self.tokens.get(self.index) {
            Some(Token::Symbol(found)) if *found == symbol => {
                self.index += 1;
                true
            }
            _ => false,
        }
    }

    fn expect_ident(&mut self) -> Result<String, FilterError> {
        match self.tokens.get(self.index) {
            Some(Token::Word(name)) => {
                self.index += 1;
                Ok(name.clone())
            }
            Some(other) => Err(invalid(
                "",
                &format!("expected a column name, got {}", token_text(other)),
            )),
            None => Err(invalid("", "expected a column name")),
        }
    }

    fn expect_op(&mut self) -> Result<&'static str, FilterError> {
        let op = match self.tokens.get(self.index) {
            Some(Token::Op(op)) => *op,
            Some(other) => {
                return Err(invalid(
                    "",
                    &format!("expected a comparison operator, got {}", token_text(other)),
                ))
            }
            None => return Err(invalid("", "expected a comparison operator")),
        };
        self.index += 1;
        Ok(op)
    }

    fn expect_symbol(&mut self, symbol: char) -> Result<(), FilterError> {
        if self.eat_symbol(symbol) {
            Ok(())
        } else {
            Err(invalid(
                "",
                &match self.tokens.get(self.index) {
                    Some(token) => format!("expected '{symbol}', got {}", token_text(token)),
                    None => format!("expected '{symbol}'"),
                },
            ))
        }
    }

    fn expect_literal(&mut self) -> Result<Expr, FilterError> {
        let token = self
            .tokens
            .get(self.index)
            .cloned()
            .ok_or_else(|| invalid("", "expected a literal"))?;
        self.index += 1;
        match token {
            Token::Number(value) => Ok(lit(value)),
            Token::String(value) => Ok(lit(value)),
            Token::Word(word) if word.eq_ignore_ascii_case("true") => Ok(lit(true)),
            Token::Word(word) if word.eq_ignore_ascii_case("false") => Ok(lit(false)),
            Token::Word(word) if word.eq_ignore_ascii_case("null") => Err(invalid(
                "",
                "null is not a comparison literal; write 'column is null' or 'column is not null'",
            )),
            other => Err(invalid(
                "",
                &format!(
                    "expected a number, string, true, or false, got {}",
                    token_text(&other)
                ),
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Word(String),
    Number(f64),
    String(String),
    Op(&'static str),
    Symbol(char),
}

fn tokenize(raw: &str) -> Result<Vec<Token>, FilterError> {
    let bytes = raw.as_bytes();
    let mut index = 0;
    let mut tokens = Vec::new();
    while index < bytes.len() {
        let ch = bytes[index] as char;
        if ch.is_ascii_whitespace() {
            index += 1;
            continue;
        }
        if let Some(op) = operator_at(bytes, index) {
            tokens.push(Token::Op(op));
            index += op.len();
            continue;
        }
        if ch == '(' || ch == ')' {
            tokens.push(Token::Symbol(ch));
            index += 1;
            continue;
        }
        if ch == '\'' || ch == '"' {
            let quote = ch;
            index += 1;
            let start = index;
            while index < bytes.len() && bytes[index] as char != quote {
                index += 1;
            }
            if index >= bytes.len() {
                return Err(invalid(raw, "unterminated string"));
            }
            let value = raw[start..index].to_string();
            index += 1;
            tokens.push(Token::String(value));
            continue;
        }
        if ch.is_ascii_digit()
            || (ch == '-' && index + 1 < bytes.len() && (bytes[index + 1] as char).is_ascii_digit())
        {
            let start = index;
            index += 1;
            while index < bytes.len() && is_number_char(bytes[index] as char) {
                index += 1;
            }
            let text = &raw[start..index];
            let value = text
                .parse::<f64>()
                .map_err(|_| invalid(raw, "bad number"))?;
            tokens.push(Token::Number(value));
            continue;
        }
        if is_ident_start(ch) {
            let start = index;
            index += 1;
            while index < bytes.len() && is_ident_char(bytes[index] as char) {
                index += 1;
            }
            tokens.push(Token::Word(raw[start..index].to_string()));
            continue;
        }
        return Err(invalid(raw, &format!("unexpected character {ch}")));
    }
    if tokens.is_empty() {
        return Err(invalid(raw, "empty expression"));
    }
    Ok(tokens)
}

fn operator_at(bytes: &[u8], index: usize) -> Option<&'static str> {
    let rest = &bytes[index..];
    for op in ["<=", ">=", "!=", "=", "<", ">"] {
        if rest.starts_with(op.as_bytes()) {
            return Some(op);
        }
    }
    None
}

fn is_number_char(ch: char) -> bool {
    ch.is_ascii_digit() || ch == '.' || ch == 'e' || ch == 'E' || ch == '+' || ch == '-'
}

fn is_ident_start(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ch == '_'
}

fn is_ident_char(ch: char) -> bool {
    is_ident_start(ch) || ch.is_ascii_digit()
}

fn token_text(token: &Token) -> String {
    match token {
        Token::Word(value) | Token::String(value) => format!("{value:?}"),
        Token::Number(value) => value.to_string(),
        Token::Op(value) => (*value).to_string(),
        Token::Symbol(value) => value.to_string(),
    }
}

fn invalid(raw: &str, why: &str) -> FilterError {
    let at = if raw.is_empty() {
        String::new()
    } else {
        format!(" in {raw:?}")
    };
    FilterError::InvalidWhere {
        message: format!("{WHERE_GRAMMAR}: {why}{at}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_gwas::results_repo::gwas_results_schema;

    #[test]
    fn referenced_columns_are_only_the_names_in_the_expression() {
        let schema = gwas_results_schema();
        let predicate = RowPredicate::compile(
            &schema,
            1e-5,
            Some("beta > 0 and (standard_error <= 0.2 or effect_allele = \"A\")"),
            &[],
        )
        .expect("grammar");
        assert_eq!(
            predicate.referenced_columns(),
            ["beta", "effect_allele", "standard_error"]
        );
    }

    #[test]
    fn a_polars_method_names_the_grammar_and_the_token() {
        let schema = gwas_results_schema();
        let Err(error) = RowPredicate::compile(&schema, 1e-5, Some("beta.abs() > 0.1"), &[]) else {
            panic!("method call is outside the grammar");
        };
        let message = error.to_string();
        assert!(
            message.contains("column <op> literal") && message.contains("unexpected character"),
            "{message}"
        );
    }

    #[test]
    fn equality_with_null_is_rejected_and_is_null_compiles() {
        let schema = gwas_results_schema();
        let Err(error) = RowPredicate::compile(&schema, 1.0, Some("beta = null"), &[]) else {
            panic!("= null must be rejected");
        };
        let message = error.to_string();
        assert!(
            message.contains("is null") && message.contains("null"),
            "{message}"
        );
        RowPredicate::compile(&schema, 1.0, Some("beta is null"), &[]).expect("is null");
        RowPredicate::compile(&schema, 1.0, Some("beta is not null"), &[]).expect("is not null");
    }

    #[test]
    fn integer_and_float_schema_columns_compile_and_an_unsupported_type_names_itself() {
        let schema = gwas_results_schema();
        for expr in ["position > 1", "n_samples > 0", "beta > 0", "p_value <= 1"] {
            RowPredicate::compile(&schema, 1.0, Some(expr), &[])
                .unwrap_or_else(|error| panic!("{expr} must compile: {error}"));
        }
        let mut fields: Vec<arrow::datatypes::FieldRef> = schema.fields().iter().cloned().collect();
        fields.push(arrow::datatypes::Field::new("payload", DataType::Binary, true).into());
        let schema = Schema::new(fields);
        let Err(error) = RowPredicate::compile(&schema, 1.0, Some("payload > 0"), &[]) else {
            panic!("Binary is not a comparison type");
        };
        let message = error.to_string();
        assert!(
            message.contains("payload") && message.contains("Binary"),
            "{message}"
        );
    }

    #[test]
    fn a_column_from_the_other_tree_is_rejected_at_compile() {
        let gwas = gwas_results_schema();
        let Err(gwas_err) = RowPredicate::compile(&gwas, 1.0, Some("meta_p_value < 0.05"), &[])
        else {
            panic!("meta_p_value is not a GWAS column");
        };
        assert!(gwas_err.to_string().contains("meta_p_value"));
        let meta = empiroar_gwas::meta::meta_results_schema();
        let Err(meta_err) = RowPredicate::compile(&meta, 1.0, Some("p_value < 0.05"), &[]) else {
            panic!("p_value is not a meta column");
        };
        assert!(meta_err.to_string().contains("p_value"));
        RowPredicate::compile(&meta, 1.0, Some("n_studies >= 2"), &[]).expect("n_studies compiles");
        let Err(hive) = RowPredicate::compile(
            &meta,
            1.0,
            Some("phenotype_id = \"bmi\""),
            crate::kind::ResultKind::Meta.input_levels(),
        ) else {
            panic!("a Hive column must be rejected before a scan");
        };
        assert!(hive.to_string().contains("phenotype_id"));
    }
}
