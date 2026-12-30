use std::collections::HashMap;
use std::fmt::Write as _;
use std::rc::Rc;
use thiserror::Error;

/// 1-indexed line and column location in DSL source text.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ScriptSpan {
    pub line: usize,
    pub column: usize,
}

/// Structured syntax and semantic errors returned by [`parse_script_dsl`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ScriptParseError {
    #[error(
        "unexpected token `{found}` at {}:{}, expected {expected}",
        span.line,
        span.column
    )]
    UnexpectedToken {
        span: ScriptSpan,
        found: String,
        expected: String,
    },
    #[error(
        "unterminated block `{delimiter}` opened at {}:{}",
        span.line,
        span.column
    )]
    UnterminatedBlock { span: ScriptSpan, delimiter: char },
    #[error("unknown identifier `{name}` at {}:{}", span.line, span.column)]
    UnknownIdentifier { span: ScriptSpan, name: String },
    #[error("invalid number `{raw}` at {}:{}", span.line, span.column)]
    InvalidNumber { span: ScriptSpan, raw: String },
    #[error("invalid event order at {}:{}: {reason}", span.line, span.column)]
    InvalidEventOrder { span: ScriptSpan, reason: String },
    #[error("duplicate variable `{name}` at {}:{}", span.line, span.column)]
    DuplicateVariable { span: ScriptSpan, name: String },
    #[error(
        "arity mismatch for `{callee}` at {}:{}: expected {expected}, got {found}",
        span.line,
        span.column
    )]
    ArityMismatch {
        span: ScriptSpan,
        callee: String,
        expected: &'static str,
        found: usize,
    },
}

impl ScriptParseError {
    pub fn span(&self) -> ScriptSpan {
        match self {
            Self::UnexpectedToken { span, .. }
            | Self::UnterminatedBlock { span, .. }
            | Self::UnknownIdentifier { span, .. }
            | Self::InvalidNumber { span, .. }
            | Self::InvalidEventOrder { span, .. }
            | Self::DuplicateVariable { span, .. }
            | Self::ArityMismatch { span, .. } => *span,
        }
    }
}

/// State variable declaration at the header of a DSL script.
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptVarDecl {
    pub name: String,
    pub initial_value: f64,
}

/// Elementary comparison operator inside a conditional block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Gt,
    Ge,
    Lt,
    Le,
}

impl CmpOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::Lt => "<",
            Self::Le => "<=",
        }
    }
}

/// Boolean condition tree supporting comparisons and logical combinators.
#[derive(Clone, Debug, PartialEq)]
pub enum DslCond {
    Compare {
        lhs: DslExpr,
        op: CmpOp,
        rhs: DslExpr,
    },
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
    Not(Box<Self>),
}

/// Numeric payoff expression in the Savine DSL.
#[derive(Clone, Debug, PartialEq)]
pub enum DslExpr {
    Const(f64),
    Var(usize),
    Spot(usize),
    Fixing {
        asset: usize,
        fixing: usize,
    },
    Hist {
        asset: usize,
        time: f64,
        value: f64,
    },
    Neg(Box<Self>),
    Ln(Box<Self>),
    Exp(Box<Self>),
    Sqrt(Box<Self>),
    Abs(Box<Self>),
    Add(Box<Self>, Box<Self>),
    Sub(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),
    Div(Box<Self>, Box<Self>),
    Min(Box<Self>, Box<Self>),
    Max(Box<Self>, Box<Self>),
    SmoothStep {
        x: Box<Self>,
        threshold: Box<Self>,
        half_width: f64,
    },
    Barrier {
        x: Box<Self>,
        threshold: f64,
        half_width: f64,
    },
    /// First-class LSMC conditional expectation `E(expr | b1, b2, ...)`.
    CondExp {
        expr: Box<Self>,
        basis: Vec<Self>,
    },
}

/// Statement executed within an event block.
#[derive(Clone, Debug, PartialEq)]
pub enum DslStmt {
    Assign {
        var: usize,
        expr: DslExpr,
    },
    If {
        cond: DslCond,
        then_body: Vec<Self>,
        else_body: Vec<Self>,
    },
    Pay {
        amount: DslExpr,
        currency_index: usize,
        discount_time: f64,
    },
    Autocall {
        spot_expr: DslExpr,
        barrier: f64,
        half_width: f64,
        redemption: DslExpr,
        discount_time: f64,
    },
    /// First-class early-exercise decision `exercise(payoff, discount_time[, half_width] [| b1, ...])`.
    Exercise {
        payoff: DslExpr,
        currency_index: usize,
        discount_time: f64,
        half_width: f64,
        basis: Vec<DslExpr>,
    },
}

/// Chronological event block evaluated at a fixed observation date `time`.
#[derive(Clone, Debug, PartialEq)]
pub struct DslEvent {
    pub time: f64,
    pub statements: Vec<DslStmt>,
}

/// Parsed multi-asset, multi-currency derivative payoff script.
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptDslProgram {
    pub vars: Vec<ScriptVarDecl>,
    pub events: Vec<DslEvent>,
}

impl ScriptDslProgram {
    /// Minimum number of simulated underlying assets referenced by the script
    /// (at least 1 so SoA evaluators always know the path batch length).
    /// Unrepresentable counts in hand-built programs saturate at `usize::MAX`.
    pub fn num_assets(&self) -> usize {
        self.requirements().assets
    }

    /// Required currency slots (`max(currency_index) + 1`, at least 1), saturating
    /// at `usize::MAX` for invalid hand-built programs.
    pub fn num_currencies(&self) -> usize {
        self.requirements().currencies
    }

    /// Whether an exercise decision or conditional expectation needs paths
    /// for a regression, including in an inactive branch.
    pub fn requires_batch_regression(&self) -> bool {
        self.requirements().batch
    }

    pub(crate) fn requirements(&self) -> ScriptRequirements<'static> {
        self.requirements_for(usize::MAX, None)
    }

    pub(crate) fn requirements_for<'a>(
        &self,
        domain_count: usize,
        historical: Option<&'a crate::HistoricalFixings>,
    ) -> ScriptRequirements<'a> {
        let mut req = ScriptRequirements {
            assets: 1,
            currencies: 1,
            batch: false,
            domain_count,
            historical,
            missing_domain: None,
        };
        for ev in &self.events {
            req.block(&ev.statements);
        }
        req
    }
}

pub(crate) struct ScriptRequirements<'a> {
    pub assets: usize,
    pub currencies: usize,
    pub batch: bool,
    domain_count: usize,
    historical: Option<&'a crate::HistoricalFixings>,
    pub missing_domain: Option<usize>,
}

impl ScriptRequirements<'_> {
    fn block(&mut self, statements: &[DslStmt]) {
        for stmt in statements {
            match stmt {
                DslStmt::Assign { expr, .. } => self.expr(expr),
                DslStmt::Pay {
                    amount,
                    currency_index,
                    ..
                } => {
                    self.currencies = self.currencies.max(currency_index.saturating_add(1));
                    self.expr(amount);
                }
                DslStmt::Exercise {
                    payoff,
                    currency_index,
                    basis,
                    ..
                } => {
                    self.currencies = self.currencies.max(currency_index.saturating_add(1));
                    self.regression(payoff, basis);
                }
                DslStmt::Autocall {
                    spot_expr,
                    redemption,
                    ..
                } => {
                    self.expr(spot_expr);
                    self.expr(redemption);
                }
                DslStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.cond(cond);
                    self.block(then_body);
                    self.block(else_body);
                }
            }
        }
    }

    fn regression(&mut self, target: &DslExpr, basis: &[DslExpr]) {
        self.batch = true;
        self.expr(target);
        for b in basis {
            self.expr(b);
        }
    }

    fn cond(&mut self, cond: &DslCond) {
        match cond {
            DslCond::Compare { lhs, rhs, .. } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            DslCond::And(a, b) | DslCond::Or(a, b) => {
                self.cond(a);
                self.cond(b);
            }
            DslCond::Not(c) => self.cond(c),
        }
    }

    fn expr(&mut self, expr: &DslExpr) {
        match expr {
            DslExpr::Const(_) | DslExpr::Var(_) => {}
            DslExpr::Spot(a)
            | DslExpr::Fixing { asset: a, .. }
            | DslExpr::Hist { asset: a, .. } => {
                self.assets = self.assets.max(a.saturating_add(1));
                // Known observations keep their slot but require no live domain.
                if *a >= self.domain_count
                    && !matches!(expr, DslExpr::Hist { time, .. } if *time <= 0.)
                    && !matches!(expr, DslExpr::Fixing { fixing, .. }
                        if self.historical.and_then(|h| h.get(*a, *fixing)).is_some())
                {
                    self.missing_domain.get_or_insert(*a);
                }
            }
            DslExpr::Neg(x)
            | DslExpr::Ln(x)
            | DslExpr::Exp(x)
            | DslExpr::Sqrt(x)
            | DslExpr::Abs(x)
            | DslExpr::Barrier { x, .. } => self.expr(x),
            DslExpr::Add(a, b)
            | DslExpr::Sub(a, b)
            | DslExpr::Mul(a, b)
            | DslExpr::Div(a, b)
            | DslExpr::Min(a, b)
            | DslExpr::Max(a, b)
            | DslExpr::SmoothStep {
                x: a, threshold: b, ..
            } => {
                self.expr(a);
                self.expr(b);
            }
            DslExpr::CondExp { expr, basis } => self.regression(expr, basis),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum TokenKind {
    Var,
    Event,
    If,
    Else,
    And,
    Or,
    Not,
    Ident(String),
    Number { value: f64, raw: String },
    LParen,
    RParen,
    LBrace,
    RBrace,
    Comma,
    Pipe,
    Semicolon,
    Assign,
    Plus,
    Minus,
    Star,
    Slash,
    Gt,
    Ge,
    Lt,
    Le,
}

impl TokenKind {
    fn describe(&self) -> String {
        match self {
            Self::Var => "var".into(),
            Self::Event => "event".into(),
            Self::If => "if".into(),
            Self::Else => "else".into(),
            Self::And => "and".into(),
            Self::Or => "or".into(),
            Self::Not => "not".into(),
            Self::Ident(s) => s.clone(),
            Self::Number { raw, .. } => raw.clone(),
            Self::LParen => "(".into(),
            Self::RParen => ")".into(),
            Self::LBrace => "{".into(),
            Self::RBrace => "}".into(),
            Self::Comma => ",".into(),
            Self::Pipe => "|".into(),
            Self::Semicolon => ";".into(),
            Self::Assign => "=".into(),
            Self::Plus => "+".into(),
            Self::Minus => "-".into(),
            Self::Star => "*".into(),
            Self::Slash => "/".into(),
            Self::Gt => ">".into(),
            Self::Ge => ">=".into(),
            Self::Lt => "<".into(),
            Self::Le => "<=".into(),
        }
    }
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokenKind,
    span: ScriptSpan,
}

fn lex(src: &str) -> Result<(Vec<Token>, ScriptSpan), ScriptParseError> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if b == b'\r' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'\n' {
                i += 1;
            }
            line += 1;
            col = 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            col += 1;
            continue;
        }
        if b == b'#' || (b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') {
            while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                let ch_len = src[i..].chars().next().map_or(1, char::len_utf8);
                i += ch_len;
                col += 1;
            }
            continue;
        }

        let span = ScriptSpan { line, column: col };

        if b.is_ascii_digit() || b == b'.' {
            let start = i;
            let mut has_exp = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c.is_ascii_digit() || c == b'.' {
                    i += 1;
                    col += 1;
                } else if (c == b'e' || c == b'E') && !has_exp {
                    has_exp = true;
                    i += 1;
                    col += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                        col += 1;
                    }
                } else if c.is_ascii_alphabetic() || c == b'_' {
                    i += 1;
                    col += 1;
                } else {
                    break;
                }
            }
            let raw = src[start..i].to_string();
            let value = match raw.parse::<f64>() {
                Ok(v) if v.is_finite() => normalize_zero(v),
                _ => return Err(ScriptParseError::InvalidNumber { span, raw }),
            };
            tokens.push(Token {
                kind: TokenKind::Number { value, raw },
                span,
            });
            continue;
        }

        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
                col += 1;
            }
            let word = &src[start..i];
            let kind = match word {
                "var" => TokenKind::Var,
                "event" => TokenKind::Event,
                "if" => TokenKind::If,
                "else" => TokenKind::Else,
                "and" => TokenKind::And,
                "or" => TokenKind::Or,
                "not" => TokenKind::Not,
                _ => TokenKind::Ident(word.to_string()),
            };
            tokens.push(Token { kind, span });
            continue;
        }

        let (kind, len) = match b {
            b'(' => (TokenKind::LParen, 1),
            b')' => (TokenKind::RParen, 1),
            b'{' => (TokenKind::LBrace, 1),
            b'}' => (TokenKind::RBrace, 1),
            b',' => (TokenKind::Comma, 1),
            b';' => (TokenKind::Semicolon, 1),
            b'+' => (TokenKind::Plus, 1),
            b'-' => (TokenKind::Minus, 1),
            b'*' => (TokenKind::Star, 1),
            b'/' => (TokenKind::Slash, 1),
            b'=' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    return Err(ScriptParseError::UnexpectedToken {
                        span,
                        found: "==".into(),
                        expected: "comparison operator (`>`, `>=`, `<`, `<=`) or `=`".into(),
                    });
                }
                (TokenKind::Assign, 1)
            }
            b'>' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    (TokenKind::Ge, 2)
                } else {
                    (TokenKind::Gt, 1)
                }
            }
            b'<' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    (TokenKind::Le, 2)
                } else {
                    (TokenKind::Lt, 1)
                }
            }
            b'&' if i + 1 < bytes.len() && bytes[i + 1] == b'&' => (TokenKind::And, 2),
            b'|' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'|' {
                    (TokenKind::Or, 2)
                } else {
                    (TokenKind::Pipe, 1)
                }
            }
            b'!' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    return Err(ScriptParseError::UnexpectedToken {
                        span,
                        found: "!=".into(),
                        expected: "comparison operator (`>`, `>=`, `<`, `<=`)".into(),
                    });
                }
                (TokenKind::Not, 1)
            }
            _ => {
                let ch = src[i..].chars().next().unwrap_or('?');
                return Err(ScriptParseError::UnexpectedToken {
                    span,
                    found: ch.to_string(),
                    expected: "valid DSL token".into(),
                });
            }
        };
        i += len;
        col += len;
        tokens.push(Token { kind, span });
    }

    Ok((tokens, ScriptSpan { line, column: col }))
}

#[inline]
pub(crate) fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn is_reserved_builtin(name: &str) -> bool {
    matches!(
        name,
        "pay"
            | "pay_ccy"
            | "autocall"
            | "exercise"
            | "exercise_ccy"
            | "spot"
            | "fixing"
            | "hist"
            | "min"
            | "max"
            | "ln"
            | "exp"
            | "sqrt"
            | "abs"
            | "E"
            | "smooth_step"
            | "barrier"
    )
}

type TokenRange = (usize, usize);
type PipeArgRanges = (Vec<TokenRange>, Option<Vec<TokenRange>>);

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    end: usize,
    eof_span: ScriptSpan,
    var_indices: Rc<HashMap<String, usize>>,
}

impl<'a> Parser<'a> {
    fn new(tokens: &'a [Token], eof_span: ScriptSpan) -> Self {
        Self {
            tokens,
            pos: 0,
            end: tokens.len(),
            eof_span,
            var_indices: Rc::default(),
        }
    }

    fn sub_parser(&self, start: usize, end: usize) -> Self {
        let eof_span = self.tokens.get(end).map_or(self.eof_span, |tok| tok.span);
        Self {
            tokens: self.tokens,
            pos: start,
            end,
            eof_span,
            var_indices: self.var_indices.clone(),
        }
    }

    fn peek(&self) -> Option<&'a Token> {
        (self.pos < self.end).then(|| &self.tokens[self.pos])
    }

    fn current_span(&self) -> ScriptSpan {
        self.peek().map_or(self.eof_span, |t| t.span)
    }

    fn next_token(&mut self) -> Option<&'a Token> {
        let tok = self.peek()?;
        self.pos += 1;
        Some(tok)
    }

    fn unexpected(&self, expected: impl Into<String>) -> ScriptParseError {
        match self.peek() {
            Some(tok) => ScriptParseError::UnexpectedToken {
                span: tok.span,
                found: tok.kind.describe(),
                expected: expected.into(),
            },
            None => ScriptParseError::UnexpectedToken {
                span: self.eof_span,
                found: "<eof>".into(),
                expected: expected.into(),
            },
        }
    }

    fn expect_semicolon(&mut self) -> Result<(), ScriptParseError> {
        match self.peek() {
            Some(tok) if tok.kind == TokenKind::Semicolon => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(self.unexpected("`;`")),
        }
    }

    fn parse_program(&mut self) -> Result<ScriptDslProgram, ScriptParseError> {
        let mut vars = Vec::new();
        while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Var)) {
            let decl = self.parse_var_decl()?;
            vars.push(decl);
        }

        if self.peek().is_none() {
            return Err(self.unexpected("`var` or `event`"));
        }

        let mut events = Vec::new();
        let mut prev_time: Option<f64> = None;
        while self.peek().is_some() {
            let tok = self.peek().unwrap();
            if tok.kind != TokenKind::Event {
                return Err(self.unexpected("`event`"));
            }
            self.pos += 1;
            let (time, time_span) = self.parse_signed_number("event time literal")?;
            if !time.is_finite() || time < 0.0 {
                return Err(ScriptParseError::InvalidEventOrder {
                    span: time_span,
                    reason: format!("event time {time} must be finite and non-negative"),
                });
            }
            if let Some(prev) = prev_time
                && time <= prev
            {
                return Err(ScriptParseError::InvalidEventOrder {
                    span: time_span,
                    reason: format!(
                        "event time {time} must be strictly greater than previous event time {prev}"
                    ),
                });
            }
            prev_time = Some(time);
            let statements = self.parse_brace_block()?;
            events.push(DslEvent { time, statements });
        }

        Ok(ScriptDslProgram { vars, events })
    }

    fn parse_var_decl(&mut self) -> Result<ScriptVarDecl, ScriptParseError> {
        self.pos += 1; // consume `var`
        let (name, name_span) = match self.peek() {
            Some(Token {
                kind: TokenKind::Ident(s),
                span,
            }) => {
                if is_reserved_builtin(s) {
                    return Err(ScriptParseError::UnexpectedToken {
                        span: *span,
                        found: s.clone(),
                        expected: "non-reserved variable identifier".into(),
                    });
                }
                self.pos += 1;
                (s.clone(), *span)
            }
            _ => return Err(self.unexpected("variable identifier")),
        };
        if self.var_indices.contains_key(&name) {
            return Err(ScriptParseError::DuplicateVariable {
                span: name_span,
                name,
            });
        }
        let initial_value = if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Assign)) {
            self.pos += 1;
            let (val, _) = self.parse_signed_number("numeric literal")?;
            val
        } else {
            0.0
        };
        self.expect_semicolon()?;
        let idx = self.var_indices.len();
        Rc::make_mut(&mut self.var_indices).insert(name.clone(), idx);
        Ok(ScriptVarDecl {
            name,
            initial_value,
        })
    }

    fn parse_signed_number(
        &mut self,
        expected: &str,
    ) -> Result<(f64, ScriptSpan), ScriptParseError> {
        let span = self.current_span();
        let negative = matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Minus));
        if negative || matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Plus)) {
            self.pos += 1;
        }
        let Some(Token {
            kind: TokenKind::Number { value, .. },
            ..
        }) = self.peek()
        else {
            return Err(self.unexpected(expected));
        };
        self.pos += 1;
        Ok((
            if negative {
                normalize_zero(-*value)
            } else {
                *value
            },
            span,
        ))
    }

    fn parse_brace_block(&mut self) -> Result<Vec<DslStmt>, ScriptParseError> {
        let lbrace_span = match self.peek() {
            Some(tok) if tok.kind == TokenKind::LBrace => {
                let sp = tok.span;
                self.pos += 1;
                sp
            }
            _ => return Err(self.unexpected("`{`")),
        };
        let mut stmts = Vec::new();
        loop {
            match self.peek() {
                None => {
                    return Err(ScriptParseError::UnterminatedBlock {
                        span: lbrace_span,
                        delimiter: '{',
                    });
                }
                Some(tok) if tok.kind == TokenKind::RBrace => {
                    self.pos += 1;
                    break;
                }
                Some(_) => {
                    stmts.push(self.parse_stmt()?);
                }
            }
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<DslStmt, ScriptParseError> {
        let tok = self.peek().ok_or_else(|| self.unexpected("statement"))?;
        match &tok.kind {
            TokenKind::If => self.parse_if_stmt(),
            TokenKind::Ident(name)
                if matches!(
                    name.as_str(),
                    "pay" | "pay_ccy" | "exercise" | "exercise_ccy"
                ) =>
            {
                self.parse_cash_stmt(name)
            }
            TokenKind::Ident(name) if name == "autocall" => self.parse_autocall_stmt(),
            TokenKind::Ident(name) => {
                let name_span = tok.span;
                self.pos += 1;
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
                    return Err(ScriptParseError::UnknownIdentifier {
                        span: name_span,
                        name: name.clone(),
                    });
                }
                let Some(&var_idx) = self.var_indices.get(name) else {
                    return Err(ScriptParseError::UnknownIdentifier {
                        span: name_span,
                        name: name.clone(),
                    });
                };
                if !matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Assign)) {
                    return Err(self.unexpected("`=`"));
                }
                self.pos += 1;
                let expr = self.parse_expr()?;
                self.expect_semicolon()?;
                Ok(DslStmt::Assign { var: var_idx, expr })
            }
            _ => {
                Err(self
                    .unexpected("statement (`if`, `pay`, `pay_ccy`, `autocall`, or assignment)"))
            }
        }
    }

    fn parse_if_stmt(&mut self) -> Result<DslStmt, ScriptParseError> {
        self.pos += 1; // consume `if`
        let cond = self.parse_cond()?;
        let then_body = self.parse_brace_block()?;
        let else_body = if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Else)) {
            self.pos += 1;
            if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::If)) {
                vec![self.parse_if_stmt()?]
            } else {
                self.parse_brace_block()?
            }
        } else {
            Vec::new()
        };
        Ok(DslStmt::If {
            cond,
            then_body,
            else_body,
        })
    }

    fn collect_call_arg_slices(&mut self) -> Result<Vec<TokenRange>, ScriptParseError> {
        Ok(self.collect_call_arguments(false)?.0)
    }

    fn collect_call_arguments(
        &mut self,
        allow_pipe: bool,
    ) -> Result<PipeArgRanges, ScriptParseError> {
        let span = self.current_span();
        if !matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
            return Err(self.unexpected("`(`"));
        }
        self.pos += 1;
        let mut args = Vec::new();
        let mut basis = None;
        let mut start = self.pos;
        let mut depth = 0usize;
        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen if depth > 0 => depth -= 1,
                TokenKind::LBrace => return Err(self.unexpected("argument expression")),
                TokenKind::RBrace => return Err(self.unexpected("`)`")),
                TokenKind::Comma | TokenKind::Pipe | TokenKind::RParen if depth == 0 => {
                    let close = tok.kind == TokenKind::RParen;
                    let pipe = tok.kind == TokenKind::Pipe;
                    if pipe && (!allow_pipe || basis.is_some()) {
                        return Err(self.unexpected("`,` or `)`"));
                    }
                    if self.pos != start {
                        basis.as_mut().unwrap_or(&mut args).push((start, self.pos));
                    } else if !close || !args.is_empty() {
                        return Err(self.unexpected("argument expression"));
                    }
                    if close {
                        self.pos += 1;
                        return Ok((args, basis));
                    }
                    if pipe {
                        basis = Some(Vec::new());
                    }
                    start = self.pos + 1;
                }
                _ => {}
            }
            self.pos += 1;
        }
        Err(ScriptParseError::UnterminatedBlock {
            span,
            delimiter: '(',
        })
    }

    fn parse_slice_expr(&self, range: (usize, usize)) -> Result<DslExpr, ScriptParseError> {
        let mut sub = self.sub_parser(range.0, range.1);
        let expr = sub.parse_expr()?;
        if sub.peek().is_some() {
            return Err(sub.unexpected("end of argument"));
        }
        Ok(expr)
    }

    fn parse_slice_usize(&self, range: (usize, usize)) -> Result<usize, ScriptParseError> {
        let mut sub = self.sub_parser(range.0, range.1);
        let tok = sub
            .next_token()
            .ok_or_else(|| sub.unexpected("non-negative integer index"))?;
        if sub.peek().is_some() {
            if tok.kind == TokenKind::Minus
                && let Some(Token {
                    kind: TokenKind::Number { raw, .. },
                    ..
                }) = sub.peek()
            {
                return Err(ScriptParseError::InvalidNumber {
                    span: tok.span,
                    raw: format!("-{raw}"),
                });
            }
            return Err(sub.unexpected("end of integer index"));
        }
        match &tok.kind {
            TokenKind::Number { raw, .. } => raw
                .parse::<usize>()
                .ok()
                .filter(|&i| i < usize::MAX)
                .ok_or_else(|| ScriptParseError::InvalidNumber {
                    span: tok.span,
                    raw: raw.clone(),
                }),
            _ => Err(ScriptParseError::UnexpectedToken {
                span: tok.span,
                found: tok.kind.describe(),
                expected: "non-negative integer literal".into(),
            }),
        }
    }

    fn parse_slice_const_f64(
        &self,
        range: (usize, usize),
        non_negative: bool,
    ) -> Result<f64, ScriptParseError> {
        let mut sub = self.sub_parser(range.0, range.1);
        let (val, span) = sub.parse_signed_number("numeric literal")?;
        if sub.peek().is_some() {
            return Err(sub.unexpected("constant numeric literal"));
        }
        if !val.is_finite() || (non_negative && val < 0.0) {
            return Err(ScriptParseError::InvalidNumber {
                span,
                raw: format_f64(val),
            });
        }
        Ok(val)
    }

    fn parse_cash_stmt(&mut self, callee: &str) -> Result<DslStmt, ScriptParseError> {
        let span = self.current_span();
        self.pos += 1;
        let exercise = matches!(callee, "exercise" | "exercise_ccy");
        let with_currency = matches!(callee, "pay_ccy" | "exercise_ccy");
        let (args, basis) = self.collect_call_arguments(exercise)?;
        let required = if with_currency { 3 } else { 2 };
        if args.len() != required && !(exercise && args.len() == required + 1) {
            return Err(ScriptParseError::ArityMismatch {
                span,
                callee: callee.into(),
                expected: match (exercise, with_currency) {
                    (false, false) => "2",
                    (false, true) => "3",
                    (true, false) => "2 or 3 before `|`",
                    (true, true) => "3 or 4 before `|`",
                },
                found: args.len(),
            });
        }
        let amount = self.parse_slice_expr(args[0])?;
        let currency_index = if with_currency {
            self.parse_slice_usize(args[1])?
        } else {
            0
        };
        let discount_time = self.parse_slice_const_f64(args[required - 1], true)?;
        let stmt = if exercise {
            let half_width = args
                .get(required)
                .map_or(Ok(0.), |&arg| self.parse_slice_const_f64(arg, true))?;
            let basis = basis
                .unwrap_or_default()
                .into_iter()
                .map(|arg| self.parse_slice_expr(arg))
                .collect::<Result<_, _>>()?;
            DslStmt::Exercise {
                payoff: amount,
                currency_index,
                discount_time,
                half_width,
                basis,
            }
        } else {
            DslStmt::Pay {
                amount,
                currency_index,
                discount_time,
            }
        };
        self.expect_semicolon()?;
        Ok(stmt)
    }

    fn parse_autocall_stmt(&mut self) -> Result<DslStmt, ScriptParseError> {
        let callee_span = self.current_span();
        self.pos += 1; // consume `autocall`
        let args = self.collect_call_arg_slices()?;
        if args.len() != 5 {
            return Err(ScriptParseError::ArityMismatch {
                span: callee_span,
                callee: "autocall".into(),
                expected: "5",
                found: args.len(),
            });
        }
        let spot_expr = self.parse_slice_expr(args[0])?;
        let barrier = self.parse_slice_const_f64(args[1], false)?;
        let half_width = self.parse_slice_const_f64(args[2], true)?;
        let redemption = self.parse_slice_expr(args[3])?;
        let discount_time = self.parse_slice_const_f64(args[4], true)?;
        self.expect_semicolon()?;
        Ok(DslStmt::Autocall {
            spot_expr,
            barrier,
            half_width,
            redemption,
            discount_time,
        })
    }

    fn parse_cond(&mut self) -> Result<DslCond, ScriptParseError> {
        let mut lhs = self.parse_cond_and()?;
        while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Or)) {
            self.pos += 1;
            let rhs = self.parse_cond_and()?;
            lhs = DslCond::Or(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_cond_and(&mut self) -> Result<DslCond, ScriptParseError> {
        let mut lhs = self.parse_cond_not()?;
        while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::And)) {
            self.pos += 1;
            let rhs = self.parse_cond_not()?;
            lhs = DslCond::And(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_cond_not(&mut self) -> Result<DslCond, ScriptParseError> {
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Not)) {
            self.pos += 1;
            let inner = self.parse_cond_not()?;
            return Ok(DslCond::Not(Box::new(inner)));
        }
        self.parse_cond_atom()
    }

    fn find_matching_rparen(&self, lparen_idx: usize) -> Result<usize, ScriptParseError> {
        let lparen_span = self.tokens[lparen_idx].span;
        let mut depth = 1usize;
        let mut idx = lparen_idx + 1;
        while idx < self.end {
            match self.tokens[idx].kind {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok(idx);
                    }
                }
                _ => {}
            }
            idx += 1;
        }
        Err(ScriptParseError::UnterminatedBlock {
            span: lparen_span,
            delimiter: '(',
        })
    }

    fn slice_has_cond_tokens(&self, start: usize, end: usize) -> bool {
        self.tokens[start..end].iter().any(|t| {
            matches!(
                t.kind,
                TokenKind::Gt
                    | TokenKind::Ge
                    | TokenKind::Lt
                    | TokenKind::Le
                    | TokenKind::And
                    | TokenKind::Or
                    | TokenKind::Not
            )
        })
    }

    fn parse_cond_atom(&mut self) -> Result<DslCond, ScriptParseError> {
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
            let rparen_idx = self.find_matching_rparen(self.pos)?;
            if self.slice_has_cond_tokens(self.pos + 1, rparen_idx) {
                let mut sub = self.sub_parser(self.pos + 1, rparen_idx);
                let cond = sub.parse_cond()?;
                if sub.peek().is_some() {
                    return Err(sub.unexpected("`)`"));
                }
                self.pos = rparen_idx + 1;
                return Ok(cond);
            }
        }

        let lhs = self.parse_expr()?;
        let op = match self.peek().map(|t| &t.kind) {
            Some(TokenKind::Gt) => CmpOp::Gt,
            Some(TokenKind::Ge) => CmpOp::Ge,
            Some(TokenKind::Lt) => CmpOp::Lt,
            Some(TokenKind::Le) => CmpOp::Le,
            _ => return Err(self.unexpected("comparison operator (`>`, `>=`, `<`, `<=`)")),
        };
        self.pos += 1;
        let rhs = self.parse_expr()?;
        Ok(DslCond::Compare { lhs, op, rhs })
    }

    fn parse_expr(&mut self) -> Result<DslExpr, ScriptParseError> {
        let mut lhs = self.parse_mul()?;
        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Plus => {
                    self.pos += 1;
                    let rhs = self.parse_mul()?;
                    lhs = DslExpr::Add(Box::new(lhs), Box::new(rhs));
                }
                TokenKind::Minus => {
                    self.pos += 1;
                    let rhs = self.parse_mul()?;
                    lhs = DslExpr::Sub(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<DslExpr, ScriptParseError> {
        let mut lhs = self.parse_unary()?;
        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Star => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = DslExpr::Mul(Box::new(lhs), Box::new(rhs));
                }
                TokenKind::Slash => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = DslExpr::Div(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<DslExpr, ScriptParseError> {
        if let Some(tok) = self.peek() {
            if tok.kind == TokenKind::Minus {
                self.pos += 1;
                if let Some(Token {
                    kind: TokenKind::Number { value, .. },
                    ..
                }) = self.peek()
                {
                    let v = normalize_zero(-*value);
                    self.pos += 1;
                    return Ok(DslExpr::Const(v));
                }
                let inner = self.parse_unary()?;
                return Ok(DslExpr::Neg(Box::new(inner)));
            }
            if tok.kind == TokenKind::Plus {
                self.pos += 1;
                return self.parse_unary();
            }
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<DslExpr, ScriptParseError> {
        let tok = self.peek().ok_or_else(|| self.unexpected("expression"))?;
        match &tok.kind {
            TokenKind::Number { value, .. } => {
                let v = *value;
                self.pos += 1;
                Ok(DslExpr::Const(v))
            }
            TokenKind::LParen => {
                let rparen_idx = self.find_matching_rparen(self.pos)?;
                let mut sub = self.sub_parser(self.pos + 1, rparen_idx);
                let expr = sub.parse_expr()?;
                if sub.peek().is_some() {
                    return Err(sub.unexpected("`)`"));
                }
                self.pos = rparen_idx + 1;
                Ok(expr)
            }
            TokenKind::Ident(name) => {
                let ident_span = tok.span;
                self.pos += 1;
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
                    self.parse_builtin_call(name, ident_span)
                } else if let Some(&var_idx) = self.var_indices.get(name) {
                    Ok(DslExpr::Var(var_idx))
                } else {
                    Err(ScriptParseError::UnknownIdentifier {
                        span: ident_span,
                        name: name.clone(),
                    })
                }
            }
            _ => Err(self.unexpected("expression")),
        }
    }

    fn parse_builtin_call(
        &mut self,
        callee: &str,
        callee_span: ScriptSpan,
    ) -> Result<DslExpr, ScriptParseError> {
        if callee == "E" {
            let (left, right) = self.collect_call_arguments(true)?;
            let Some(basis_slices) = right else {
                return Err(ScriptParseError::UnexpectedToken {
                    span: callee_span,
                    found: "E(...)".into(),
                    expected: "`E(expr | b1, b2, ...)` with `|` conditioning separator".into(),
                });
            };
            if left.len() != 1 {
                return Err(ScriptParseError::ArityMismatch {
                    span: callee_span,
                    callee: "E".into(),
                    expected: "1 target expression before `|`",
                    found: left.len(),
                });
            }
            if basis_slices.is_empty() {
                return Err(ScriptParseError::ArityMismatch {
                    span: callee_span,
                    callee: "E".into(),
                    expected: "at least 1 basis expression after `|`",
                    found: 0,
                });
            }
            let expr = self.parse_slice_expr(left[0])?;
            let mut basis = Vec::with_capacity(basis_slices.len());
            for sl in basis_slices {
                basis.push(self.parse_slice_expr(sl)?);
            }
            return Ok(DslExpr::CondExp {
                expr: Box::new(expr),
                basis,
            });
        }
        let args = self.collect_call_arg_slices()?;
        let arity = |expected| ScriptParseError::ArityMismatch {
            span: callee_span,
            callee: callee.into(),
            expected,
            found: args.len(),
        };
        let expr = |arg| self.parse_slice_expr(arg).map(Box::new);
        Ok(match callee {
            "ln" | "exp" | "sqrt" | "abs" => {
                let [x] = args[..] else {
                    return Err(arity("1"));
                };
                let x = expr(x)?;
                match callee {
                    "ln" => DslExpr::Ln(x),
                    "exp" => DslExpr::Exp(x),
                    "sqrt" => DslExpr::Sqrt(x),
                    _ => DslExpr::Abs(x),
                }
            }
            "spot" => match args[..] {
                [] => DslExpr::Spot(0),
                [asset] => DslExpr::Spot(self.parse_slice_usize(asset)?),
                _ => return Err(arity("0 or 1")),
            },
            "fixing" => {
                let [asset, fixing] = args[..] else {
                    return Err(arity("2"));
                };
                DslExpr::Fixing {
                    asset: self.parse_slice_usize(asset)?,
                    fixing: self.parse_slice_usize(fixing)?,
                }
            }
            "hist" => {
                let [asset, time, value] = args[..] else {
                    return Err(arity("3"));
                };
                DslExpr::Hist {
                    asset: self.parse_slice_usize(asset)?,
                    time: self.parse_slice_const_f64(time, false)?,
                    value: self.parse_slice_const_f64(value, false)?,
                }
            }
            "min" | "max" => {
                let [a, b] = args[..] else {
                    return Err(arity("2"));
                };
                let op = if callee == "min" {
                    DslExpr::Min
                } else {
                    DslExpr::Max
                };
                op(expr(a)?, expr(b)?)
            }
            "smooth_step" => {
                let [x, threshold, width] = args[..] else {
                    return Err(arity("3"));
                };
                DslExpr::SmoothStep {
                    x: expr(x)?,
                    threshold: expr(threshold)?,
                    half_width: self.parse_slice_const_f64(width, true)?,
                }
            }
            "barrier" => {
                let [x, threshold, width] = args[..] else {
                    return Err(arity("3"));
                };
                DslExpr::Barrier {
                    x: expr(x)?,
                    threshold: self.parse_slice_const_f64(threshold, false)?,
                    half_width: self.parse_slice_const_f64(width, true)?,
                }
            }
            _ => {
                return Err(ScriptParseError::UnknownIdentifier {
                    span: callee_span,
                    name: callee.into(),
                });
            }
        })
    }
}

/// Parse a Savine-style payoff DSL script into a validated [`ScriptDslProgram`].
pub fn parse_script_dsl(src: &str) -> Result<ScriptDslProgram, ScriptParseError> {
    let (tokens, eof_span) = lex(src)?;
    let mut parser = Parser::new(&tokens, eof_span);
    parser.parse_program()
}

/// Deterministic pretty-printer producing canonical DSL source that round-trips
/// back to the identical [`ScriptDslProgram`] via [`parse_script_dsl`].
pub fn format_script_dsl(prog: &ScriptDslProgram) -> String {
    let mut out = String::new();
    for var in &prog.vars {
        let _ = writeln!(out, "var {} = {};", var.name, format_f64(var.initial_value));
    }
    if !prog.vars.is_empty() && !prog.events.is_empty() {
        out.push('\n');
    }
    for (idx, ev) in prog.events.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let _ = writeln!(out, "event {} {{", format_f64(ev.time));
        for stmt in &ev.statements {
            format_stmt(stmt, &prog.vars, 1, &mut out);
        }
        out.push_str("}\n");
    }
    out
}

fn format_f64(v: f64) -> String {
    let v = normalize_zero(v);
    format!("{v:?}")
}

fn write_indent(depth: usize, out: &mut String) {
    for _ in 0..depth {
        out.push_str("    ");
    }
}

fn format_stmt(stmt: &DslStmt, vars: &[ScriptVarDecl], depth: usize, out: &mut String) {
    write_indent(depth, out);
    match stmt {
        DslStmt::Assign { var, expr } => {
            let name = vars.get(*var).map_or("_unknown", |v| v.name.as_str());
            out.push_str(name);
            out.push_str(" = ");
            format_expr(expr, vars, out);
            out.push_str(";\n");
        }
        DslStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            out.push_str("if (");
            format_cond(cond, vars, out);
            out.push_str(") {\n");
            for s in then_body {
                format_stmt(s, vars, depth + 1, out);
            }
            write_indent(depth, out);
            if else_body.is_empty() {
                out.push_str("}\n");
            } else {
                out.push_str("} else {\n");
                for s in else_body {
                    format_stmt(s, vars, depth + 1, out);
                }
                write_indent(depth, out);
                out.push_str("}\n");
            }
        }
        DslStmt::Pay {
            amount,
            currency_index,
            discount_time,
        } => {
            if *currency_index == 0 {
                out.push_str("pay(");
                format_expr(amount, vars, out);
                let _ = writeln!(out, ", {});", format_f64(*discount_time));
            } else {
                out.push_str("pay_ccy(");
                format_expr(amount, vars, out);
                let _ = writeln!(
                    out,
                    ", {}, {});",
                    currency_index,
                    format_f64(*discount_time)
                );
            }
        }
        DslStmt::Autocall {
            spot_expr,
            barrier,
            half_width,
            redemption,
            discount_time,
        } => {
            out.push_str("autocall(");
            format_expr(spot_expr, vars, out);
            let _ = write!(
                out,
                ", {}, {}, ",
                format_f64(*barrier),
                format_f64(*half_width)
            );
            format_expr(redemption, vars, out);
            let _ = writeln!(out, ", {});", format_f64(*discount_time));
        }
        DslStmt::Exercise {
            payoff,
            currency_index,
            discount_time,
            half_width,
            basis,
        } => {
            if *currency_index == 0 {
                out.push_str("exercise(");
                format_expr(payoff, vars, out);
                let _ = write!(
                    out,
                    ", {}, {}",
                    format_f64(*discount_time),
                    format_f64(*half_width)
                );
            } else {
                out.push_str("exercise_ccy(");
                format_expr(payoff, vars, out);
                let _ = write!(
                    out,
                    ", {}, {}, {}",
                    currency_index,
                    format_f64(*discount_time),
                    format_f64(*half_width)
                );
            }
            if !basis.is_empty() {
                out.push_str(" | ");
                for (idx, b) in basis.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    format_expr(b, vars, out);
                }
            }
            out.push_str(");\n");
        }
    }
}

fn cond_prec(cond: &DslCond) -> u8 {
    match cond {
        DslCond::Or(_, _) => 1,
        DslCond::And(_, _) => 2,
        DslCond::Not(_) => 3,
        DslCond::Compare { .. } => 4,
    }
}

fn format_cond(cond: &DslCond, vars: &[ScriptVarDecl], out: &mut String) {
    match cond {
        DslCond::Compare { lhs, op, rhs } => {
            format_expr(lhs, vars, out);
            out.push(' ');
            out.push_str(op.as_str());
            out.push(' ');
            format_expr(rhs, vars, out);
        }
        DslCond::Not(inner) => {
            out.push_str("not (");
            format_cond(inner, vars, out);
            out.push(')');
        }
        DslCond::And(lhs, rhs) | DslCond::Or(lhs, rhs) => {
            let p = cond_prec(cond);
            let kw = if matches!(cond, DslCond::And(_, _)) {
                " and "
            } else {
                " or "
            };
            if cond_prec(lhs) < p {
                out.push('(');
                format_cond(lhs, vars, out);
                out.push(')');
            } else {
                format_cond(lhs, vars, out);
            }
            out.push_str(kw);
            if cond_prec(rhs) <= p {
                out.push('(');
                format_cond(rhs, vars, out);
                out.push(')');
            } else {
                format_cond(rhs, vars, out);
            }
        }
    }
}

fn expr_prec(expr: &DslExpr) -> u8 {
    match expr {
        DslExpr::Add(_, _) | DslExpr::Sub(_, _) => 1,
        DslExpr::Mul(_, _) | DslExpr::Div(_, _) => 2,
        DslExpr::Neg(_) => 3,
        DslExpr::Const(_)
        | DslExpr::Var(_)
        | DslExpr::Spot(_)
        | DslExpr::Fixing { .. }
        | DslExpr::Hist { .. }
        | DslExpr::Min(_, _)
        | DslExpr::Max(_, _)
        | DslExpr::Ln(_)
        | DslExpr::Exp(_)
        | DslExpr::Sqrt(_)
        | DslExpr::Abs(_)
        | DslExpr::CondExp { .. }
        | DslExpr::SmoothStep { .. }
        | DslExpr::Barrier { .. } => 4,
    }
}

fn format_expr(expr: &DslExpr, vars: &[ScriptVarDecl], out: &mut String) {
    match expr {
        DslExpr::Const(v) => out.push_str(&format_f64(*v)),
        DslExpr::Var(idx) => {
            let name = vars.get(*idx).map_or("_unknown", |v| v.name.as_str());
            out.push_str(name);
        }
        DslExpr::Spot(asset) => {
            let _ = write!(out, "spot({asset})");
        }
        DslExpr::Fixing { asset, fixing } => {
            let _ = write!(out, "fixing({asset}, {fixing})");
        }
        DslExpr::Hist { asset, time, value } => {
            let _ = write!(
                out,
                "hist({}, {}, {})",
                asset,
                format_f64(*time),
                format_f64(*value)
            );
        }
        DslExpr::Neg(inner) => {
            out.push('-');
            if matches!(**inner, DslExpr::Const(_)) || expr_prec(inner) < 3 {
                out.push('(');
                format_expr(inner, vars, out);
                out.push(')');
            } else {
                format_expr(inner, vars, out);
            }
        }
        DslExpr::Add(lhs, rhs)
        | DslExpr::Sub(lhs, rhs)
        | DslExpr::Mul(lhs, rhs)
        | DslExpr::Div(lhs, rhs) => {
            let p = expr_prec(expr);
            let op_str = match expr {
                DslExpr::Add(_, _) => " + ",
                DslExpr::Sub(_, _) => " - ",
                DslExpr::Mul(_, _) => " * ",
                DslExpr::Div(_, _) => " / ",
                _ => unreachable!(),
            };
            if expr_prec(lhs) < p {
                out.push('(');
                format_expr(lhs, vars, out);
                out.push(')');
            } else {
                format_expr(lhs, vars, out);
            }
            out.push_str(op_str);
            if expr_prec(rhs) <= p {
                out.push('(');
                format_expr(rhs, vars, out);
                out.push(')');
            } else {
                format_expr(rhs, vars, out);
            }
        }
        DslExpr::Min(a, b) => {
            out.push_str("min(");
            format_expr(a, vars, out);
            out.push_str(", ");
            format_expr(b, vars, out);
            out.push(')');
        }
        DslExpr::Max(a, b) => {
            out.push_str("max(");
            format_expr(a, vars, out);
            out.push_str(", ");
            format_expr(b, vars, out);
            out.push(')');
        }
        DslExpr::SmoothStep {
            x,
            threshold,
            half_width,
        } => {
            out.push_str("smooth_step(");
            format_expr(x, vars, out);
            out.push_str(", ");
            format_expr(threshold, vars, out);
            let _ = write!(out, ", {})", format_f64(*half_width));
        }
        DslExpr::Barrier {
            x,
            threshold,
            half_width,
        } => {
            out.push_str("barrier(");
            format_expr(x, vars, out);
            let _ = write!(
                out,
                ", {}, {})",
                format_f64(*threshold),
                format_f64(*half_width)
            );
        }
        DslExpr::Ln(x) => {
            out.push_str("ln(");
            format_expr(x, vars, out);
            out.push(')');
        }
        DslExpr::Exp(x) => {
            out.push_str("exp(");
            format_expr(x, vars, out);
            out.push(')');
        }
        DslExpr::Sqrt(x) => {
            out.push_str("sqrt(");
            format_expr(x, vars, out);
            out.push(')');
        }
        DslExpr::Abs(x) => {
            out.push_str("abs(");
            format_expr(x, vars, out);
            out.push(')');
        }
        DslExpr::CondExp { expr, basis } => {
            out.push_str("E(");
            format_expr(expr, vars, out);
            out.push_str(" | ");
            for (idx, b) in basis.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                format_expr(b, vars, out);
            }
            out.push(')');
        }
    }
}
