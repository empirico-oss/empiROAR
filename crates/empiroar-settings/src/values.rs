//! Typed settings values shared by documents, environment, and explicit inputs.

use std::fmt;

/// One process-wide root logging policy for Rust and Python.
///
/// Backend spellings are projections of this policy, not separately resolved
/// settings. For example, `TRACE` uses Python's `DEBUG` level because Python
/// has no built-in trace level.
///
/// ```
/// use empiroar_settings::LogLevel;
/// let level = LogLevel::parse(" warning ").unwrap();
/// assert_eq!(level.as_str(), "WARNING");
/// assert_eq!(level.as_rust_str(), "warn");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogLevel {
    /// Disable all logging.
    Off,
    /// Error events.
    Error,
    /// Warning events.
    Warn,
    /// Informational events; the normal default.
    Info,
    /// Debugging events.
    Debug,
    /// Fine-grained tracing events.
    Trace,
    /// Critical events; mapped to Rust's error level.
    Critical,
}

impl LogLevel {
    /// Accepted process-level spellings, shared by validation errors.
    pub const EXPECTED: &'static str =
        "`OFF`, `ERROR`, `WARN`/`WARNING`, `INFO`, `DEBUG`, `TRACE`, or `CRITICAL`/`FATAL`";

    /// Parse a root level, trimming whitespace and ignoring ASCII case.
    ///
    /// # Arguments
    ///
    /// * `text` — one root level name, never a module/filter directive.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_uppercase().as_str() {
            "OFF" => Some(Self::Off),
            "ERROR" => Some(Self::Error),
            "WARN" | "WARNING" => Some(Self::Warn),
            "INFO" => Some(Self::Info),
            "DEBUG" => Some(Self::Debug),
            "TRACE" => Some(Self::Trace),
            "CRITICAL" | "FATAL" => Some(Self::Critical),
            _ => None,
        }
    }

    /// Return the normalized, backend-independent policy name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "OFF",
            Self::Error => "ERROR",
            Self::Warn => "WARNING",
            Self::Info => "INFO",
            Self::Debug => "DEBUG",
            Self::Trace => "TRACE",
            Self::Critical => "CRITICAL",
        }
    }

    /// Return the Rust root-filter spelling; critical uses error.
    pub fn as_rust_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Error | Self::Critical => "error",
            Self::Warn => "warn",
            Self::Info => "info",
            Self::Debug => "debug",
            Self::Trace => "trace",
        }
    }

    /// Return the Python spelling; trace uses debug and off stays disabled.
    pub fn as_python_str(self) -> &'static str {
        match self {
            Self::Trace => "DEBUG",
            _ => self.as_str(),
        }
    }
}

/// Log output format accepted by `logging.format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogFormat {
    /// Human-readable console lines.
    Plain,
    /// One JSON object per line.
    Json,
}

impl LogFormat {
    /// Return the exact lowercase settings spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Json => "json",
        }
    }

    /// Parse an exact lowercase format.
    ///
    /// # Arguments
    ///
    /// * `text` — `plain` or `json`; case variants are rejected.
    pub fn parse_strict(text: &str) -> Option<Self> {
        match text {
            "plain" => Some(Self::Plain),
            "json" => Some(Self::Json),
            _ => None,
        }
    }
}

/// Log output target accepted by `logging.target`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogTarget {
    /// Standard error, the default.
    Stderr,
    /// Standard output.
    Stdout,
}

impl LogTarget {
    /// Return the exact lowercase settings spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stderr => "stderr",
            Self::Stdout => "stdout",
        }
    }

    /// Parse an exact lowercase target.
    ///
    /// # Arguments
    ///
    /// * `text` — `stderr` or `stdout`; case variants are rejected.
    pub fn parse_strict(text: &str) -> Option<Self> {
        match text {
            "stderr" => Some(Self::Stderr),
            "stdout" => Some(Self::Stdout),
            _ => None,
        }
    }
}

/// BLAS thread policy, applied and verified by the resource-owning layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlasThreads {
    /// The default policy. The resource owner applies one inner thread where
    /// the backend can verify a count, and leaves an unverifiable backend
    /// at its own default.
    Auto,
    /// An explicit positive thread count.
    Count(u32),
}

impl fmt::Display for BlasThreads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::Count(count) => write!(f, "{count}"),
        }
    }
}

impl BlasThreads {
    /// Parse the canonical BLAS policy without backend-specific interpretation.
    ///
    /// # Arguments
    ///
    /// * `text` — exact `auto` or a positive integer count.
    pub fn parse_strict(text: &str) -> Option<Self> {
        if text == "auto" {
            return Some(Self::Auto);
        }
        text.parse::<u32>()
            .ok()
            .filter(|count| *count > 0)
            .map(Self::Count)
    }
}
