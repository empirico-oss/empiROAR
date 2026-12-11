//! Top-level help and the bare-invocation check.
//!
//! `help` and a bare invocation only print the command list. They must not
//! size the rayon pool: that logs a thread-pool line into the banner, and
//! the pool is unused.

use super::args::{Cli, Commands};

/// `help` and a bare invocation only print the command list.
///
/// They must not size the rayon pool. That logs a thread-pool line into the
/// banner, and the pool is unused.
pub fn is_usage_only(cli: &Cli) -> bool {
    matches!(cli.command, None | Some(Commands::Help))
}

/// Print top-level help from the clap command.
///
/// The program name is clap's `empiroar`, not process argv. The Python
/// console script and a Jupyter kernel are the interpreter, so argv0 is a
/// path like `.../bin/python3`. The command list is the `Commands` enum, so
/// a new subcommand cannot be left off a second hand-written inventory.
pub fn print_usage() {
    use clap::CommandFactory;
    use std::io::Write;
    let help = Cli::command().render_long_help();
    // A closed stdout (`empiroar | head`) is not an error worth a panic.
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(stdout, "{help}");
    let _ = stdout.flush();
}

#[cfg(test)]
mod usage_tests {
    use clap::{CommandFactory, Parser};

    use super::{is_usage_only, Cli};

    fn rendered_help() -> String {
        Cli::command().render_long_help().to_string()
    }

    fn lists_command(text: &str, name: &str) -> bool {
        text.lines()
            .any(|line| line.trim_start().split_whitespace().next() == Some(name))
    }

    #[test]
    fn about_line_names_empiroar() {
        let text = rendered_help();
        let about = text.lines().next().expect("about line");
        assert!(about.starts_with("empiROAR"), "{about:?}");
        assert!(!text.contains("Bit Counting"), "{text}");
    }

    #[test]
    fn usage_names_empiroar_not_the_process_executable() {
        let text = rendered_help();
        let usage = text
            .lines()
            .find(|line| line.contains("Usage:"))
            .expect("usage line");
        assert!(
            usage.contains("empiroar"),
            "usage line should name the clap command, got {usage:?}"
        );
        assert!(
            !usage.contains("python"),
            "usage line must not echo the process executable, got {usage:?}"
        );
        // The retired banner named argv0 and omitted these subcommands.
        #[cfg(feature = "gwas")]
        assert!(lists_command(&text, "gwas-conditional"), "{text}");
        #[cfg(feature = "gwas")]
        assert!(lists_command(&text, "gwas-conditional-loci"), "{text}");
        #[cfg(feature = "pca")]
        assert!(lists_command(&text, "grm-gather"), "{text}");
        #[cfg(feature = "pca")]
        assert!(lists_command(&text, "king"), "{text}");
        #[cfg(feature = "sample-qc")]
        assert!(lists_command(&text, "sample-qc"), "{text}");
        assert!(!lists_command(&text, "sample"), "{text}");
        assert!(!lists_command(&text, "burden"), "{text}");
    }

    #[test]
    fn interpreter_argv_is_usage_only() {
        let bare = Cli::try_parse_from(["/home/jupyter/.envs/testenv/bin/python3"]).unwrap();
        assert!(is_usage_only(&bare));
        assert!(bare.command.is_none());

        let help = Cli::try_parse_from([
            "/home/jupyter/.envs/testenv/bin/python3",
            "--threads",
            "32",
            "help",
        ])
        .unwrap();
        assert!(is_usage_only(&help));
        assert_eq!(help.threads, Some(32));
    }
}
