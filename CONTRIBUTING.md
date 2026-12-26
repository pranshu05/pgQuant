# Contributing to pgQuant

Thank you for your interest in contributing to `pgQuant`! This project brings quantitative finance primitives to PostgreSQL using Rust and `pgrx`.

## Getting Started

1. **Install Prerequisites**: You'll need Rust, `cargo-pgrx`, and PostgreSQL development headers (or let `cargo pgrx init` download them). See the README for the exact `cargo-pgrx` version to install.
2. **Build and Test**: Run `cargo pgrx test` to ensure the extension builds and all tests pass on your machine.

CI checks Rust formatting with `cargo fmt --all -- --check` and runs Clippy with `cargo clippy --all-targets --no-default-features --features pg18` (using the matching PostgreSQL feature for each CI matrix version).

## Development Workflow

1. Discuss major changes in an issue before writing code.
2. Fork the repository and create a feature branch.
3. Ensure you add tests (both Rust unit tests and `#[pg_test]` integration tests) for any new logic.
4. Update documentation in `docs/` and inline comments as needed.

## Claiming an issue

Before starting work, comment on the issue to ask a maintainer to assign it to you. Keep only one open issue assigned to you at a time. If you're stuck or need to drop the issue, let the maintainers know in the issue thread so they can help or free it up for someone else.

## Getting help

For help with an issue you're working on, ask in the issue thread on [GitHub Issues](https://github.com/pranshu05/pgQuant/issues). For general questions about pgQuant or contributing, use [GitHub Discussions](https://github.com/pranshu05/pgQuant/discussions).

## Good First Issues

If you're looking for a place to start, consider contributing to tasks we haven't implemented yet from our roadmap, such as:
- Adding additional VaR methods (e.g., Cornish-Fisher).
- Implementing more shrinkage targets for covariance matrices.
- Expanding the return models to account for FX or crypto market quirks.

Please check the issues tab for items marked "good first issue".