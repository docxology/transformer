# Changelog

All notable changes to `transformer` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Calendar Versioning](https://calver.org/).

## [Unreleased]

### Added

- Document the public Sidecar manifest and empty lock for `transformer`.

### Fixed

- Support odd hidden widths in sinusoidal positional encoding and keep
  normalization finite for a single hidden channel.
- Install the documented `src` packages and their runtime dependencies with
  the project metadata. Match the MIT license in CodeMeta.
- Replace unfinished directory guides, generate the public API index and
  refresh the system report with current links and counts.

## [2026.12.29] (planned)

### Changed

- Adopt calendar versions for development. Keep existing release identifiers.

## [0.1.0] - 2026-12-26

### Added

- Docxology public-repository standard surfaces: `docs/`, `docs/manuscript/`,
  `docs/api/`, `docs/guides/`, verification notes, citation metadata, tests/CI
  baseline, and version alignment.
