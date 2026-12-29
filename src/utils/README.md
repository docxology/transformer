# Utilities and reports

[Helpers](helpers.py) select a device, seed random generators and count
parameters. [Progress tracking](progress_tracker.py) supplies timers and
progress bars. [Output paths](output_paths.py) creates the native
[output directories](../../outputs/README.md).

[Documentation](documentation.py) holds the page manifest and system report
renderer. For experiment results, use the [HTML reporter](html_reporter.py),
[comparison reporter](comparison_reporter.py) and [trend analysis](trend_analyzer.py).
See [package exports](__init__.py) for the public helpers.
