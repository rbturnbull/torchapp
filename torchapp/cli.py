"""
The command-line framework for torchapp.

This is provided by `cluey <https://github.com/rbturnbull/cluey>`_. The names that torchapp has always used
(e.g. ``CLIApp`` and ``CLIAppTyper``) are kept here so that existing apps and imports keep working.
"""
from cluey.cli import (  # noqa: F401
    CLICommand,
    Cluey as CLIApp,
    ClueyTyper as CLIAppTyper,
    Method,
    clone_function,
    collect_arguments,
    console,
    flag,
    main,
    make_flag_function,
    make_flag_option,
    method,
    tool,
)
