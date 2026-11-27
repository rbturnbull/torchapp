import pytest
from torchapp.cli import CLIApp, method, main, flag
from torchapp.testing import CliRunner


class BaseCLIApp(CLIApp):
    @method
    def add_one(self, value:int) -> int:
        raise NotImplementedError


class ChildCLIApp(BaseCLIApp):
    @method
    def add_one(self, value:int):
        return value + 1


def test_multiple_instances():
    # Check that a base app can raise a not implemented error
        
    app = BaseCLIApp()
    with pytest.raises(NotImplementedError):
        app.add_one(42)

    # Check if new app can override the function

    child_app = ChildCLIApp()
    assert child_app.add_one(42) == 43

    # Check that the first app still raises not implemented
    with pytest.raises(NotImplementedError):
        app.add_one(42)

    # Check that new definition of child hasn't affected parent class
    new_base_app = BaseCLIApp()
    with pytest.raises(NotImplementedError):
        new_base_app.add_one(42)


class OptionsApp(CLIApp):
    @main
    def run(self, alpha: int = 1, beta: str = "b"):
        """Run the app."""
        self.helper(gamma=4)
        return alpha

    @method
    def helper(self, gamma: int = 3):
        return gamma

    @flag
    def hello(self) -> str:
        """Print a greeting."""
        return "hello from the flag"


def test_cli_invoke_records_command_line_options():
    # Invoking a command (not just --help) must work and record only the options given on the command line.
    app = OptionsApp()
    result = CliRunner().invoke(app.main_app, ["--alpha", "5"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert set(app.original_kwargs["run"]) == {"alpha"}
    # Methods called from within the command record their own arguments, not the command line options
    assert app.original_kwargs["helper"] == {"gamma": 4}


def test_cli_flag_option():
    app = OptionsApp()
    result = CliRunner().invoke(app.main_app, ["--hello"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert result.output.strip() == "hello from the flag"

    result = CliRunner().invoke(app.main_app, ["--help"])
    assert "--hello" in result.output
    assert "--no-hello" not in result.output
